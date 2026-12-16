#!/usr/bin/env python3
"""Pack the runs of a campaign into Slurm array elements (LPT, longest first).

    python3 -I hpc/pack.py CAMPAIGN_DIR [--cores 16] [--us 0.09] [--elements E]
                           [--margin 0.2] [--force]

Each array element gets C = --cores cores and a list of runs,
CAMPAIGN/elements/<k>.txt, ordered longest first; run_tasks.sh works through
it as a queue, so a core picks up the next run as soon as it frees up. The
runs are assigned greedily, longest first, to the least-loaded core of all
elements (LPT), which keeps the cores of an element busy for about the same
time and so keeps the charged core-hours (C x element wall time) close to
the work.

Without --elements, E is the smallest number of elements whose predicted
wall time stays within the time limit (--time of CAMPAIGN/sbatch_opts or of
delftblue.sbatch) minus a margin of --margin x limit (default 20%, to absorb
an error in the cost model; a run that is not finished at the limit is
checkpointed and its element resubmitted, so nothing is lost, but the rest
of the element waits in the queue again). A run longer than that alone sets
the target to its own length.

tasks.txt stays the master list; no input.json is read for anything but its
cost. CAMPAIGN/packing.json records the parameters and the predicted wall
time per element. An existing elements/ directory is kept unless --force:
repacking while elements are queued or running would change what they run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I drops the script dir
import costmodel  # noqa: E402


def choose_elements(costs: dict[str, float], cores: int, target: float) -> int:
    """Smallest E whose LPT packing has every element within `target` hours."""
    work = sum(costs.values())
    e = max(1, int(work / (cores * target)))
    while max(costmodel.makespan([costs[d] for d in el], cores) for el in costmodel.lpt(costs, e, cores)) > target:
        e += 1
    return e


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaign", type=Path)
    ap.add_argument("--cores", type=int, default=16, help="cores per array element (--cpus-per-task)")
    ap.add_argument("--us", type=float, default=0.09, help="microseconds per molecule-step")
    ap.add_argument("--elements", type=int, help="number of array elements (default: from the time limit)")
    ap.add_argument("--margin", type=float, default=0.2, help="fraction of the time limit kept free")
    ap.add_argument("--force", action="store_true", help="replace an existing elements/ directory")
    args = ap.parse_args()
    camp = args.campaign.resolve()
    edir = camp / "elements"
    if edir.exists() and not args.force:
        sys.exit(f"pack.py: {edir} exists (use --force to repack; never while elements are queued)")

    costs = costmodel.task_costs(camp, args.us)
    limit = costmodel.time_limit_hours(camp)
    target = max(limit * (1 - args.margin), max(costs.values()))
    e = args.elements or choose_elements(costs, args.cores, target)
    elements = costmodel.lpt(costs, e, args.cores)
    walls = [costmodel.makespan([costs[d] for d in el], args.cores) for el in elements]

    if edir.exists():
        shutil.rmtree(edir)
    edir.mkdir()
    for k, el in enumerate(elements):
        (edir / f"{k}.txt").write_text("".join(d + "\n" for d in el))
    work = sum(costs.values())
    charged = args.cores * sum(walls)
    record = {"cores": args.cores, "us": args.us, "elements": e, "time_limit_h": limit,
              "target_h": target, "work_core_h": work, "charged_core_h": charged,
              "element_wall_h": walls, "element_runs": [len(el) for el in elements]}
    (camp / "packing.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(costs)} runs -> {e} elements x {args.cores} cores in {edir}")
    print(f"work {work:.1f} core-h, charged {charged:.1f} core-h ({charged / work:.3f} x work), "
          f"element wall {min(walls):.1f}-{max(walls):.1f} h (target {target:.1f} h, limit {limit:.1f} h)")


if __name__ == "__main__":
    main()
