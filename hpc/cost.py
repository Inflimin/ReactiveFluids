#!/usr/bin/env python3
"""Core-hour estimate of a campaign directory made by make_campaign.py.

    python3 -I hpc/cost.py CAMPAIGN_DIR [--us 0.09] [--cores 16]

Prints, per group, the runs, their work (core-h) and the longest run, then
the work of the campaign, the core-hours Slurm will charge and the predicted
wall time of every array element. The charged core-hours are C x the wall
time of each element: from CAMPAIGN/elements/ (hpc/pack.py) if it exists,
else for the old layout of consecutive blocks of C runs of tasks.txt, all
started at once. The cost model (costmodel.run_hours) is

    hours of a run = N x (preparation steps + production steps) x us / 3.6e9,

with `us` the measured microseconds per molecule-step including sampling
(0.084-0.09 on the development machine for RATTLE at N = 256-2048; re-measure
on the cluster with a pilot element and pass --us).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I drops the script dir
import costmodel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("campaign", type=Path)
    ap.add_argument("--us", type=float, default=0.09, help="microseconds per molecule-step")
    ap.add_argument("--cores", type=int,
                    help="cores per element (default: packing.json, else 16)")
    args = ap.parse_args()
    camp = args.campaign.resolve()
    costs = costmodel.task_costs(camp, args.us)

    groups: dict[str, list] = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for d, hours in costs.items():
        g = groups[Path(d).parent.name]
        g[0] += 1
        g[1] += hours
        g[2] = max(g[2], hours)
    work = sum(costs.values())
    print(f"{'group':18s} {'runs':>5s} {'core-h':>8s} {'longest run h':>14s}")
    for name, (n, h, longest) in groups.items():
        print(f"{name:18s} {n:5d} {h:8.1f} {longest:14.1f}")
    print(f"{'total':18s} {len(costs):5d} {work:8.1f}")

    packing = camp / "packing.json"
    cores = args.cores or (json.loads(packing.read_text())["cores"] if packing.exists() else 16)
    elements = costmodel.read_elements(camp)
    if elements is None:
        tasks = costmodel.read_tasks(camp)
        elements = [tasks[i:i + cores] for i in range(0, len(tasks), cores)]
        layout = f"consecutive blocks of {cores} runs of tasks.txt (not packed)"
    else:
        layout = f"elements/ ({len(elements)} files)"
    walls = [costmodel.makespan([costs[d] for d in el], cores) for el in elements]
    charged = cores * sum(walls)
    limit = costmodel.time_limit_hours(camp)

    print(f"\nlayout: {layout}, {cores} cores per element, us = {args.us}")
    print(f"{'element':>7s} {'runs':>5s} {'work h':>8s} {'wall h':>7s}")
    for k, (el, wall) in enumerate(zip(elements, walls)):
        flag = "  > time limit" if wall > limit else ""
        print(f"{k:7d} {len(el):5d} {sum(costs[d] for d in el):8.1f} {wall:7.2f}{flag}")
    print(f"work {work:.1f} core-h; charged {charged:.1f} core-h ({charged / work:.3f} x work); "
          f"{len(elements)} elements, longest {max(walls):.1f} h")
    if max(walls) > limit:
        print(f"WARNING: {sum(w > limit for w in walls)} element(s) exceed the --time limit of {limit:.1f} h; "
              "they are checkpointed and resubmitted, which costs queue time", file=sys.stderr)


if __name__ == "__main__":
    main()
