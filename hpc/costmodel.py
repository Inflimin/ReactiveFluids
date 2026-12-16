"""Cost model and packing arithmetic shared by hpc/cost.py and hpc/pack.py.

The cost of a run is

    hours = N x (preparation steps + production steps) x us / 3.6e9,

with `us` the measured wall-clock microseconds per molecule-step including
sampling (0.084-0.09 on the development machine for RATTLE at N = 256-2048;
re-measure on the cluster with a pilot element and pass --us).

An array element runs its list on C cores as a dynamic queue (run_tasks.sh
starts the next run when a core frees up), so its wall time is the makespan
of list scheduling in file order, and Slurm charges C x that wall time.
"""

from __future__ import annotations

import heapq
import json
import re
from pathlib import Path

HPC = Path(__file__).resolve().parent


def run_hours(inp: dict, us: float) -> float:
    """Predicted single-core wall time (h) of one rfmd input at `us` us/molecule-step.

    Counts the Langevin preparation, the unsampled equilibration and the production.
    """
    prep = inp["Preparation"]
    prod = inp["Production"]
    steps = (prep["LangevinTime"] / prep.get("Dt", inp["Dt"])
             + (prod.get("EquilibrationTime", 0.0) + prod["Time"]) / inp["Dt"])
    return inp["N"] * steps * us * 1e-6 / 3600


def read_tasks(campaign: Path) -> list[str]:
    """The master run list, CAMPAIGN/tasks.txt (one absolute run directory per line)."""
    return (campaign / "tasks.txt").read_text().split()


def task_costs(campaign: Path, us: float) -> dict[str, float]:
    """Predicted hours of every run in tasks.txt, keyed by run directory."""
    return {d: run_hours(json.loads((Path(d) / "input.json").read_text()), us) for d in read_tasks(campaign)}


def read_elements(campaign: Path) -> list[list[str]] | None:
    """The packed element lists CAMPAIGN/elements/<k>.txt, k = 0, 1, ...; None if not packed."""
    edir = campaign / "elements"
    if not edir.is_dir():
        return None
    files = sorted((p for p in edir.glob("*.txt") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if [int(p.stem) for p in files] != list(range(len(files))):
        raise SystemExit(f"{edir}: element files are not numbered 0..{len(files) - 1}")
    return [p.read_text().split() for p in files]


def makespan(hours: list[float], cores: int) -> float:
    """Wall time of running `hours` in this order on `cores` cores, each run
    starting on the first core that becomes free (what run_tasks.sh does)."""
    free = [0.0] * cores
    for h in hours:
        heapq.heapreplace(free, free[0] + h)
    return max(free)


def lpt(costs: dict[str, float], elements: int, cores: int) -> list[list[str]]:
    """Longest-processing-time-first packing onto elements x cores.

    Runs are taken longest first and each goes to the least-loaded core of
    all elements. Within an element this is exactly the schedule that the
    dynamic queue of run_tasks.sh produces on a list ordered longest first,
    so the predicted element wall time is the load of its busiest core.
    Returns, per element, its runs longest first.
    """
    heap = [(0.0, k, c) for k in range(elements) for c in range(cores)]
    heapq.heapify(heap)
    out: list[list[str]] = [[] for _ in range(elements)]
    for d in sorted(costs, key=lambda d: (-costs[d], d)):
        load, k, c = heapq.heappop(heap)
        out[k].append(d)
        heapq.heappush(heap, (load + costs[d], k, c))
    return out


def parse_slurm_time(text: str) -> float:
    """Slurm --time value ([D-]HH:MM:SS, [D-]HH:MM, [D-]HH, MM, MM:SS) in hours."""
    days, _, rest = text.partition("-") if "-" in text else ("0", "", text)
    parts = [int(x) for x in rest.split(":")]
    if "-" in text:  # D-HH, D-HH:MM, D-HH:MM:SS
        h, m, s = (parts + [0, 0])[:3]
    elif len(parts) == 1:  # MM
        h, m, s = 0, parts[0], 0
    elif len(parts) == 2:  # MM:SS
        h, m, s = 0, parts[0], parts[1]
    else:
        h, m, s = parts
    return int(days) * 24 + h + m / 60 + s / 3600


def time_limit_hours(campaign: Path) -> float:
    """The element time limit: --time in CAMPAIGN/sbatch_opts (saved by
    submit.sh) if given there, else the #SBATCH --time of delftblue.sbatch."""
    opts = campaign / "sbatch_opts"
    lines = opts.read_text().splitlines() if opts.exists() else []
    lines += [ln[len("#SBATCH "):] for ln in (HPC / "delftblue.sbatch").read_text().splitlines()
              if ln.startswith("#SBATCH ")]
    for i, ln in enumerate(lines):
        m = re.fullmatch(r"(?:--time=|-t)(\S+)", ln.strip())
        if m:
            return parse_slurm_time(m.group(1))
        if ln.strip() in ("--time", "-t") and i + 1 < len(lines):
            return parse_slurm_time(lines[i + 1].strip())
    raise SystemExit("no --time in sbatch_opts or delftblue.sbatch")
