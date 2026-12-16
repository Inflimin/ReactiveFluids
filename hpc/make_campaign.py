#!/usr/bin/env python3
"""Expand a campaign specification into run directories.

    python3 hpc/make_campaign.py SPEC.json OUTDIR

SPEC.json:

    {
      "family": "data/family_geometry.json",
      "base": { ...rfmd input fields shared by every run... },
      "groups": [
        {"name": "stageB", "members": ["B7", "B10", "B20"], "replicas": 8,
         "grid": {"Density": [0.01, 0.03]},          # optional: Cartesian product
         "set": {"Production": {"Time": 20000.0}}}   # optional: overrides (deep merge)
      ]
    }

Each run gets OUTDIR/<group>/<member>_<grid values>_r<replica>/input.json with
the member's potential parameters copied from the family file ("Dimers":
"auto" inserts the ideal-mixture equilibrium count), a seed derived
from the run name (stable when groups are added or reordered) and a label.
OUTDIR/tasks.txt lists the run directories (absolute paths) for
hpc/submit.sh; OUTDIR/campaign.json records the spec, the family file's
SHA-256 and the git commit.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def ideal_dimers(k: float, n: int, density: float) -> int:
    """Dimer count of an ideal 2A <-> A2 mixture: N_D = K (N - 2 N_D)^2 / V."""
    v = n / density
    # 4K x^2 - (4KN + V) x + K N^2 = 0, smaller root
    a, b, c = 4 * k, -(4 * k * n + v), k * n * n
    return round((-b - (b * b - 4 * a * c) ** 0.5) / (2 * a))


def seed_of(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:6], "little")


def main() -> None:
    spec_path, outdir = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    spec = json.loads(spec_path.read_text())
    repo = Path(__file__).resolve().parent.parent
    family_path = repo / spec["family"]
    family = json.loads(family_path.read_text())
    members = {row["name"]: row for row in family["rows"]}
    tasks = []
    for group in spec["groups"]:
        grid = group.get("grid", {})
        keys = list(grid)
        for member in group["members"]:
            row = members[member]
            for values in itertools.product(*(grid[k] for k in keys)) if keys else [()]:
                for rep in range(group.get("replicas", 1)):
                    tag = "_".join(f"{k}{v}" for k, v in zip(keys, values))
                    name = f"{member}{'_' + tag if tag else ''}_r{rep}"
                    inp = deep_merge(spec["base"], group.get("set", {}))
                    inp.update(dict(zip(keys, values)))
                    inp["Potential"] = row["params"]
                    if inp.get("Dimers") == "auto":   # ideal-mixture estimate at T = 1
                        inp["Dimers"] = ideal_dimers(row["K_T1"], inp["N"], inp["Density"])
                    inp["Seed"] = seed_of(f"{group['name']}/{name}")
                    inp["Label"] = f"{group['name']} {name} (dW {row['dW']})"
                    inp.setdefault("Output", "out")
                    d = outdir / group["name"] / name
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "input.json").write_text(json.dumps(inp, indent=1) + "\n")
                    tasks.append(str(d))
    (outdir / "tasks.txt").write_text("\n".join(tasks) + "\n")
    git = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty"],
                         capture_output=True, text=True).stdout.strip()
    record = {"spec": spec, "git": git,
              "family_sha256": hashlib.sha256(family_path.read_bytes()).hexdigest(),
              "runs": len(tasks)}
    (outdir / "campaign.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(tasks)} runs in {outdir} (tasks.txt)")


if __name__ == "__main__":
    main()
