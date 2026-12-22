#!/usr/bin/env python3
"""Expand a campaign specification into run directories.

    python3 -I hpc/make_campaign.py SPEC.json OUTDIR [--allow-dirty]

SPEC.json:

    {
      "family": "data/family_geometry.json",
      "family_sha256": "<sha256 of the family file>",   # required: pins the potentials
      "DimersModel": "finite_density",                  # or "dilute" (see below)
      "finite_density": "data/finite_density_K.json",   # optional, this is the default
      "base": { ...rfmd input fields shared by every run... },
      "groups": [
        {"name": "stageB", "members": ["B7", "B10", "B20"], "replicas": 8,
         "grid": {"Density": [0.01, 0.03]},          # optional: Cartesian product
         "set": {"Production": {"Time": 20000.0}}}   # optional: overrides (deep merge)
      ]
    }

Each run gets OUTDIR/<group>/<member>_<grid values>_r<replica>/input.json with
the member's potential parameters copied verbatim from the family file, a
seed derived from the run name (stable when groups are added or reordered)
and a label. input.json holds rfmd input fields only.

Initial composition, "Dimers": "auto". The run starts with the equilibrium
number of dimers of an ideal mixture with equilibrium constant K,
N_D = K (N - 2 N_D)^2 / V (ideal_dimers). K depends on the "DimersModel":

* "finite_density" (default):
      K(T, rho) = K_T1 exp(-dU_vH_T1 (1/T - 1)) c(rho, N),
  the dilute van 't Hoff K of the member (its own K_T1 and dU_vH_T1 from the
  family file) times the measured finite-density factor c = K_eff / K_dilute
  at T = 1 (data/finite_density_K.json). Members with a high barrier (B9,
  B10 and above all B20) cannot relax their composition within a run, so
  they must start at the equilibrium composition of the state point; every
  member at the same (T, rho, N) then starts from the same count up to its
  small K(T) differences.
* "dilute": K_T1 of the member at every T and density (the behaviour before
  December 2026, kept to reproduce old campaigns).

Provenance: the SHA-256 of the family file must equal the spec's
"family_sha256", and the git tree must be clean (--allow-dirty overrides);
otherwise nothing is written. OUTDIR/tasks.txt lists the run directories
(absolute paths) for hpc/submit.sh; OUTDIR/campaign.json records the spec,
the git commit, both hashes, the dirty flag and, per run, the dimer count and
where it came from (dimers_source). A table of the dimer counts is printed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FINITE_DENSITY_DEFAULT = "data/finite_density_K.json"


def deep_merge(a: dict, b: dict) -> dict:
    """Copy of `a` with `b` merged in; nested dicts are merged, other values replaced."""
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


def k_from_count(dimers: float, n: int, density: float) -> float:
    """Equilibrium constant K = n_D / n_M^2 = N_D V / (N - 2 N_D)^2 of a measured mean count."""
    return dimers * (n / density) / (n - 2 * dimers) ** 2


def seed_of(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:6], "little")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FiniteDensityK:
    """The table data/finite_density_K.json: c(rho, N) = K_eff / K_ref at T = 1."""

    def __init__(self, path: Path, k_ref: float):
        self.path = path
        self.table = json.loads(path.read_text())
        self.k_ref = k_ref
        for rho, entries in self.table["densities"].items():
            for e in entries:  # the rounded K printed in PILOT_RESULTS must match the counts
                k = k_from_count(e["dimers"], e["N_measured"], float(rho))
                if e.get("K_doc") is not None and abs(k - e["K_doc"]) > 0.006:
                    raise SystemExit(f"{path}: rho {rho}, N {e['N_measured']}: K from the count "
                                     f"{k:.4f} disagrees with K_doc {e['K_doc']}")

    def entry(self, density: float, n: int) -> tuple[float, dict]:
        """(c, entry) for a run: the entry for this N if there is one, else the large-N entry."""
        for rho, entries in self.table["densities"].items():
            if math.isclose(float(rho), density, rel_tol=1e-9):
                e = next((e for e in entries if e["N"] == n), None) or next(e for e in entries if e["N"] is None)
                return k_from_count(e["dimers"], e["N_measured"], density) / self.k_ref, e
        raise SystemExit(f"{self.path}: no finite-density K for Density {density}; "
                         "add a measured entry or use \"DimersModel\": \"dilute\"")


def initial_dimers(model: str, row: dict, inp: dict, fdk: FiniteDensityK | None) -> tuple[int, float, str]:
    """(dimers, K used, source text) for a run with "Dimers": "auto"."""
    n, rho, t = inp["N"], inp["Density"], inp["Temperature"]
    if model == "dilute":
        return ideal_dimers(row["K_T1"], n, rho), row["K_T1"], "dilute K_T1 (family file), T ignored"
    k_dilute = row["K_T1"] * math.exp(-row["dU_vH_T1"] * (1 / t - 1))
    c, e = fdk.entry(rho, n)
    k = k_dilute * c
    src = (f"K_T1 exp(-dU_vH_T1 (1/T-1)) x c(rho={rho}) = {c:.4f} [{e['source']}"
           f"{'; UNCERTAIN' if e.get('uncertain') else ''}]")
    return ideal_dimers(k, n, rho), k, src


def git_state() -> tuple[str, bool]:
    """(git describe of the repository, True if a tracked file has uncommitted changes).

    Untracked files (build output, scratch) do not count, as in hpc/build.sh.
    """
    describe = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"],
                              capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True)
    if status.returncode != 0:
        raise SystemExit(f"git status failed in {REPO}: {status.stderr.strip()}")
    return describe, bool(status.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--allow-dirty", action="store_true",
                    help="build from a git tree with uncommitted changes (recorded in campaign.json)")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    outdir = args.outdir.resolve()

    # --- provenance checks before anything is written ---------------------
    family_path = REPO / spec["family"]
    family_sha = sha256_of(family_path)
    if "family_sha256" not in spec:
        raise SystemExit(f"{args.spec}: no \"family_sha256\"; pin the family file (its sha256 is {family_sha})")
    if spec["family_sha256"] != family_sha:
        raise SystemExit(f"{family_path} has sha256 {family_sha}, but the spec pins "
                         f"{spec['family_sha256']}: the potentials are not the ones the campaign was designed for")
    git, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"the git tree {REPO} has uncommitted changes ({git}); commit them or pass --allow-dirty")

    family = json.loads(family_path.read_text())
    members = {row["name"]: row for row in family["rows"]}
    model = spec.get("DimersModel", "finite_density")
    if model not in ("finite_density", "dilute"):
        raise SystemExit(f"DimersModel must be \"finite_density\" or \"dilute\", not {model!r}")
    fdk = fdk_path = None
    if model == "finite_density":
        fdk_path = REPO / spec.get("finite_density", FINITE_DENSITY_DEFAULT)
        fdk = FiniteDensityK(fdk_path, family["K_ref_T1"])

    # --- expand the groups ---------------------------------------------------
    tasks, runs = [], []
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
                    record = {"run": f"{group['name']}/{name}", "group": group["name"], "member": member,
                              "N": inp["N"], "Density": inp["Density"], "Temperature": inp["Temperature"]}
                    if inp.get("Dimers") == "auto":
                        inp["Dimers"], record["K"], record["dimers_source"] = initial_dimers(model, row, inp, fdk)
                    else:
                        record["K"], record["dimers_source"] = None, "given in the spec"
                    record["Dimers"] = inp["Dimers"]
                    inp["Seed"] = seed_of(f"{group['name']}/{name}")
                    inp["Label"] = f"{group['name']} {name} (dW {row['dW']})"
                    inp.setdefault("Output", "out")
                    d = outdir / group["name"] / name
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "input.json").write_text(json.dumps(inp, indent=1) + "\n")
                    tasks.append(str(d))
                    runs.append(record)
    (outdir / "tasks.txt").write_text("\n".join(tasks) + "\n")
    record = {"spec": spec, "git": git, "dirty": dirty,
              "family_sha256": family_sha, "family_sha256_pinned": spec["family_sha256"],
              "DimersModel": model,
              "finite_density": str(fdk_path.relative_to(REPO)) if fdk_path else None,
              "finite_density_sha256": sha256_of(fdk_path) if fdk_path else None,
              "runs": len(tasks), "run_records": runs}
    (outdir / "campaign.json").write_text(json.dumps(record, indent=1) + "\n")
    print_dimer_table(runs)
    print(f"{len(tasks)} runs in {outdir} (tasks.txt); DimersModel {model}"
          f"{'; DIRTY git tree' if dirty else ''}")


def print_dimer_table(runs: list[dict]) -> None:
    """One line per distinct (group, member, T, rho, N): the initial dimer count and its K."""
    seen = {}
    for r in runs:
        seen.setdefault((r["group"], r["member"], r["Temperature"], r["Density"], r["N"]), r)
    print(f"{'group':16s} {'member':6s} {'T':>5s} {'rho':>5s} {'N':>5s} {'K':>7s} {'Dimers':>6s}")
    for (g, m, t, rho, n), r in seen.items():
        k = f"{r['K']:7.3f}" if r["K"] is not None else f"{'-':>7s}"
        flag = "  (uncertain c(rho))" if "UNCERTAIN" in r["dimers_source"] else ""
        print(f"{g:16s} {m:6s} {t:5.2f} {rho:5.2f} {n:5d} {k} {r['Dimers']:6d}{flag}")


if __name__ == "__main__":
    sys.exit(main())
