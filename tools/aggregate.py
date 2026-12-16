#!/usr/bin/env python3
"""Pool `tools/analyse.py --json` results over replicas.

    python3 -I tools/aggregate.py INPUT [INPUT ...] --outdir DIR [--skip T] [--dH auto|X]

INPUT is an analyse --json file (a list of results) or a run directory
(`RUN` or `RUN/out`, analysed here with --skip and --dH). Runs are grouped
by (campaign group, member, grid point), taken from the label that
hpc/make_campaign.py writes ("<group> <member>[_<grid>]_r<replica> (dW ..)")
or, failing that, from the path `.../<group>/<member>[_<grid>]_r<k>/out`.

Pooling (one CSV and one JSON per group in DIR):

* The Onsager coefficients L_EE, L_ED, L_DD and eta are averaged first
  (weighted by sampled time), and the ratios (lambda_0, lambda_R, h_ED,
  D_12, lambda_R_BB) are formed from the pooled averages: a ratio of
  averages, not an average of noisy ratios (which is biased).
* Standard errors are jackknife errors over the units: the correlator
  segments of all replicas when every run has them (replicas x segments),
  else the replicas. The temperature and composition entering the ratios
  are the pooled values in every jackknife sample (their errors are small
  in comparison).
* zeta (= zeta_short) and zeta_full are pooled over replicas only, from the
  per-replica Einstein-Helfand trace values (mean removed over the whole
  analysed interval, bridge-corrected). Per-segment values are not used:
  a segment's own mean would bias the trace by -2 tau_P var / T_seg, K
  times more than over the whole run, and the slow chemical part of the
  pressure (tau_int(N_D) of order 10^2) makes that bias visible.
* Statics: K = V <N_D> / <N_M>^2 from the pooled <N_D> and k_d = total
  dissociations / sum(duration <N_D>), with jackknife errors over replicas.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import types
from pathlib import Path

import numpy as np


def _load_analyse() -> types.ModuleType:
    """tools/analyse.py, compiled from its source (python3 -I does not put
    the script's directory on sys.path; compiling directly also avoids a
    stale __pycache__ entry after an edit within the same second)."""
    path = Path(__file__).resolve().parent / "analyse.py"
    mod = types.ModuleType("analyse")
    mod.__file__ = str(path)
    sys.modules["analyse"] = mod   # dataclasses look the module up by name
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102 (our own file)
    return mod


analyse = _load_analyse()

#: Label written by hpc/make_campaign.py: "<group> <name>_r<replica> (dW ...)".
LABEL = re.compile(r"^(?P<group>\S+) (?P<name>\S+)_r(?P<rep>\d+)(?:\s|$)")
#: Transport quantities pooled linearly (over segments when available)
#: before the ratios are formed.
LINEAR = ("L_EE", "L_ED", "L_DD", "eta")
#: Pooled over replicas only (see the module docstring).
PER_REPLICA = ("zeta", "zeta_full")
#: Quantities written per group (in this order).
REPORTED = ("lambda_0", "lambda_eq", "lambda_R", "lambda_R_BB", "h_ED_over_dH_half", "D_12",
            "eta", "zeta", "zeta_full", "L_EE", "L_ED", "L_DD", "K_bound", "k_d", "x_D", "T")


def group_key(r: dict) -> tuple[str, str, str]:
    """(group, member, grid) of one analyse result."""
    m = LABEL.match(r.get("label", "") or "")
    if m:
        group, name = m["group"], m["name"]
    else:
        run_dir = Path(r["run"])
        run_dir = run_dir.parent if run_dir.name == "out" else run_dir
        group, name = run_dir.parent.name, re.sub(r"_r\d+$", "", run_dir.name)
    member, _, grid = name.partition("_")
    return group, member, grid


def load(inputs: list[Path], skip: float, dh) -> list[dict]:
    """analyse results from JSON files or run directories."""
    results = []
    for p in inputs:
        if p.is_file():
            data = json.loads(p.read_text())
            results.extend(data if isinstance(data, list) else [data])
        else:
            out = p if (p / "series.json").exists() else p / "out"
            results.append(analyse.analyse(out, None, dh, skip))
    return results


def _num(x) -> float:
    """A number from analyse JSON (strict JSON writes NaN as null)."""
    return float("nan") if x is None else float(x)


def _value(x) -> float:
    return _num(x["value"] if isinstance(x, dict) else x)


def transport_units(runs: list[dict]) -> tuple[list[dict], str]:
    """Jackknife units: (weight, linear transport values). Segments of all
    replicas when every run has them, else one unit per replica."""
    if all(r["transport"].get("segments") for r in runs):
        units = [{"weight": seg["weight"], **{k: _num(seg[k]) for k in LINEAR}}
                 for r in runs for seg in r["transport"]["segments"]]
        return units, f"jackknife over {len(units)} segments of {len(runs)} replicas"
    units = [{"weight": r["time"], **{k: _value(r["transport"][k]) for k in LINEAR}} for r in runs]
    return units, f"jackknife over {len(units)} replicas"


def weighted_means(units: list[dict], keys: tuple[str, ...]) -> dict:
    w = np.array([u["weight"] for u in units], dtype=float)
    return {k: float(np.dot(w, [u[k] for u in units]) / w.sum()) for k in keys}


def pooled_transport(units: list[dict], temp: float, v: float, n_mol: int, nd: float,
                     dh: float | None) -> dict:
    """Weighted means of the linear quantities, then the derived ratios."""
    res = weighted_means(units, LINEAR)
    res.update(analyse.derived(res["L_EE"], res["L_ED"], res["L_DD"], temp, v, n_mol, nd, dh))
    return res


def pooled_statics(runs: list[dict]) -> dict:
    """Pooled <N_D>, K and k_d of a set of replicas (weights: analysed time)."""
    w = np.array([r["time"] for r in runs], dtype=float)
    nd = float(np.dot(w, [_value(r["statics"]["ND_bound"]) for r in runs]) / w.sum())
    v, n_mol = runs[0]["V"], runs[0]["N"]
    res = {"ND_bound": nd, "K_bound": v * nd / (n_mol - 2.0 * nd) ** 2,
           "T": float(np.dot(w, [_value(r["statics"]["T_meas"]) for r in runs]) / w.sum())}
    kin = [r.get("kinetics", {}) for r in runs]
    if all("dissociations" in k and k.get("duration", 0) > 0 for k in kin):
        exposure = sum(k["duration"] * _value(r["statics"]["ND_bound"]) for k, r in zip(kin, runs))
        res["k_d"] = sum(k["dissociations"] for k in kin) / exposure if exposure > 0 else float("nan")
    return res


def aggregate_group(runs: list[dict]) -> dict:
    """Pooled values and jackknife errors of one group of replicas."""
    v, n_mol = runs[0]["V"], runs[0]["N"]
    st = pooled_statics(runs)
    st_loo = [pooled_statics(runs[:i] + runs[i + 1:]) for i in range(len(runs))] if len(runs) > 1 else []
    q: dict[str, dict] = {}
    for k in ("K_bound", "k_d", "T"):
        if k in st:
            q[k] = analyse.est(st[k], analyse.jackknife_se([s[k] for s in st_loo]) if st_loo else float("nan"),
                               f"jackknife over {len(runs)} replicas")
    dhs = {r.get("dH") for r in runs}
    dh = runs[0].get("dH")
    notes = [] if len(dhs) == 1 else [f"replicas disagree on dH: {sorted(map(str, dhs))}; using {dh}"]
    if all("transport" in r for r in runs):
        units, src = transport_units(runs)
        full = pooled_transport(units, st["T"], v, n_mol, st["ND_bound"], dh)
        loo = [pooled_transport(units[:i] + units[i + 1:], st["T"], v, n_mol, st["ND_bound"], dh)
               for i in range(len(units))] if len(units) > 1 else []
        for k, val in full.items():
            q[k] = analyse.est(val, analyse.jackknife_se([r[k] for r in loo]) if loo else float("nan"), src)
        keys = tuple(k for k in PER_REPLICA if all(k in r["transport"] for r in runs))
        if keys:
            reps = [{"weight": r["time"], **{k: _value(r["transport"][k]) for k in keys}} for r in runs]
            full = weighted_means(reps, keys)
            loo = [weighted_means(reps[:i] + reps[i + 1:], keys) for i in range(len(reps))] \
                if len(reps) > 1 else []
            for k in keys:
                q[k] = analyse.est(full[k], analyse.jackknife_se([r[k] for r in loo]) if loo else float("nan"),
                                   f"jackknife over {len(reps)} replicas (EH trace per replica)")
    return {"quantities": q, "dH": dh, "replicas": len(runs), "notes": notes,
            "runs": [r["run"] for r in runs]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="analyse --json files or run directories")
    ap.add_argument("--outdir", type=Path, required=True, help="directory for the CSV and JSON files")
    ap.add_argument("--skip", type=float, default=0.0, help="--skip for run directories")
    ap.add_argument("--dH", default="auto", help="--dH for run directories")
    args = ap.parse_args()
    dh = args.dH if args.dH == "auto" else float(args.dH)
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in load(args.inputs, args.skip, dh):
        if "statics" in r:
            groups.setdefault(group_key(r), []).append(r)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for (group, member, grid), runs in sorted(groups.items()):
        agg = aggregate_group(runs)
        agg.update(group=group, member=member, grid=grid)
        stem = "__".join(x for x in (group, member, grid) if x)
        (args.outdir / f"{stem}.json").write_text(json.dumps(analyse.jsonable(agg), indent=1, allow_nan=False))
        with (args.outdir / f"{stem}.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["group", "member", "grid", "quantity", "value", "se", "se_source"])
            for k in REPORTED:
                if k in agg["quantities"]:
                    e = agg["quantities"][k]
                    wr.writerow([group, member, grid, k, repr(e["value"]), repr(e["se"]), e["src"]])
        print(f"{stem}: {len(runs)} replicas")
        for k in REPORTED:
            if k in agg["quantities"]:
                e = agg["quantities"][k]
                print(f"   {k:18s} {e['value']:.5g} +- {e['se']:.2g}" if math.isfinite(e["se"])
                      else f"   {k:18s} {e['value']:.5g}")
        for note in agg["notes"]:
            print(f"   NOTE: {note}")


if __name__ == "__main__":
    main()
