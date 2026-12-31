#!/usr/bin/env python3
"""Why does the dimer count relax more slowly than the reaction events suggest?

    python3 -I tools/composition_relaxation.py RUN_OUT_DIR... [--json OUT.json]
        [--dU -8.68] [--cv-per-molecule 2.5] [--t1 10]

Each RUN_OUT_DIR is the `out/` directory of one run (series.bin, series.json,
events.csv, input.used.json). Runs are grouped by their member ("Barrier"
name in input.used.json, else the parent directory name up to "_r") and
pooled per group. Read-only; numpy only.

Three measurements per group:

1. Rate constants from the events, as tools/analyse.py counts them:
   k_d = dissociations / (T <N_D>), k_a = associations V / (T <N_M>^2), and
   the predicted relaxation times of the dimer count
       1/tau_iso = k_d (1 + 4 K n_M)                      (fixed T)
       1/tau_NVE = k_d (1 + 4 K n_M + N_D dU^2/(T^2 C_V)) (fixed energy)
   (docs/results_sections/02_equilibrium_kinetics.md, section 2d).

2. Short-lived bonds and re-binding. Most "bonds" counted by the bound-state
   definition may live only a fraction of a time unit (a pair that crosses
   into the bound state and straight out again: recrossing). They count as
   one association and one dissociation but change the composition only for
   that moment. f_long(w) is the fraction of dissociations whose bond lived
   at least w; on time scales longer than w the composition relaxes with
       k_d,eff = f_long k_d, k_a,eff = f_long k_a  (K unchanged),
       tau_eff(w) = tau / f_long(w).
   The survival function S(t) of the bond lifetimes is also fitted as
   f_c exp(-k_c t) for t >= 20: if the long-lived bonds are one exponential
   population, k_c = f_c k_d (a consistency check; bonds still alive at the
   end of a run are not in the list, which biases the tail slightly).
   Re-binding: for every dissociation of a pair (i, j), the time until the
   same pair associates again. P_reb(w) is the fraction re-bound within w
   (dissociations later than t_end - w are left out: censored). A
   dissociation that is undone by the same pair within w changes the
   composition only for that short time, so the rate that relaxes the
   composition on time scales longer than w is
       k_d,eff(w) = k_d (1 - P_reb(w)),  and likewise k_a,eff(w),
   and tau_eff(w) = tau / (1 - P_reb(w)). Also: the distribution of bond
   lifetimes (fraction shorter than w, against 1 - exp(-k_d w) for a
   single exponential).

3. The autocorrelation C(t) of the dimer count N_D(t) (series column
   ND_bound), pooled over the replicas of a group around the group mean,
   normalised by C(0). Fitted as A exp(-t/tau) over [t1, t2] (log-linear
   least squares, t2 where C first falls below 0.1 or at T_run/5), so a
   fast part (flickering bonds) shows as A < 1. Errors: jackknife over the
   replicas (leave one run out).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

WINDOWS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)


def load_run(out: Path) -> dict:
    meta = json.loads((out / "series.json").read_text())
    cols = meta["columns"]
    raw = np.fromfile(out / "series.bin", dtype=meta["dtype"])
    raw = raw[: len(raw) // len(cols) * len(cols)].reshape(-1, len(cols))
    t = raw[:, cols.index("t")]
    nd = raw[:, cols.index("ND_bound")]
    inp_path = out / "input.used.json"
    inp = json.loads(inp_path.read_text()) if inp_path.exists() else {}
    member = inp.get("Barrier") or inp.get("Member") or out.parent.name.rsplit("_r", 1)[0]
    ev = np.genfromtxt(out / "events.csv", delimiter=",", names=True, invalid_raise=False)
    ev = np.atleast_1d(ev)
    ev = ev[np.isfinite(ev["lifetime"])] if len(ev) else ev
    return {"out": str(out), "member": str(member), "t": t, "nd": nd,
            "stride": float(meta["stride"]), "volume": float(meta["volume"]), "n": int(meta["n"]),
            "events": ev}


def rebinding(run: dict) -> dict:
    """Re-binding times and bond lifetimes of one run (events inside the series)."""
    t0, t_end = float(run["t"][0]), float(run["t"][-1])
    ev = run["events"]
    ev = ev[(ev["t"] > t0) & (ev["t"] <= t_end)] if len(ev) else ev
    assoc_by_pair: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
    diss = []
    lifetimes = []
    for row in ev:
        pair = (min(int(row["i"]), int(row["j"])), max(int(row["i"]), int(row["j"])))
        if row["kind"] > 0:
            assoc_by_pair[pair].append(float(row["t"]))
        else:
            diss.append((float(row["t"]), pair))
            lifetimes.append(float(row["lifetime"]))
    gaps = []                       # (t_d, time to same-pair re-association or inf)
    for t_d, pair in diss:
        times = assoc_by_pair.get(pair, [])
        k = int(np.searchsorted(times, t_d, side="right"))
        gaps.append((t_d, times[k] - t_d if k < len(times) else math.inf))
    n_assoc = sum(len(v) for v in assoc_by_pair.values())
    return {"t0": t0, "t_end": t_end, "dissociations": len(diss), "associations": n_assoc,
            "gaps": np.array(gaps).reshape(-1, 2), "lifetimes": np.array(lifetimes)}


def p_rebound(gap_sets: list[tuple[np.ndarray, float]], w: float) -> tuple[float, int, int]:
    """Pooled fraction of dissociations re-bound by the same pair within w."""
    hit = tot = 0
    for gaps, t_end in gap_sets:
        ok = gaps[:, 0] <= t_end - w
        tot += int(ok.sum())
        hit += int((gaps[ok, 1] <= w).sum())
    return (hit / tot if tot else math.nan), hit, tot


def survival_fit(life: np.ndarray, k_d: float, t_from: float = 20.0) -> dict:
    """S(t) = f_c exp(-k_c t) through the lifetime survival for t >= t_from."""
    if len(life) < 20:
        return {}
    life = np.sort(life)
    s_from = float(np.mean(life >= t_from))
    if s_from <= 0:
        return {}
    t_hi = float(np.quantile(life[life >= t_from], 0.9))
    grid = np.linspace(t_from, t_hi, 40)
    surv = 1.0 - np.searchsorted(life, grid, side="left") / len(life)
    ok = surv > 0
    slope, icpt = np.polyfit(grid[ok], np.log(surv[ok]), 1)
    f_c, k_c = float(math.exp(icpt)), float(-slope)
    return {"f_c": f_c, "k_c": k_c, "f_c_k_d": f_c * k_d, "ratio_k_c_over_f_c_k_d": k_c / (f_c * k_d),
            "window": [t_from, t_hi], "S(t_from)": s_from}


def acf_sum(x: np.ndarray, nlag: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum over origins of x(s) x(s + lag) and the number of pairs, lag < nlag."""
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    s = np.fft.irfft(f * np.conj(f))[:nlag]
    return s, (n - np.arange(nlag)).astype(float)


def fit_exp(lags: np.ndarray, c: np.ndarray, t1: float, t_max: float) -> dict:
    """A exp(-t/tau) through the normalised C over [t1, t2]."""
    below = np.nonzero((lags > t1) & (c < 0.1))[0]
    t2 = min(float(lags[below[0]]) if len(below) else t_max, t_max)
    sel = (lags >= t1) & (lags <= t2) & (c > 0)
    if sel.sum() < 5:
        return {"tau": math.nan, "A": math.nan, "t2": t2}
    slope, icpt = np.polyfit(lags[sel], np.log(c[sel]), 1)
    return {"tau": float(-1.0 / slope) if slope < 0 else math.inf, "A": float(math.exp(icpt)), "t2": t2}


def nd_acf(runs: list[dict], t1: float) -> dict:
    stride = runs[0]["stride"]
    t_run = min(float(r["t"][-1] - r["t"][0]) for r in runs)
    nlag = int(t_run / 5 / stride) + 1
    mean = float(np.mean(np.concatenate([r["nd"] for r in runs])))
    parts = [acf_sum(r["nd"] - mean, nlag) for r in runs]
    lags = np.arange(nlag) * stride

    def pooled(idx: list[int]) -> np.ndarray:
        s = sum(parts[k][0] for k in idx)
        m = sum(parts[k][1] for k in idx)
        c = s / m
        return c / c[0]

    allidx = list(range(len(runs)))
    c = pooled(allidx)
    fit = fit_exp(lags, c, t1, t_run / 5)
    tau_int = float(np.trapezoid(c[lags <= fit["t2"]], lags[lags <= fit["t2"]])) if np.isfinite(fit["t2"]) else math.nan
    jk_tau, jk_a = [], []
    if len(runs) > 2:
        for k in allidx:
            f = fit_exp(lags, pooled([m for m in allidx if m != k]), t1, t_run / 5)
            jk_tau.append(f["tau"])
            jk_a.append(f["A"])
    n = len(jk_tau)

    def jk_se(v: list[float]) -> float:
        v = np.array(v)
        return float(math.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2))) if n > 2 and np.all(np.isfinite(v)) else math.nan

    probe = {f"C({x:g})": float(np.interp(x, lags, c)) for x in (1, 5, 10, 50, 100, 300, 1000) if x <= lags[-1]}
    return {"mean_ND": mean, "var_ND": float(sum(p[0][0] for p in parts) / sum(p[1][0] for p in parts)),
            "tau_fit": fit["tau"], "tau_fit_se": jk_se(jk_tau), "A_fit": fit["A"], "A_fit_se": jk_se(jk_a),
            "fit_window": [t1, fit["t2"]], "tau_int_to_t2": tau_int, "probes": probe, "T_run": t_run}


def analyse_group(member: str, runs: list[dict], du: float, cv_per_mol: float, t1: float) -> dict:
    reb = [rebinding(r) for r in runs]
    n_mol, vol = runs[0]["n"], runs[0]["volume"]
    duration = sum(x["t_end"] - x["t0"] for x in reb)
    nd = float(np.mean(np.concatenate([r["nd"] for r in runs])))
    nm = n_mol - 2 * nd
    n_d = sum(x["dissociations"] for x in reb)
    n_a = sum(x["associations"] for x in reb)
    res: dict = {"member": member, "runs": [r["out"] for r in runs], "N": n_mol, "V": vol,
                 "duration_total": duration, "dissociations": n_d, "associations": n_a}
    if n_d == 0 or n_a == 0:
        res["note"] = "no reaction events (frozen member)"
        return res
    k_d = n_d / (duration * nd)
    k_a = n_a * vol / (duration * nm * nm)
    big_k = k_a / k_d
    n_m = nm / vol
    iso = 1 + 4 * big_k * n_m
    heat = nd * du * du / (cv_per_mol * n_mol)          # T = 1
    tau_iso = 1 / (k_d * iso)
    tau_nve = 1 / (k_d * (iso + heat))
    res.update(k_d=k_d, k_d_se=k_d / math.sqrt(n_d), k_a=k_a, K_kinetic=big_k, mean_ND=nd,
               tau_iso=tau_iso, tau_NVE=tau_nve, heat_term=heat, iso_term=iso)
    gap_sets = [(x["gaps"], x["t_end"]) for x in reb]
    life = np.concatenate([x["lifetimes"] for x in reb])
    table = []
    for w in WINDOWS:
        p, hit, tot = p_rebound(gap_sets, w)
        se = math.sqrt(p * (1 - p) / tot) if tot else math.nan
        table.append({"w": w, "P_reb": p, "P_reb_se": se, "rebound": hit, "counted": tot,
                      "tau_iso_eff": tau_iso / (1 - p), "tau_NVE_eff": tau_nve / (1 - p),
                      "life_short_frac": float(np.mean(life < w)) if len(life) else math.nan,
                      "life_short_exp": 1 - math.exp(-k_d * w)})
    res["rebinding"] = table
    for row in table:
        f_long = float(np.mean(life >= row["w"])) if len(life) else math.nan
        row["f_long"] = f_long
        row["tau_iso_long"] = tau_iso / f_long if f_long > 0 else math.inf
        row["tau_NVE_long"] = tau_nve / f_long if f_long > 0 else math.inf
        both = f_long * (1 - row["P_reb"])
        row["tau_NVE_long_reb"] = tau_nve / both if both > 0 else math.inf
    res["survival_fit"] = survival_fit(life, k_d)
    res["lifetime_median"] = float(np.median(life)) if len(life) else math.nan
    res["lifetime_mean"] = float(np.mean(life)) if len(life) else math.nan
    res["acf"] = nd_acf(runs, t1)
    return res


def fmt(x: float, nd: int = 3) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}g}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dU", type=float, default=-8.68, help="reaction energy per dimer (family value at T = 1)")
    ap.add_argument("--cv-per-molecule", type=float, default=2.5)
    ap.add_argument("--t1", type=float, default=10.0, help="start of the exponential fit window")
    args = ap.parse_args()
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for out in args.runs:
        try:
            r = load_run(out)
        except (OSError, ValueError, KeyError) as e:
            print(f"skip {out}: {e}", file=sys.stderr)
            continue
        groups[r["member"]].append(r)
    results = [analyse_group(m, rs, args.dU, args.cv_per_molecule, args.t1) for m, rs in groups.items()]
    for g in results:
        print(f"== {g['member']}: {len(g['runs'])} runs, {g['duration_total']:.0f} time units, "
              f"{g['dissociations']} dissociations, {g['associations']} associations")
        if "k_d" not in g:
            print("   " + g.get("note", ""))
            continue
        a = g["acf"]
        print(f"   k_d {g['k_d']:.4g} +- {g['k_d_se']:.2g}  K {g['K_kinetic']:.3f}  <N_D> {g['mean_ND']:.2f}  "
              f"lifetime mean {g['lifetime_mean']:.1f} median {g['lifetime_median']:.1f}")
        print(f"   predicted tau_iso {g['tau_iso']:.0f}  tau_NVE {g['tau_NVE']:.0f}  "
              f"(1 + 4 K n_M = {g['iso_term']:.3f}, heat term {g['heat_term']:.3f})")
        print(f"   N_D autocorrelation: A exp(-t/tau) over [{a['fit_window'][0]:g}, {fmt(a['fit_window'][1], 4)}]: "
              f"tau {fmt(a['tau_fit'], 4)} +- {fmt(a['tau_fit_se'], 2)}, A {fmt(a['A_fit'])} +- {fmt(a['A_fit_se'], 2)}; "
              f"integral to t2 {fmt(a['tau_int_to_t2'], 4)}; T_run {a['T_run']:.0f}")
        print("   " + "  ".join(f"{k} {v:.3f}" for k, v in a["probes"].items()))
        sf = g["survival_fit"]
        if sf:
            print(f"   lifetime survival for t >= {sf['window'][0]:g}: f_c {sf['f_c']:.3f}, k_c {sf['k_c']:.4g} "
                  f"(f_c k_d = {sf['f_c_k_d']:.4g}, ratio {sf['ratio_k_c_over_f_c_k_d']:.2f})")
        print(f"   {'w':>6} {'f_long':>7} {'exp(-k_d w)':>11} {'tau_iso/f':>9} {'tau_NVE/f':>9} {'P_reb':>14} {'NVE/(f(1-P))':>12}")
        for row in g["rebinding"]:
            print(f"   {row['w']:6g} {row['f_long']:7.3f} {1 - row['life_short_exp']:11.3f} {row['tau_iso_long']:9.0f} "
                  f"{row['tau_NVE_long']:9.0f} {row['P_reb']:7.3f} +- {row['P_reb_se']:.3f} {row['tau_NVE_long_reb']:12.0f}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
