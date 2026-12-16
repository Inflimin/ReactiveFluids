#!/usr/bin/env python3
"""Analyse one or more rfmd output directories.

    python3 tools/analyse.py RUN_OUT [RUN_OUT ...] [--json result.json]
                             [--window T1 T2]

For each directory (the `Output` of a run) it prints and returns:

* **Statics**: block means and standard errors of the dimer counts
  (geometric r < 0.8 and committed "bound"), potential energy, kinetic
  temperatures and pressure, and the equilibrium constant
  K = <N_D> V / <N_M>^2 (number-density units, ratio of means).
* **Structure**: S(k) of the centres of mass at the smallest wave vectors
  (whole run, first half, second half), a homogeneity check.
* **Kinetics** (from `events.csv`): association and dissociation rate
  constants of the committed state, the detailed-balance ratio
  k_a / k_d against K, and the integrated relaxation time of N_D.
* **Transport** (meaningful for NVE production only): Green-Kubo running
  integrals from `correlators.json`, read off as a plateau average over a
  time window, for the shear viscosity, bulk viscosity, the Onsager
  coefficients L_EE, L_ED, L_DD of energy and dimer flux, the thermal
  conductivities lambda_EE = L_EE / T^2 (local chemical equilibrium) and
  lambda_0 = (L_EE - L_ED^2 / L_DD) / T^2 (zero dimer flux: frozen), their
  difference lambda_R, the mutual diffusion coefficient D_12 and, with
  --dH, the Butler-Brokaw prediction of lambda_R (docs/DERIVATIONS.md §5). Einstein-Helfand values at the same window end are
  given for comparison. Self-diffusion from the MSD slope.

Formulas (reduced units, k_B = 1, molecule mass 1):

    eta    = 1/(V T)   int <(PV)_ab(0) (PV)_ab(t)> dt    (averaged over the
             three off-diagonal and three normal-difference components)
    zeta   = 1/(V T)   int <d(PV)(0) d(PV)(t)> dt,   PV = tr(PV)/3
    L_XY   = 1/(3 V)   int <X(0) . Y(t)> dt          (X, Y = J, J_D)

The integral from 0 to t of a multi-tau correlation is evaluated with the
trapezoidal rule on its (non-uniform) lag grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_series(out: Path) -> tuple[dict[str, np.ndarray], dict]:
    meta = json.loads((out / "series.json").read_text())
    raw = np.fromfile(out / "series.bin", dtype=meta["dtype"])
    ncol = len(meta["columns"])
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    return {c: raw[:, k] for k, c in enumerate(meta["columns"])}, meta


def block_mean(x: np.ndarray, blocks: int = 20) -> tuple[float, float]:
    """Mean and standard error from `blocks` contiguous blocks."""
    n = len(x) // blocks * blocks
    if n < blocks:
        return float(np.mean(x)), float("nan")
    b = x[:n].reshape(blocks, -1).mean(axis=1)
    return float(b.mean()), float(b.std(ddof=1) / math.sqrt(blocks))


def integrated_time(x: np.ndarray, dt: float) -> float:
    """Integrated autocorrelation time with Sokal's self-consistent window."""
    x = x - x.mean()
    n = len(x)
    if n < 10 or x.var() == 0.0:
        return float("nan")
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    acf /= acf[0]
    tau = 0.5
    for m in range(1, n):
        tau += acf[m]
        if m >= 5 * tau:
            break
    return float(tau * dt)


# ----------------------------------------------------------------------
# Statics and kinetics
# ----------------------------------------------------------------------

def statics(s: dict[str, np.ndarray], meta: dict, n_mol: int) -> dict:
    v = meta["volume"]
    stride = meta["stride"]
    res = {}
    for name, col in [("ND_geom", "ND_geom"), ("ND_bound", "ND_bound")]:
        res[name] = block_mean(s[col])
        res[f"tau_{name}"] = integrated_time(s[col], stride)
    res["U_per_N"] = block_mean(s["U"] / n_mol)
    res["T_trans"] = block_mean(2.0 * s["Ktr"] / (3.0 * n_mol))
    res["T_rot"] = block_mean(s["Krot"] / n_mol)
    res["P"] = block_mean((s["Pxx"] + s["Pyy"] + s["Pzz"]) / (3.0 * v))
    for name in ("geom", "bound"):
        nd = s[f"ND_{name}"]
        nm = n_mol - 2.0 * nd
        # K as a ratio of means; its error from blocks of the same ratio.
        blocks = 20
        n = len(nd) // blocks * blocks
        kb = (nd[:n].reshape(blocks, -1).mean(1) * v
              / nm[:n].reshape(blocks, -1).mean(1) ** 2)
        k = float(nd.mean() * v / nm.mean() ** 2)
        res[f"K_{name}"] = (k, float(kb.std(ddof=1) / math.sqrt(blocks)))
    return res


def kinetics(out: Path, s: dict[str, np.ndarray], meta: dict, n_mol: int) -> dict:
    path = out / "events.csv"
    if not path.exists():
        return {}
    t_end = float(s["t"][-1]) if len(s["t"]) else 0.0
    t_start = float(s["t"][0]) if len(s["t"]) else 0.0
    assoc = dissoc = 0
    lifetimes = []
    with path.open() as f:
        for row in csv.DictReader(f):
            if row.get("lifetime") in (None, ""):   # a line still being written
                continue
            kind = int(float(row["kind"]))
            if kind > 0:
                assoc += 1
            else:
                dissoc += 1
                lifetimes.append(float(row["lifetime"]))
    duration = t_end - t_start
    v = meta["volume"]
    nd = float(s["ND_bound"].mean())
    nm = n_mol - 2.0 * nd
    res = {"associations": assoc, "dissociations": dissoc, "duration": duration}
    if duration > 0 and nd > 0:
        k_d = dissoc / (duration * nd)                 # 1/tau per dimer
        k_a = assoc * v / (duration * nm * nm)         # volume/tau per pair of monomers
        res.update(k_d=k_d, k_a=k_a, K_kinetic=k_a / k_d if k_d > 0 else float("nan"),
                   k_d_rel_err=1.0 / math.sqrt(max(dissoc, 1)),
                   mean_lifetime=float(np.mean(lifetimes)) if lifetimes else float("nan"))
    return res


# ----------------------------------------------------------------------
# Transport
# ----------------------------------------------------------------------

def running_integral(lags: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = np.zeros_like(c)
    out[1:] = np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(lags))
    return out


def plateau(lags: np.ndarray, run: np.ndarray, window: tuple[float, float]) -> float:
    m = (lags >= window[0]) & (lags <= window[1])
    return float(run[m].mean()) if m.any() else float("nan")


def transport(out: Path, s: dict[str, np.ndarray], meta: dict, n_mol: int,
              window: tuple[float, float], dh: float | None = None) -> dict:
    cj = json.loads((out / "correlators.json").read_text())
    ch = {name: k for k, name in enumerate(cj["channels"])}
    lags = np.array([row[0] for row in cj["lags_and_values"]])
    vals = np.array([row[1] for row in cj["lags_and_values"]])
    means = np.array(cj["means"])
    v, t = cj["volume"], cj["temperature"]

    def acf(names: list[str], subtract_mean: bool = False) -> np.ndarray:
        c = np.mean([vals[:, ch[n]] for n in names], axis=0)
        if subtract_mean:
            c = c - np.mean([means[ch[n]] ** 2 for n in names])
        return c

    res: dict = {"window": list(window)}
    shear = ["Pxy", "Pxz", "Pyz", "Nxy", "Nyz", "Nzx"]
    eta_run = running_integral(lags, acf(shear)) / (v * t)
    res["eta_GK"] = plateau(lags, eta_run, window)
    zeta_run = running_integral(lags, acf(["Ptr"], subtract_mean=True)) / (v * t)
    res["zeta_GK"] = plateau(lags, zeta_run, window)

    jj = acf(["Jx", "Jy", "Jz"])
    dd = acf(["JDx", "JDy", "JDz"])
    ss = acf(["JpJDx", "JpJDy", "JpJDz"])
    jd = 0.5 * (ss - jj - dd)
    l_ee = plateau(lags, running_integral(lags, jj) / v, window)
    l_dd = plateau(lags, running_integral(lags, dd) / v, window)
    l_ed = plateau(lags, running_integral(lags, jd) / v, window)
    res.update(L_EE=l_ee, L_DD=l_dd, L_ED=l_ed,
               lambda_EE=l_ee / t**2,
               lambda_0=(l_ee - l_ed**2 / l_dd) / t**2 if l_dd > 0 else float("nan"),
               h_ED=l_ed / l_dd if l_dd > 0 else float("nan"))
    res["lambda_R"] = res["lambda_EE"] - res["lambda_0"]

    # Mutual diffusion. With species D (dimers, mass 2) and M (mass 1),
    # N_s = N_M + N_D species particles, x_D = N_D / N_s and zero momentum,
    # the Maxwell-Stefan interdiffusion current is J_c = J_D (1 + x_D) / 2,
    # so D_12 = (1 + x_D)^2 V L_DD / (4 N_s x_M x_D) (ideal mixture: the
    # thermodynamic factor is 1; its finite-density correction is not applied).
    nd = float(s["ND_bound"].mean())
    n_s = n_mol - nd
    x_d = nd / n_s
    x_m = 1.0 - x_d
    if x_d > 0:
        res["x_D"] = x_d
        res["D_12"] = (1 + x_d) ** 2 * v * l_dd / (4 * n_s * x_m * x_d)
        # Butler-Brokaw with Delta H per dimer (k_B = 1):
        #   lambda_R = n_s D_12 dH^2 x_M x_D / (T^2 (1 + x_D)^2)  =  (dH/2)^2 L_DD / T^2
        if dh is not None:
            res["dH"] = dh
            res["lambda_R_BB"] = n_s / v * res["D_12"] * dh**2 * x_m * x_d / (t**2 * (1 + x_d) ** 2)
            res["h_ED_over_dH_half"] = res["h_ED"] / (0.5 * dh)

    # Einstein-Helfand at the window end from the flux integrals.
    stride = meta["stride"]
    lag_steps = max(1, int(round(window[1] / stride)))
    if len(s["t"]) > 2 * lag_steps:
        def eh(cols: list[str]) -> float:
            vals_ = []
            for c in cols:
                x = s[c]
                d = x[lag_steps:] - x[:-lag_steps]
                vals_.append(np.mean(d * d))
            return float(np.mean(vals_)) / (2.0 * lag_steps * stride)
        res["eta_EH"] = eh(["IPxy", "IPxz", "IPyz", "IPyx", "IPzx", "IPzy"]) / (v * t)
        res["L_EE_EH"] = eh(["IJx", "IJy", "IJz"]) / v
        res["L_DD_EH"] = eh(["IJDx", "IJDy", "IJDz"]) / v

    msd = json.loads((out / "msd.json").read_text())["lag_msd"]
    m = np.array(msd)
    sel = (m[:, 0] >= window[0]) & (m[:, 0] <= max(window[1], 2 * window[0]))
    if sel.sum() >= 2:
        slope = np.polyfit(m[sel, 0], m[sel, 1], 1)[0]
        res["D_self_MSD"] = float(slope / 6.0)
    return res


def structure(out: Path, n_mol: int) -> dict:
    """S(k) = <|rho_k|^2> / N of the centres of mass at the sampled wave
    vectors (averaged over the three axes for each |k|), with the first and
    second half of the run separately: S(k_min) >> 1, or growing in time,
    flags clustering or phase separation."""
    meta = json.loads((out / "modes.json").read_text())
    qs = np.array(meta["wave_vectors"])
    ncol = 1 + 8 * len(qs)
    raw = np.fromfile(out / "modes.bin", dtype=meta["dtype"])
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    if len(raw) < 4:
        return {}
    res = {}
    kmag = np.linalg.norm(qs, axis=1)
    for k in sorted(set(np.round(kmag, 6))):
        idx = np.where(np.isclose(kmag, k))[0]
        sk = np.mean([raw[:, 1 + 8 * i] ** 2 + raw[:, 2 + 8 * i] ** 2 for i in idx], axis=0) / n_mol
        h = len(sk) // 2
        res[f"S({k:.4f})"] = (float(sk.mean()), float(sk[:h].mean()), float(sk[h:].mean()))
    return res


# ----------------------------------------------------------------------

def analyse(out: Path, window: tuple[float, float], dh: float | None = None) -> dict:
    # Partial runs (before their first checkpoint) have no summary yet.
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    used = out / "input.used.json"
    inp = json.loads((used if used.exists() else out.parent / "input.json").read_text())
    n_mol = int(inp["N"])
    s, meta = load_series(out)
    res = {"run": str(out), "label": summary.get("label", ""),
           "integrator": inp.get("Integrator"), "dt": inp["Dt"],
           "ensemble": inp["Production"]["Ensemble"],
           "time": float(s["t"][-1] - s["t"][0]) if len(s["t"]) else 0.0,
           "statics": statics(s, meta, n_mol),
           "kinetics": kinetics(out, s, meta, n_mol),
           "structure": structure(out, n_mol) if (out / "modes.json").exists() else {}}
    if inp["Production"]["Ensemble"] == "Nve" and (out / "correlators.json").exists():
        res["transport"] = transport(out, s, meta, n_mol, window, dh)
    return res


def fmt(x) -> str:
    if isinstance(x, tuple) and len(x) == 2:
        return f"{x[0]:.5g} +- {x[1]:.2g}"
    if isinstance(x, float):
        return f"{x:.5g}"
    return str(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--window", nargs=2, type=float, default=(5.0, 20.0),
                    help="plateau window for Green-Kubo integrals (time units)")
    ap.add_argument("--json", type=Path, help="write all results to this file")
    ap.add_argument("--dH", type=float, default=None,
                    help="reaction enthalpy per dimer (e.g. dU_vH - T from data/family_*.json) "
                         "for the Butler-Brokaw prediction")
    args = ap.parse_args()
    results = []
    for out in args.runs:
        r = analyse(out, tuple(args.window), args.dH)
        results.append(r)
        print(f"== {r['run']}  [{r['label']}]  {r['integrator']} dt {r['dt']}  time {r['time']:.0f}")
        for section in ("statics", "kinetics", "structure", "transport"):
            for k, val in r.get(section, {}).items():
                print(f"   {section:9s} {k:14s} {fmt(val)}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
