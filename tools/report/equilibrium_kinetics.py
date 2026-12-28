#!/usr/bin/env python3
"""Section 2 of the christmas2026 report: equilibrium and kinetics.

    python3 tools/report/equilibrium_kinetics.py      (from the repository root)

Reads only
  results/christmas2026/runs/B_emd/<member>_r<k>.json         (NVE, T = 1, rho = 0.02, N = 1024)
  results/christmas2026/runs/A_thermo/<member>_Temperature<T>_r<k>.json   (CSVR, 5 T)
  results/christmas2026/pooled/{B_emd,A_thermo}/*.json        (only to cross-check the pooling)
  data/family_geometry.json, data/finite_density_K.json       (family constants, calibration)

and computes
  (a) K = V <N_D> / <N_M>^2 (geometric r < 0.8 and committed "bound" dimers),
      x_D = N_D / (N - N_D), per member, against the dilute K_T1 and the
      finite-density calibration K_eff; chi-square of a constant K over the
      reactive members (the fixed-K design); why NVE replicas scatter
      (replica-to-replica correlation of ln K with the conserved energy E);
  (b) van 't Hoff fits ln K = a - dU / T (weighted least squares), dH = dU - T,
      against the family's dilute dU_vH_T1 / dH_vH_T1;
  (c) rate constants k_d, k_a (pooled event counts), the slope of ln k against
      the barrier dW, an upper bound for the frozen B20, the detailed-balance
      ratio and the net change of N_D, Arrhenius activation energies, the
      chemical relaxation time and the within-run variance of N_D.

Pooling follows tools/aggregate.py: ratio of pooled means, k_d = total
dissociations / sum(duration <N_D>), jackknife over replicas. Runs whose
S(k_min) exceeds S_MAX in either half (clustering / nucleation) are excluded.

Writes figures to docs/figures/christmas2026/ and every quoted number to
results/christmas2026_report/02_equilibrium_kinetics.json.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = "results/christmas2026"
FIG = "docs/figures/christmas2026"
OUT = "results/christmas2026_report/02_equilibrium_kinetics.json"
MEMBERS_B = ["B6.5", "B7", "B8", "B9", "B10", "B20"]
MEMBERS_A = ["B6.5", "B7", "B8"]
TEMPS = [0.9, 0.95, 1.0, 1.05, 1.1]
S_MAX = 3.0          # homogeneity threshold on S(k_min) of either half of a run
CV_PER_MOLECULE = 2.5  # frozen heat capacity per molecule (ideal rigid linear rotor), estimate
TABLE: list[dict] = []
COLORS = {"B6.5": "#1f77b4", "B7": "#d62728", "B8": "#2ca02c", "B9": "#9467bd",
          "B10": "#ff7f0e", "B20": "#7f7f7f"}


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def record(name: str, value, error, source: str, note: str = "") -> None:
    """Append one quoted number to the machine-readable table."""
    def clean(x):
        if x is None:
            return None
        x = float(x)
        return x if math.isfinite(x) else None
    TABLE.append({"name": name, "value": clean(value), "error": clean(error),
                  "source": source, "note": note})


def jackknife(fn, runs: list) -> tuple[float, float]:
    """fn(all runs) and its jackknife SE over leave-one-out subsets."""
    full = fn(runs)
    if len(runs) < 2:
        return full, float("nan")
    loo = np.array([fn(runs[:i] + runs[i + 1:]) for i in range(len(runs))])
    n = len(runs)
    return full, float(math.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def wls(x, y, sy) -> dict:
    """Weighted straight-line fit y = a + b x; unscaled covariance."""
    x, y, sy = map(lambda v: np.asarray(v, float), (x, y, sy))
    w = 1.0 / sy**2
    A = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a, b = cov @ (A.T @ (w * y))
    chi2 = float(np.sum(w * (y - a - b * x) ** 2))
    dof = len(x) - 2
    return {"a": a, "b": b, "sa": math.sqrt(cov[0, 0]), "sb": math.sqrt(cov[1, 1]),
            "cov": cov, "chi2": chi2, "dof": dof, "p": chi2_sf(chi2, dof)}


def chi2_sf(x: float, k: int) -> float:
    """P(chi^2_k > x): regularised upper incomplete gamma Q(k/2, x/2)."""
    if k <= 0:
        return float("nan")
    a, z = k / 2.0, x / 2.0
    if z < a + 1:   # series for P
        term = s = 1.0 / a
        for n in range(1, 500):
            term *= z / (a + n)
            s += term
        return 1.0 - s * math.exp(-z + a * math.log(z) - math.lgamma(a)) if z > 0 else 1.0
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)   # continued fraction for Q
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = 1.0 / (an * d + b)
        c = b + an / c
        h *= d * c
    return h * math.exp(-z + a * math.log(z) - math.lgamma(a))


def tlabel(t: float) -> str:
    """Temperature as written in the run names (1.0, 0.95, ...)."""
    return repr(float(t))


def sig(d: float, e: float) -> float:
    """Significance (difference)/(combined error)."""
    return d / e if e > 0 else float("nan")


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def load_family() -> dict:
    fam = json.load(open("data/family_geometry.json"))
    return {r["name"]: r for r in fam["rows"]} | {"_K_ref": fam["K_ref_T1"]}


def k_from_count(dimers: float, n: int, density: float) -> float:
    """K = N_D V / (N - 2 N_D)^2 (as hpc/make_campaign.py)."""
    return dimers * (n / density) / (n - 2 * dimers) ** 2


def finite_density_k(density: float = 0.02) -> dict:
    """Calibration K_eff of data/finite_density_K.json: the large-N entry
    (used for N = 1024) and the N = 256 MC entry (for the comparison band)."""
    t = json.load(open("data/finite_density_K.json"))["densities"][f"{density:g}"]
    out = {}
    for e in t:
        out["large_N" if e["N"] is None else f"N{e['N']}"] = k_from_count(e["dimers"], e["N_measured"], density)
    return out


def load_runs(group: str) -> list[dict]:
    """Per-run analyse results with the fields this section needs."""
    runs = []
    for f in sorted(glob.glob(f"{RES}/runs/{group}/*.json")):
        d = json.load(open(f))[0]
        name = os.path.basename(f)[:-5]
        m = re.match(r"(B[\d.]+?)(?:_Temperature([\d.]+))?_r(\d+)$", name)
        st, kin = d["statics"], d.get("kinetics", {})
        s_halves = list(d["structure"].values())[0]
        runs.append({
            "file": f, "name": name, "member": m[1], "T_nom": float(m[2]) if m[2] else 1.0,
            "N": d["N"], "V": d["V"], "time": d["time"], "ensemble": d["ensemble"],
            "T": st["T_meas"]["value"], "ND_bound": st["ND_bound"]["value"],
            "ND_geom": st["ND_geom"]["value"], "ND_se": st["ND_bound"]["se"],
            "tau_ND": st["ND_bound"]["tau"], "drift": st["ND_bound_drift"]["value"],
            "drift_se": st["ND_bound_drift"]["se"],
            "K_geom_run": st["K_geom"]["value"], "K_geom_run_se": st["K_geom"]["se"],
            "K_bound_run": st["K_bound"]["value"],
            "assoc": kin.get("associations", 0), "dissoc": kin.get("dissociations", 0),
            "duration": kin.get("duration", d["time"]),
            "K_kin_run": (kin.get("K_kinetic") or {}).get("value"),
            "S_kmin_max": max(s_halves[1], s_halves[2]),
            "S_halves": (s_halves[1], s_halves[2]),
            "U": st["U_per_N"]["value"],
            # within-run variance of N_D, recovered from SE = sqrt(2 tau var / T_run)
            "ND_var": (st["ND_bound"]["se"] ** 2 * d["time"] / (2 * st["ND_bound"]["tau"])
                       if st["ND_bound"]["src"] == "tau_int" else float("nan")),
        })
    return runs


def homogeneous(r: dict) -> bool:
    return r["S_kmin_max"] < S_MAX


# ----------------------------------------------------------------------
# Pooled estimators (tools/aggregate.py conventions)
# ----------------------------------------------------------------------

def nd_mean(runs, key="ND_bound") -> float:
    w = np.array([r["time"] for r in runs])
    return float(np.dot(w, [r[key] for r in runs]) / w.sum())


def k_eq(runs, key="ND_bound") -> float:
    nd, n, v = nd_mean(runs, key), runs[0]["N"], runs[0]["V"]
    return v * nd / (n - 2 * nd) ** 2


def x_d(runs) -> float:
    nd = nd_mean(runs)
    return nd / (runs[0]["N"] - nd)


def t_mean(runs) -> float:
    w = np.array([r["time"] for r in runs])
    return float(np.dot(w, [r["T"] for r in runs]) / w.sum())


def k_d(runs) -> float:
    return sum(r["dissoc"] for r in runs) / sum(r["duration"] * r["ND_bound"] for r in runs)


def k_a(runs) -> float:
    v, n = runs[0]["V"], runs[0]["N"]
    return sum(r["assoc"] for r in runs) * v / sum(r["duration"] * (n - 2 * r["ND_bound"]) ** 2 for r in runs)


def n_m(runs) -> float:
    return (runs[0]["N"] - 2 * nd_mean(runs)) / runs[0]["V"]


def tau_isothermal(runs) -> float:
    """Linearised relaxation of dn_D/dt = k_a n_M^2 - k_d n_D at fixed T and
    n = n_M + 2 n_D: 1/tau = k_d + 4 k_a n_M."""
    return 1.0 / (k_d(runs) + 4.0 * k_a(runs) * n_m(runs))


def tau_nve(runs, du: float) -> float:
    """The same at fixed energy: the heat -dU per association changes T by
    -dU dN_D / C_V and K by d ln K = dU dT / T^2, which adds
    k_d N_D dU^2 / (T^2 C_V) to the rate (C_V = 2.5 N, estimate)."""
    t, nd, n = t_mean(runs), nd_mean(runs), runs[0]["N"]
    extra = k_d(runs) * nd * du**2 / (t**2 * CV_PER_MOLECULE * n)
    return 1.0 / (1.0 / tau_isothermal(runs) + extra)


def est(fn, runs) -> tuple[float, float]:
    return jackknife(fn, runs)


def rate_est(fn, runs) -> tuple[float, float]:
    """Pooled rate constant with error max(jackknife over replicas, Poisson
    1/sqrt(events)): with 6-7 replicas the jackknife can fall below the
    counting error by chance (k_a of B6.5 in B_emd: 0.3 % against 0.75 %)."""
    v, jk = jackknife(fn, runs)
    cnt = sum(r["dissoc"] for r in runs) if fn is k_d else sum(r["assoc"] for r in runs)
    return v, max(jk, v / math.sqrt(cnt)) if math.isfinite(jk) else v / math.sqrt(cnt)


def src_runs(group: str, member: str, temp: float | None = None) -> str:
    grid = f"_Temperature{tlabel(temp)}" if temp is not None else ""
    return f"{RES}/runs/{group}/{member}{grid}_r*.json"


# ----------------------------------------------------------------------
# Cross-check of the pooling against tools/aggregate.py
# ----------------------------------------------------------------------

def check_pooling(b: dict, a: dict) -> dict:
    """Max relative difference between this script's pooled K_bound, k_d, T
    and the pooled/*.json of aggregate.py (same runs)."""
    worst = 0.0
    for m, runs in b.items():
        p = json.load(open(f"{RES}/pooled/B_emd/B_emd__{m}.json"))["quantities"]
        pairs = [(k_eq(runs), p["K_bound"]["value"]), (t_mean(runs), p["T"]["value"])]
        if "k_d" in p and runs[0]["dissoc"] > 0:
            pairs.append((k_d(runs), p["k_d"]["value"]))
        worst = max(worst, *[abs(x / y - 1) for x, y in pairs])
    for (m, t), runs in a.items():
        p = json.load(open(f"{RES}/pooled/A_thermo/A_thermo__{m}__Temperature{tlabel(t)}.json"))["quantities"]
        worst = max(worst, abs(k_eq(runs) / p["K_bound"]["value"] - 1), abs(k_d(runs) / p["k_d"]["value"] - 1))
    # the jackknife errors too, for one case
    se_mine = est(k_eq, b["B7"])[1]
    se_agg = json.load(open(f"{RES}/pooled/B_emd/B_emd__B7.json"))["quantities"]["K_bound"]["se"]
    record("pooling_check_max_rel_diff", worst, None, f"{RES}/pooled/B_emd/*.json, {RES}/pooled/A_thermo/*.json",
           "this script vs tools/aggregate.py, all runs of each group (no homogeneity cut)")
    record("pooling_check_jackknife_K_B7_rel_diff", se_mine / se_agg - 1, None, f"{RES}/pooled/B_emd/B_emd__B7.json")
    xd = json.load(open(f"{RES}/pooled/B_emd/B_emd__B7.json"))["quantities"]["x_D"]
    record("pooled_file_x_D_se_B7", xd["value"], xd["se"], f"{RES}/pooled/B_emd/B_emd__B7.json",
           "aggregate.py holds the composition fixed in every jackknife sample: its x_D error is ~0 by construction")
    return {"max_rel": worst, "se_rel": se_mine / se_agg - 1, "xD_se_pooled": xd["se"]}


# ----------------------------------------------------------------------
# (a) Equilibrium constant against barrier
# ----------------------------------------------------------------------

def total_energy(r: dict) -> float:
    """Conserved energy per molecule of an NVE replica: U/N + kinetic energy,
    (5 (N - N_D) - 3) T / (2 N) (rigid linear molecules, 5 quadratic degrees of
    freedom each, 3 removed by momentum conservation; a dimer is one rigid body
    here as in T_meas)."""
    n = r["N"]
    return r["U"] + (5 * (n - r["ND_geom"]) - 3) * r["T"] / (2 * n)


def nve_replica_diagnostics(b: dict, fam: dict, reactive: list) -> dict:
    """Why the K of NVE replicas scatter. For each member: corr(N_D_r, T_r),
    replica SD of K raw and after the (rejected) correction K_r exp(dU (1/T_r - 1)),
    corr(E_r, ln K_r), and the SD after removing a common linear dependence of
    ln K on E (slope fitted over all reactive replicas, member means removed)."""
    out = {"members": {}}
    dev_e, dev_k = [], []
    for m in reactive:
        runs = b[m]
        k = np.array([k_eq([r], "ND_geom") for r in runs])
        t = np.array([r["T"] for r in runs])
        nd = np.array([r["ND_geom"] for r in runs])
        e = np.array([total_energy(r) for r in runs])
        kt = k * np.exp(fam[m]["dU_vH_T1"] * (1 / t - 1))
        out["members"][m] = {"k": k, "e": e, "corr_nd_t": np.corrcoef(nd, t)[0, 1],
                             "slope_t_nd": np.polyfit(nd, t, 1)[0], "sd_raw": k.std(ddof=1),
                             "sd_tcorr": kt.std(ddof=1), "corr_e_lnk": np.corrcoef(e, np.log(k))[0, 1]}
        dev_e.append(e - e.mean())
        dev_k.append(np.log(k) - np.log(k).mean())
    de, dk = np.concatenate(dev_e), np.concatenate(dev_k)
    slope = float(np.sum(de * dk) / np.sum(de * de))
    out["slope"] = slope
    e_grand = float(np.mean(np.concatenate([out["members"][m]["e"] for m in reactive])))
    vals, errs = [], []
    for m in reactive:
        d = out["members"][m]
        kg = d["k"] * np.exp(-slope * (d["e"] - e_grand))
        d["sd_ecorr"] = kg.std(ddof=1)
        vals.append(kg.mean())
        errs.append(kg.std(ddof=1) / math.sqrt(len(kg)))
        src = src_runs("B_emd", m)
        record(f"corr_ND_T_replicas_B_emd_{m}", d["corr_nd_t"], None, src,
               f"slope dT/dN_D {d['slope_t_nd']:.4f}; -dU/C_V = {-fam[m]['dU_vH_T1'] / (CV_PER_MOLECULE * 1024):.4f}")
        record(f"replica_SD_K_raw_B_emd_{m}", d["sd_raw"], None, src)
        record(f"replica_SD_K_Tcorrected_B_emd_{m}", d["sd_tcorr"], None, src,
               "K_r exp(dU (1/T_r - 1)); rejected: T_r partly follows the replica's own N_D fluctuation")
        record(f"corr_E_lnK_replicas_B_emd_{m}", d["corr_e_lnk"], None, src, "E_r = U/N + (5(N-N_D)-3)T/(2N)")
        record(f"replica_SD_K_Ecorrected_B_emd_{m}", d["sd_ecorr"], None, src, "common slope d ln K / dE removed")
    v, e = np.array(vals), np.array(errs)
    w = 1 / e**2
    mean, se = float(np.sum(w * v) / w.sum()), float(1 / math.sqrt(w.sum()))
    chi2 = float(np.sum(w * (v - mean) ** 2))
    out["Ecorr"] = {"mean": mean, "se": se, "chi2": chi2}
    src = f"{RES}/runs/B_emd/B{{6.5,7,8,9,10}}_r*.json"
    record("dlnK_dE_common_slope_B_emd", slope, None, src, "per molecule energy; member means removed")
    record("K_geom_Ecorrected_weighted_mean_reactive", mean, se, src,
           f"INDICATIVE: each replica moved to the grand-mean E {e_grand:.4f} with the common slope; U/N differs "
           f"between members, slope uncertainty ignored; chi2 {chi2:.2f}/{len(v) - 1}")
    return out


def part_a(b: dict, a: dict, fam: dict, kcal: dict) -> dict:
    rows = {}
    for m in MEMBERS_B:
        runs = b[m]
        src = src_runs("B_emd", m)
        r = {"Kg": est(lambda x: k_eq(x, "ND_geom"), runs), "Kb": est(k_eq, runs),
             "xD": est(x_d, runs), "T": est(t_mean, runs), "ND": est(nd_mean, runs),
             "frozen": all(x["assoc"] == 0 and x["dissoc"] == 0 for x in runs)}
        if (m, 1.0) in a:
            r["K_A"] = est(lambda x: k_eq(x, "ND_geom"), a[(m, 1.0)])
            record(f"K_geom_A_thermo_T1_{m}", *r["K_A"], src_runs("A_thermo", m, 1.0), "CSVR, 6 replicas")
        for key, lab in (("Kg", "K_geom"), ("Kb", "K_bound"), ("xD", "x_D_bound"), ("T", "T_meas"),
                         ("ND", "N_D_bound")):
            note = "B20: initial composition, no reaction events (not a measurement)" if r["frozen"] else ""
            record(f"{lab}_B_emd_{m}", *r[key], src, note)
        rows[m] = r
    reactive = [m for m in MEMBERS_B if not rows[m]["frozen"]]
    out = {"rows": rows, "reactive": reactive, "kcal": kcal}
    for key in ("Kg",):
        v = np.array([rows[m][key][0] for m in reactive])
        e = np.array([rows[m][key][1] for m in reactive])
        w = 1 / e**2
        mean, se = float(np.sum(w * v) / w.sum()), float(1 / math.sqrt(w.sum()))
        chi2 = float(np.sum(w * (v - mean) ** 2))
        dof = len(v) - 1
        out[key] = {"mean": mean, "se": se, "chi2": chi2, "dof": dof, "p": chi2_sf(chi2, dof)}
        lab = "K_geom"
        src = f"{RES}/runs/B_emd/B{{6.5,7,8,9,10}}_r*.json"
        record(f"{lab}_weighted_mean_reactive", mean, se, src)
        record(f"{lab}_chi2_constant", chi2, None, src, f"dof {dof}, p = {out[key]['p']:.3g}")
        record(f"{lab}_mean_minus_Keff_sigma", sig(mean - kcal["large_N"], se), None, src,
               f"K_eff = {kcal['large_N']:.4f} (data/finite_density_K.json, no error recorded)")
        record(f"{lab}_mean_minus_Kdilute_sigma", sig(mean - fam["_K_ref"], se), None, src,
               f"K_T1 = {fam['_K_ref']:.4f} (data/family_geometry.json)")
    record("K_eff_finite_density_largeN", kcal["large_N"], None, "data/finite_density_K.json",
           "MD RATTLE N = 2048, 97.3 dimers")
    record("K_eff_finite_density_N256_MC", kcal["N256"], None, "data/finite_density_K.json", "MC N = 256")
    record("K_T1_dilute", fam["_K_ref"], None, "data/family_geometry.json")
    out["nve"] = nve_replica_diagnostics(b, fam, reactive)
    # B_emd (NVE, as measured) against A_thermo T = 1 (CSVR) for the same member
    for m in MEMBERS_A:
        d = rows[m]["Kg"][0] - rows[m]["K_A"][0]
        e = math.hypot(rows[m]["Kg"][1], rows[m]["K_A"][1])
        rows[m]["NVE_vs_CSVR"] = (d, e)
        record(f"K_NVE_minus_CSVR_{m}", d, e, f"{src_runs('B_emd', m)}, {src_runs('A_thermo', m, 1.0)}",
               f"{sig(d, e):.2f} sigma")
    # drifts flagged by analyse.py (> 3 SE)
    drift = [r["name"] for m in reactive for r in b[m] if abs(r["drift"]) > 3 * r["drift_se"]]
    out["drift_runs"] = drift
    record("B_emd_runs_with_ND_drift_gt_3SE", len(drift), None, f"{RES}/runs/B_emd/*.json", ", ".join(drift))
    return out


# ----------------------------------------------------------------------
# (b) van 't Hoff
# ----------------------------------------------------------------------

def a_point(a_all: dict, m: str, t: float, fn, ndkey=None):
    """Pooled value and error at one (member, T) from the homogeneous runs;
    a single remaining run gets its own (tau_int / Poisson) error."""
    runs = [r for r in a_all[(m, t)] if homogeneous(r)]
    if not runs:
        return None
    if len(runs) == 1:
        r = runs[0]
        if fn == "K":
            return k_eq(runs, "ND_geom"), r["K_geom_run_se"], 1, t_mean(runs)
        val = fn(runs)
        cnt = r["dissoc"] if fn is k_d else r["assoc"]
        return val, val / math.sqrt(cnt), 1, t_mean(runs)
    if fn == "K":
        v, e = est(lambda x: k_eq(x, "ND_geom"), runs)
    elif fn in (k_d, k_a):
        v, e = rate_est(fn, runs)
    else:
        v, e = est(fn, runs)
    return v, e, len(runs), t_mean(runs)


def part_b(a_all: dict, fam: dict) -> dict:
    out = {"excluded": [r["name"] for runs in a_all.values() for r in runs if not homogeneous(r)]}
    record("A_thermo_runs_excluded_inhomogeneous", len(out["excluded"]), None, f"{RES}/runs/A_thermo/*.json",
           f"S(k_min) > {S_MAX} in a half: " + ", ".join(out["excluded"]))
    for m in MEMBERS_A:
        pts = {t: a_point(a_all, m, t, "K") for t in TEMPS}
        for t, p in pts.items():
            record(f"K_geom_A_thermo_{m}_T{t:g}", p[0], p[1], src_runs("A_thermo", m, t),
                   f"{p[2]} homogeneous replicas, T_meas {p[3]:.4f}")
        out[m] = {"pts": pts}
        for tag, temps in (("4T", TEMPS[1:]), ("5T", TEMPS)):
            x = [1 / pts[t][3] for t in temps]
            y = [math.log(pts[t][0]) for t in temps]
            sy = [pts[t][1] / pts[t][0] for t in temps]
            fit = wls(x, y, sy)
            du, sdu = -fit["b"], fit["sb"]
            # dH at T = 1 (kT = 1): dH = dU - kT
            dh = du - 1.0
            out[m][tag] = {"fit": fit, "dU": (du, sdu), "dH": (dh, sdu)}
            src = src_runs("A_thermo", m)
            note = (f"weighted LSQ of ln K_geom on 1/T over T = {', '.join(f'{t:g}' for t in temps)}; "
                    f"chi2 {fit['chi2']:.2f}/{fit['dof']}, p {fit['p']:.3g}")
            record(f"dU_vH_{tag}_{m}", du, sdu, src, note)
            record(f"dH_vH_{tag}_{m}", dh, sdu, src, "dH = dU - kT at T = 1")
            dd = du - fam[m]["dU_vH_T1"]
            record(f"dU_vH_{tag}_minus_family_{m}", dd, sdu, f"{src}, data/family_geometry.json",
                   f"family dU_vH_T1 = {fam[m]['dU_vH_T1']:.4f}; {sig(dd, sdu):.2f} sigma")
            scale = math.sqrt(max(fit["chi2"] / fit["dof"], 1.0))
            record(f"dU_vH_{tag}_{m}_scaled_error", du, sdu * scale, src, "error x sqrt(chi2/dof) if > 1")
        # finite-density factor c(T) = K / K_dilute(T), K_dilute = K_T1 exp(-dU (1/T - 1))
        cs = {}
        for t in TEMPS:
            kd = fam[m]["K_T1"] * math.exp(-fam[m]["dU_vH_T1"] * (1 / pts[t][3] - 1))
            cs[t] = (pts[t][0] / kd, pts[t][1] / kd)
            record(f"c_finite_density_{m}_T{t:g}", *cs[t], f"{src_runs('A_thermo', m, t)}, data/family_geometry.json",
                   "K_geom / dilute van 't Hoff K(T)")
        out[m]["c"] = cs
    # dU averaged over the three members (they share dU within 0.04 by construction)
    for tag in ("4T", "5T"):
        v = np.array([out[m][tag]["dU"][0] for m in MEMBERS_A])
        e = np.array([out[m][tag]["dU"][1] for m in MEMBERS_A])
        w = 1 / e**2
        mean, se = float(np.sum(w * v) / w.sum()), float(1 / math.sqrt(w.sum()))
        fam_mean = float(np.mean([fam[m]["dU_vH_T1"] for m in MEMBERS_A]))
        out[f"dU_mean_{tag}"] = (mean, se)
        record(f"dU_vH_{tag}_weighted_mean_B6.5_B7_B8", mean, se, f"{RES}/runs/A_thermo/*.json",
               f"family mean {fam_mean:.4f}; difference {sig(mean - fam_mean, se):.2f} sigma")
        record(f"dH_vH_{tag}_weighted_mean_B6.5_B7_B8", mean - 1, se, f"{RES}/runs/A_thermo/*.json")
    # fixed K across members at each T (CSVR)
    for t in TEMPS:
        v = np.array([out[m]["pts"][t][0] for m in MEMBERS_A])
        e = np.array([out[m]["pts"][t][1] for m in MEMBERS_A])
        w = 1 / e**2
        mean = np.sum(w * v) / w.sum()
        chi2 = float(np.sum(w * (v - mean) ** 2))
        out.setdefault("chi2_T", {})[t] = (chi2, chi2_sf(chi2, 2))
        out.setdefault("mean_T", {})[t] = (float(mean), float(1 / math.sqrt(w.sum())))
        record(f"K_A_thermo_weighted_mean_T{tlabel(t)}", *out["mean_T"][t],
               f"{RES}/runs/A_thermo/*_Temperature{tlabel(t)}_r*.json", "B6.5, B7, B8, homogeneous runs")
        record(f"K_A_thermo_chi2_constant_T{t:g}", chi2, None, f"{RES}/runs/A_thermo/*_Temperature{tlabel(t)}_r*.json",
               f"dof 2, p {chi2_sf(chi2, 2):.3g}")
    return out


# ----------------------------------------------------------------------
# (c) Kinetics
# ----------------------------------------------------------------------

def part_c(b: dict, a_all: dict, fam: dict, eq: dict, vh: dict) -> dict:
    out = {"rows": {}}
    reactive = eq["reactive"]
    for m in MEMBERS_B:
        runs = b[m]
        src = src_runs("B_emd", m)
        if m in reactive:
            r = {"kd": rate_est(k_d, runs), "ka": rate_est(k_a, runs),
                 "kd_jk": est(k_d, runs)[1], "ka_jk": est(k_a, runs)[1],
                 "Kkin": est(lambda x: k_a(x) / k_d(x), runs),
                 "ratio": sum(x["assoc"] for x in runs) / sum(x["dissoc"] for x in runs),
                 "n_diss": sum(x["dissoc"] for x in runs), "n_ass": sum(x["assoc"] for x in runs),
                 "tauT": est(tau_isothermal, runs),
                 "tauE": est(lambda x: tau_nve(x, fam[m]["dU_vH_T1"]), runs),
                 "tau_int": (float(np.mean([x["tau_ND"] for x in runs])),
                             float(np.std([x["tau_ND"] for x in runs], ddof=1) / math.sqrt(len(runs))))}
            for key, lab in (("kd", "k_d"), ("ka", "k_a"), ("Kkin", "K_kinetic"),
                             ("tauT", "tau_chem_isothermal"), ("tauE", "tau_chem_NVE"),
                             ("tau_int", "tau_int_ND_bound_mean")):
                record(f"{lab}_B_emd_{m}", *r[key], src)
            record(f"k_d_jackknife_only_se_B_emd_{m}", r["kd"][0], r["kd_jk"], src, "error used: max(jackknife, Poisson)")
            record(f"k_a_jackknife_only_se_B_emd_{m}", r["ka"][0], r["ka_jk"], src, "error used: max(jackknife, Poisson)")
            record(f"N_assoc_over_N_diss_B_emd_{m}", r["ratio"], None, src,
                   f"{r['n_ass']} associations, {r['n_diss']} dissociations")
        else:
            # zero events: one-sided 95 % Poisson upper limit, 3.0 events / exposure
            exp_d = sum(x["duration"] * x["ND_bound"] for x in runs)
            v, n = runs[0]["V"], runs[0]["N"]
            exp_a = sum(x["duration"] * (n - 2 * x["ND_bound"]) ** 2 for x in runs) / v
            ul = -math.log(0.05)
            r = {"kd_ul": ul / exp_d, "ka_ul": ul / exp_a, "exposure_d": exp_d,
                 "time": sum(x["duration"] for x in runs),
                 "tau_ll": 1.0 / (ul / exp_d + 4 * ul / exp_a * n_m(runs))}
            record(f"k_d_upper95_B_emd_{m}", r["kd_ul"], None, src,
                   f"0 dissociations in {exp_d:.4g} dimer-tau ({r['time']:.0f} tau total); 95% UL = 3.00 / exposure")
            record(f"k_a_upper95_B_emd_{m}", r["ka_ul"], None, src, "0 associations; 95% UL")
            record(f"tau_chem_lower95_B_emd_{m}", r["tau_ll"], None, src, "isothermal formula with the upper limits")
        out["rows"][m] = r
    # identity check K_kinetic / K_bound = N_assoc / N_diss, per run
    worst = 0.0
    for m in reactive:
        for x in b[m] + [y for t in TEMPS for y in a_all.get((m, t), [])]:
            worst = max(worst, abs(x["K_kin_run"] / x["K_bound_run"] / (x["assoc"] / x["dissoc"]) - 1))
    out["identity"] = worst
    record("identity_Kkin_over_Kbound_equals_Nassoc_over_Ndiss_max_rel_dev", worst, None,
           f"{RES}/runs/{{B_emd,A_thermo}}/*.json", "per run, full-precision JSON values")
    # ln k vs barrier
    dw = np.array([fam[m]["dW"] for m in reactive])
    for key, lab in (("kd", "k_d"), ("ka", "k_a")):
        y = np.log([out["rows"][m][key][0] for m in reactive])
        sy = np.array([out["rows"][m][key][1] / out["rows"][m][key][0] for m in reactive])
        fit = wls(dw, y, sy)
        out[f"fit_{key}"] = fit
        src = f"{RES}/runs/B_emd/B{{6.5,7,8,9,10}}_r*.json, data/family_geometry.json"
        record(f"slope_ln_{lab}_vs_dW", fit["b"], fit["sb"], src,
               f"weighted LSQ, chi2 {fit['chi2']:.2f}/{fit['dof']}, p {fit['p']:.3g}")
        record(f"slope_ln_{lab}_vs_dW_minus_minus1_sigma", sig(fit["b"] + 1, fit["sb"]), None, src,
               "(slope - (-1)) / error")
        scale = math.sqrt(max(fit["chi2"] / fit["dof"], 1.0))
        record(f"slope_ln_{lab}_vs_dW_scaled_error", fit["b"], fit["sb"] * scale, src, "x sqrt(chi2/dof)")
        if key == "kd":
            d = fit["b"] - (-0.98)
            record("slope_ln_k_d_minus_pilot", d, math.hypot(fit["sb"], 0.03), src,
                   f"pilot -0.98 +- 0.03 (rho = 0.03, docs/PILOT_RESULTS.md 5); {sig(d, math.hypot(fit['sb'], 0.03)):.2f} sigma")
        # extrapolation to B20
        x20 = fam["B20"]["dW"]
        lnk = fit["a"] + fit["b"] * x20
        slnk = math.sqrt(fit["cov"][0, 0] + 2 * x20 * fit["cov"][0, 1] + x20**2 * fit["cov"][1, 1])
        out[f"extrap_{key}"] = (math.exp(lnk), slnk)
        record(f"{lab}_B20_extrapolated", math.exp(lnk), slnk, src, "error is on ln k")
    # fixed K: ln K_kinetic = ln k_a - ln k_d against dW (jackknife keeps the correlation)
    y = np.log([out["rows"][m]["Kkin"][0] for m in reactive])
    sy = np.array([out["rows"][m]["Kkin"][1] / out["rows"][m]["Kkin"][0] for m in reactive])
    fit = wls(dw, y, sy)
    out["fit_Kkin"] = fit
    record("slope_ln_K_kinetic_vs_dW", fit["b"], fit["sb"], f"{RES}/runs/B_emd/B{{6.5,7,8,9,10}}_r*.json",
           f"fixed K requires 0: {sig(fit['b'], fit['sb']):.2f} sigma; chi2 {fit['chi2']:.2f}/{fit['dof']}")
    # Arrhenius from A_thermo
    out["arr"] = {}
    for m in MEMBERS_A:
        res = {}
        for key, fn in (("kd", k_d), ("ka", k_a), ("Kkin", lambda x: k_a(x) / k_d(x))):
            pts = {t: a_point(a_all, m, t, fn) for t in TEMPS}
            res[key] = {"pts": pts}
            for tag, temps in (("4T", TEMPS[1:]), ("5T", TEMPS)):
                fit = wls([1 / pts[t][3] for t in temps], [math.log(pts[t][0]) for t in temps],
                          [pts[t][1] / pts[t][0] for t in temps])
                res[key][tag] = fit
                lab = {"kd": "Ea_d", "ka": "Ea_a", "Kkin": "Ea_a_minus_Ea_d"}[key]
                record(f"{lab}_{tag}_{m}", -fit["b"], fit["sb"], src_runs("A_thermo", m),
                       f"-d ln k / d(1/T); chi2 {fit['chi2']:.2f}/{fit['dof']}, p {fit['p']:.3g}")
            if key != "Kkin":
                for t in TEMPS:
                    record(f"{'k_d' if key == 'kd' else 'k_a'}_A_thermo_{m}_T{t:g}", pts[t][0], pts[t][1],
                           src_runs("A_thermo", m, t), f"{pts[t][2]} homogeneous replicas")
        diff = -res["Kkin"]["4T"]["b"]
        sdiff = res["Kkin"]["4T"]["sb"]
        du = vh[m]["4T"]["dU"]
        record(f"Ea_diff_4T_minus_dU_vH_family_{m}", diff - fam[m]["dU_vH_T1"], sdiff,
               f"{src_runs('A_thermo', m)}, data/family_geometry.json",
               f"{sig(diff - fam[m]['dU_vH_T1'], sdiff):.2f} sigma; measured vH dU {du[0]:.3f} +- {du[1]:.3f}")
        out["arr"][m] = res
    # NVE (B_emd) against CSVR (A_thermo T = 1) rates
    for m in MEMBERS_A:
        for key in ("kd", "ka"):
            p = out["arr"][m][key]["pts"][1.0]
            d = out["rows"][m][key][0] - p[0]
            e = math.hypot(out["rows"][m][key][1], p[1])
            record(f"{'k_d' if key == 'kd' else 'k_a'}_NVE_minus_CSVR_T1_{m}", d, e,
                   f"{src_runs('B_emd', m)}, {src_runs('A_thermo', m, 1.0)}", f"{sig(d, e):.2f} sigma")
        # tau_int(N_D) of the CSVR runs at T = 1
        runs = a_all[(m, 1.0)]
        ti = (float(np.mean([x["tau_ND"] for x in runs])),
              float(np.std([x["tau_ND"] for x in runs], ddof=1) / math.sqrt(len(runs))))
        out["rows"][m]["tau_int_A"] = ti
        out["rows"][m]["tauT_A"] = est(tau_isothermal, runs)
        record(f"tau_int_ND_bound_mean_A_thermo_T1_{m}", *ti, src_runs("A_thermo", m, 1.0), "CSVR")
        record(f"tau_chem_isothermal_A_thermo_T1_{m}", *out["rows"][m]["tauT_A"], src_runs("A_thermo", m, 1.0))
    return out


# ----------------------------------------------------------------------
# Numbers quoted in the text that combine the parts above
# ----------------------------------------------------------------------

def extras(b: dict, a_all: dict, fam: dict, eq: dict, vh: dict, kin: dict) -> None:
    src_b = f"{RES}/runs/B_emd/*.json"
    reactive = eq["reactive"]
    allr = [r for m in reactive for r in b[m]]
    ts = [r["T"] for m in MEMBERS_B for r in b[m]]
    record("B_emd_T_meas_min", min(ts), None, src_b, "per replica")
    record("B_emd_T_meas_max", max(ts), None, src_b, "per replica")
    record("K_bound_vs_K_geom_max_rel_diff",
           max(abs(eq["rows"][m]["Kb"][0] / eq["rows"][m]["Kg"][0] - 1) for m in reactive), None, src_b)
    hom = [r["S_kmin_max"] for runs in a_all.values() for r in runs if homogeneous(r)] + \
          [r["S_kmin_max"] for m in MEMBERS_B for r in b[m]]
    record("S_kmin_max_of_kept_runs", max(hom), None, f"{RES}/runs/{{A_thermo,B_emd}}/*.json", "max over both halves")
    # composition of the frozen control against the reactive members
    nd, snd = est(nd_mean, allr)
    rel = 49.0 / nd - 1
    record("N_D_mean_reactive_B6.5_B10", nd, snd, src_b, "jackknife over all 35 reactive replicas")
    record("B20_N_D_relative_excess", rel, 49.0 * snd / nd**2, src_b, "49 / <N_D>(reactive) - 1")
    # finite-density factor implied by the NVE mean, against the calibration c
    c_cal = eq["kcal"]["large_N"] / fam["_K_ref"]
    c, sc = eq["Kg"]["mean"] / fam["_K_ref"], eq["Kg"]["se"] / fam["_K_ref"]
    record("c_from_B_emd_mean_raw", c, sc, src_b, "weighted mean K of B6.5-B10 / K_T1")
    record("c_calibration_Keff_over_KT1", c_cal, None, "data/finite_density_K.json, data/family_geometry.json",
           "no error recorded")
    record("c_from_B_emd_minus_calibration_sigma", sig(c - c_cal, sc), None, src_b, "calibration c treated as exact")
    km, ks = vh["mean_T"][1.0]
    record("K_A_thermo_T1_mean_minus_Keff_sigma", sig(km - eq["kcal"]["large_N"], ks), None,
           src_runs("A_thermo", "B{6.5,7,8}", 1.0), "K_eff treated as exact")
    net_change_check(b, reactive)
    variance_check(b, a_all, fam, reactive)
    campaign_tau_check(kin, reactive)
    s_growth_t09(a_all)
    # expected B20 events from the extrapolated k_d
    exp_d = kin["rows"]["B20"]["exposure_d"]
    record("B20_expected_dissociations_extrapolated", exp_d * kin["extrap_kd"][0], None, src_b,
           "exposure x extrapolated k_d")
    # NVE coupling term against the isothermal factor for B7
    runs = b["B7"]
    term = nd_mean(runs) * fam["B7"]["dU_vH_T1"] ** 2 / (t_mean(runs) ** 2 * CV_PER_MOLECULE * runs[0]["N"])
    record("NVE_term_B7", term, None, src_runs("B_emd", "B7"), "N_D dU^2 / (T^2 C_V), C_V = 2.5 N (estimate)")
    record("isothermal_factor_1_plus_4KnM_B7", 1 + 4 * k_a(runs) / k_d(runs) * n_m(runs), None, src_runs("B_emd", "B7"))
    # growth of E_a(k_d) from B6.5 to B8, against the growth of dW
    f1, f2 = kin["arr"]["B6.5"]["kd"]["4T"], kin["arr"]["B8"]["kd"]["4T"]
    g, sg = -f2["b"] + f1["b"], math.hypot(f1["sb"], f2["sb"])
    ddw = fam["B8"]["dW"] - fam["B6.5"]["dW"]
    record("Ea_d_B8_minus_B6.5_4T", g, sg, f"{RES}/runs/A_thermo/*.json")
    record("Ea_d_growth_minus_dW_growth_sigma", sig(g - ddw, sg), None, f"{RES}/runs/A_thermo/*.json",
           f"dW(B8) - dW(B6.5) = {ddw:g}")
    # tau_int over predicted tau_chem
    for m in ("B6.5", "B7", "B8"):
        r = kin["rows"][m]
        record(f"tau_int_over_tau_iso_B_emd_{m}", r["tau_int"][0] / r["tauT"][0], r["tau_int"][1] / r["tauT"][0],
               src_runs("B_emd", m))
        record(f"tau_int_over_tau_NVE_B_emd_{m}", r["tau_int"][0] / r["tauE"][0], r["tau_int"][1] / r["tauE"][0],
               src_runs("B_emd", m))
        record(f"tau_int_over_tau_iso_A_thermo_T1_{m}", r["tau_int_A"][0] / r["tauT_A"][0],
               r["tau_int_A"][1] / r["tauT_A"][0], src_runs("A_thermo", m, 1.0))


def net_change_check(b: dict, reactive: list) -> None:
    """Sum over replicas of N_assoc - N_diss (= N_D(end) - N_D(start of sampling))
    against stationary fluctuations: SD = sqrt(2 sum var_r) with the within-run
    variance var_r of N_D (end and start are many tau_int apart)."""
    var_ref = float(np.nanmean([r["ND_var"] for m in ("B6.5", "B7", "B8") for r in b[m]]))
    for m in reactive:
        net = sum(r["assoc"] - r["dissoc"] for r in b[m])
        sd = math.sqrt(2 * np.nansum([r["ND_var"] for r in b[m]]))
        sd_ref = math.sqrt(2 * len(b[m]) * var_ref)
        record(f"net_change_N_D_B_emd_{m}", net, sd, src_runs("B_emd", m),
               f"sum over replicas of N_assoc - N_diss; error sqrt(2 sum var_r) (within-run var): "
               f"{sig(net, sd):.2f} sigma; with the B6.5-B8 mean variance {var_ref:.1f}: {sig(net, sd_ref):.2f} sigma")


def variance_check(b: dict, a_all: dict, fam: dict, reactive: list) -> None:
    """Within-run variance of N_D against the ideal-mixture prediction
    var = N_D / (1 + 4 K n_M) (isothermal) or N_D / (1 + 4 K n_M + N_D dU^2/(T^2 C_V))
    (NVE: the heat of reaction suppresses composition fluctuations). A static test
    of the NVE heat-coupling term; it says nothing about the kinetics. Biased low
    when T_run is not >> tau_chem."""
    for group, sets in (("B_emd", {m: b[m] for m in reactive}),
                        ("A_thermo_T1", {m: a_all[(m, 1.0)] for m in MEMBERS_A})):
        for m, runs in sets.items():
            var = float(np.nanmean([r["ND_var"] for r in runs]))
            svar = float(np.nanstd([r["ND_var"] for r in runs], ddof=1) / math.sqrt(len(runs)))
            nd = nd_mean(runs)
            iso = 1 + 4 * k_a(runs) / k_d(runs) * n_m(runs)
            extra = nd * fam[m]["dU_vH_T1"] ** 2 / (t_mean(runs) ** 2 * CV_PER_MOLECULE * runs[0]["N"])
            pred = nd / (iso + (extra if group == "B_emd" else 0.0))
            src = src_runs("B_emd", m) if group == "B_emd" else src_runs("A_thermo", m, 1.0)
            record(f"var_ND_within_run_{group}_{m}", var, svar, src, "mean +- SE over replicas, from SE, tau_int, T_run")
            record(f"var_ND_predicted_{group}_{m}", pred, None, src,
                   "NVE: N_D/(1+4Kn_M+N_D dU^2/(T^2 C_V)), C_V = 2.5 N" if group == "B_emd"
                   else "isothermal: N_D/(1+4Kn_M)")


CAMPAIGN_TAU_ESTIMATE = {"B6.5": 350, "B7": 570, "B8": 1.6e3, "B9": 4.2e3, "B10": 1.2e4}  # docs/CAMPAIGN.md


def campaign_tau_check(kin: dict, reactive: list) -> None:
    """Measured isothermal tau_chem against the pre-campaign estimates in docs/CAMPAIGN.md."""
    for m in reactive:
        t = kin["rows"][m]["tauT"]
        record(f"tau_chem_isothermal_over_CAMPAIGN_estimate_{m}", t[0] / CAMPAIGN_TAU_ESTIMATE[m],
               t[1] / CAMPAIGN_TAU_ESTIMATE[m], f"{src_runs('B_emd', m)}, docs/CAMPAIGN.md",
               f"estimate {CAMPAIGN_TAU_ESTIMATE[m]:g} tau")


def s_growth_t09(a_all: dict) -> None:
    """Kept (homogeneous) T = 0.9 runs whose S(k_min) grows by more than 0.2 from the
    first to the second half (possible early clustering)."""
    grow = [f"{r['name']} ({r['S_halves'][0]:.2f} -> {r['S_halves'][1]:.2f}, drift "
            f"{r['drift'] / r['drift_se']:+.1f} SE)"
            for m in MEMBERS_A for r in a_all[(m, 0.9)] if homogeneous(r) and r["S_halves"][1] - r["S_halves"][0] > 0.2]
    record("A_thermo_T0.9_kept_runs_with_S_growth", len(grow), None, f"{RES}/runs/A_thermo/*_Temperature0.9_r*.json",
           "; ".join(grow))


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)


def fig_k_vs_barrier(eq: dict, fam: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xs = np.arange(len(MEMBERS_B))
    kc = eq["kcal"]
    ax.axhline(kc["large_N"], color="tab:green", lw=1.5,
               label=f"calibration K_eff = {kc['large_N']:.3f} (MD N = 2048; no error recorded)")
    ax.axhline(fam["_K_ref"], color="k", ls="--", lw=1, label=f"dilute K_T1 = {fam['_K_ref']:.3f}")
    m, s = eq["Kg"]["mean"], eq["Kg"]["se"]
    ax.axhspan(m - s, m + s, xmin=0.0, xmax=0.8, color="tab:blue", alpha=0.15,
               label=f"weighted mean B6.5-B10: {m:.3f} +- {s:.3f}")
    for i, mem in enumerate(MEMBERS_B):
        r = eq["rows"][mem]
        if r["frozen"]:
            ax.plot(i, r["Kg"][0], "s", mfc="white", mec="gray", ms=8, label="B20: initial value (frozen, no events)")
            continue
        ax.errorbar(i - 0.08, r["Kg"][0], r["Kg"][1], fmt="o", color="tab:blue", capsize=3,
                    label="B_emd (NVE), as measured" if i == 0 else None)
        if "K_A" in r:
            ax.errorbar(i + 0.08, r["K_A"][0], r["K_A"][1], fmt="^", color="tab:red", capsize=3,
                        label="A_thermo T = 1 (CSVR)" if i == 0 else None)
    ax.set_xticks(xs, [f"{mm}\n(dW {fam[mm]['dW']:g})" for mm in MEMBERS_B])
    style(ax, "member (barrier height dW, reduced units)", "K = n_D / n_M^2 (reduced units, sigma^3)",
          "Equilibrium constant at T = 1, rho = 0.02, N = 1024 (geometric dimers r < 0.8)")
    ax.set_ylim(2.55, 3.15)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/eqkin_K_vs_barrier.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_van_t_hoff(vh: dict, a_all: dict, fam: dict, kcal: dict) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    off = {"B6.5": -0.003, "B7": 0.0, "B8": 0.003}
    for m in MEMBERS_A:
        pts = vh[m]["pts"]
        x = np.array([1 / pts[t][3] for t in TEMPS])
        y = np.array([math.log(pts[t][0]) for t in TEMPS])
        sy = np.array([pts[t][1] / pts[t][0] for t in TEMPS])
        ax.errorbar(x + off[m], y, sy, fmt="o", color=COLORS[m], capsize=3, label=f"{m} (homogeneous runs)")
        fit = vh[m]["4T"]["fit"]
        xx = np.linspace(0.88, 1.12, 10)
        ax.plot(xx, fit["a"] + fit["b"] * xx, color=COLORS[m], lw=1,
                label=f"{m} fit T>=0.95: dU = {vh[m]['4T']['dU'][0]:.2f} +- {vh[m]['4T']['dU'][1]:.2f}")
        bad = [r for r in a_all[(m, 0.9)] if not homogeneous(r)]
        ax.plot([1 / r["T"] + off[m] for r in bad], [math.log(r["K_geom_run"]) for r in bad], "x",
                color=COLORS[m], ms=7, label=f"{m} T=0.9 nucleating runs (excluded)" if bad else None)
        c = vh[m]["c"]
        tm = np.array([pts[t][3] for t in TEMPS])
        ax2.errorbar(tm + off[m], [c[t][0] for t in TEMPS], [c[t][1] for t in TEMPS], fmt="o-",
                     color=COLORS[m], capsize=3, label=m)
    xx = np.linspace(0.88, 1.12, 10)
    ax.plot(xx, math.log(fam["_K_ref"]) - fam["B7"]["dU_vH_T1"] * (xx - 1), "k--", lw=1,
            label="dilute van 't Hoff (B7 family)")
    style(ax, "1/T (reduced units)", "ln K (K in reduced units)", "van 't Hoff, A_thermo (CSVR), rho = 0.02")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_ylim(0, 3.7)
    ax2.axhline(kcal["large_N"] / fam["_K_ref"], color="tab:green", lw=1,
                label="calibration c (T = 1, used at all T)")
    ax2.axhline(1.0, color="k", ls="--", lw=1, label="dilute limit")
    style(ax2, "temperature T (reduced units)", "c = K / K_dilute(T) (dimensionless)", "Finite-density factor")
    ax2.set_xticks(TEMPS)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/eqkin_van_t_hoff.png", dpi=150)
    plt.close(fig)


def fig_rates_vs_barrier(kin: dict, eq: dict, fam: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    reactive = eq["reactive"]
    dw = np.array([fam[m]["dW"] for m in reactive])
    xx = np.linspace(6, 20.5, 50)
    for key, lab, col, mk in (("kd", "k_d (1/time)", "tab:blue", "o"), ("ka", "k_a (volume/time)", "tab:red", "s")):
        y = np.array([kin["rows"][m][key][0] for m in reactive])
        e = np.array([kin["rows"][m][key][1] for m in reactive])
        ax.errorbar(dw, y, e, fmt=mk, color=col, capsize=3, label=f"{lab}, B_emd")
        f = kin[f"fit_{key}"]
        ax.plot(xx[xx <= 10.5], np.exp(f["a"] + f["b"] * xx[xx <= 10.5]), color=col, lw=1,
                label=f"fit: slope {f['b']:.3f} +- {f['sb']:.3f} per unit dW")
        ax.plot(xx[xx >= 10], np.exp(f["a"] + f["b"] * xx[xx >= 10]), color=col, lw=1, ls=":")
        ul = kin["rows"]["B20"][f"{key}_ul"]
        ax.errorbar(20 + (0.15 if key == "ka" else -0.15), ul, yerr=ul * 0.6, uplims=True, fmt=mk,
                    mfc="white", color=col, capsize=3, label=f"B20 95% upper limit ({key})")
    ax.set_yscale("log")
    style(ax, "barrier height dW (reduced units, epsilon)", "rate constant (reduced units)",
          "Rate constants at T = 1, rho = 0.02 (NVE); dotted: extrapolation")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/eqkin_rates_vs_barrier.png", dpi=150)
    plt.close(fig)


def fig_arrhenius(kin: dict) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
    off = {"B6.5": -0.003, "B7": 0.0, "B8": 0.003}
    for ax, key, lab in ((axs[0], "kd", "k_d (1/time)"), (axs[1], "ka", "k_a (volume/time)")):
        for m in MEMBERS_A:
            pts = kin["arr"][m][key]["pts"]
            x = np.array([1 / pts[t][3] for t in TEMPS])
            y = np.array([pts[t][0] for t in TEMPS])
            e = np.array([pts[t][1] for t in TEMPS])
            f = kin["arr"][m][key]["4T"]
            ax.errorbar(x + off[m], y, e, fmt="o", color=COLORS[m], capsize=3,
                        label=f"{m}: E_a = {-f['b']:.2f} +- {f['sb']:.2f} (T>=0.95)")
            xx = np.linspace(0.89, 1.06, 10)
            ax.plot(xx, np.exp(f["a"] + f["b"] * xx), color=COLORS[m], lw=1)
        ax.set_yscale("log")
        style(ax, "1/T (reduced units)", f"{lab}, reduced units", f"Arrhenius plot of {lab.split()[0]}, A_thermo")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/eqkin_arrhenius.png", dpi=150)
    plt.close(fig)


def fig_tau(kin: dict, eq: dict, fam: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    reactive = eq["reactive"]
    dw = np.array([fam[m]["dW"] for m in reactive])
    for key, lab, mk, col in (("tauT", "1/(k_d + 4 k_a n_M), isothermal", "s", "tab:blue"),
                              ("tauE", "same + NVE heat coupling (C_V = 2.5 N, estimate)", "D", "tab:green"),
                              ("tau_int", "measured tau_int(N_D), B_emd (NVE), mean +- SE", "o", "k")):
        ax.errorbar(dw + {"tauT": -0.08, "tauE": 0.0, "tau_int": 0.08}[key],
                    [kin["rows"][m][key][0] for m in reactive], [kin["rows"][m][key][1] for m in reactive],
                    fmt=mk, color=col, capsize=3, label=lab)
    ax.errorbar(np.array([fam[m]["dW"] for m in MEMBERS_A]) + 0.16,
                [kin["rows"][m]["tau_int_A"][0] for m in MEMBERS_A],
                [kin["rows"][m]["tau_int_A"][1] for m in MEMBERS_A], fmt="^", color="tab:red", capsize=3,
                label="measured tau_int(N_D), A_thermo T = 1 (CSVR)")
    ax.axhline(20000 / 40, color="gray", ls=":", lw=1, label="B_emd T_run/40 = 500 (tau_int flag threshold)")
    ax.axhline(20000 / 10, color="gray", ls="--", lw=1, label="B_emd T_run/10 = 2000 (tau_int estimate unreliable above)")
    ax.axhline(10000 / 40, color="tab:red", ls=":", lw=1, alpha=0.6, label="A_thermo T_run/40 = 250")
    ax.axhline(10000 / 10, color="tab:red", ls="--", lw=1, alpha=0.6, label="A_thermo T_run/10 = 1000")
    ax.set_yscale("log")
    style(ax, "barrier height dW (reduced units)", "time (reduced units, tau)",
          "Chemical relaxation time at T = 1, rho = 0.02")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/eqkin_tau_chem.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fam = load_family()
    kcal = finite_density_k(0.02)
    b_runs = load_runs("B_emd")
    a_runs = load_runs("A_thermo")
    b = {m: [r for r in b_runs if r["member"] == m] for m in MEMBERS_B}
    a_all = {(m, t): [r for r in a_runs if r["member"] == m and math.isclose(r["T_nom"], t)]
             for m in MEMBERS_A for t in TEMPS}
    inhom_b = [r["name"] for r in b_runs if not homogeneous(r)]
    record("B_emd_runs_inhomogeneous", len(inhom_b), None, f"{RES}/runs/B_emd/*.json", ", ".join(inhom_b))
    chk = check_pooling(b, a_all)
    eq = part_a(b, a_all, fam, kcal)
    vh = part_b(a_all, fam)
    kin = part_c(b, a_all, fam, eq, vh)
    extras(b, a_all, fam, eq, vh, kin)
    fig_k_vs_barrier(eq, fam)
    fig_van_t_hoff(vh, a_all, fam, kcal)
    fig_rates_vs_barrier(kin, eq, fam)
    fig_arrhenius(kin)
    fig_tau(kin, eq, fam)
    with open(OUT, "w") as f:
        json.dump({"section": "02_equilibrium_kinetics", "script": "tools/report/equilibrium_kinetics.py",
                   "S_MAX": S_MAX, "numbers": TABLE}, f, indent=1)
    for e in TABLE:
        v = "None" if e["value"] is None else f"{e['value']:.6g}"
        er = "" if e["error"] is None else f" +- {e['error']:.3g}"
        print(f"{e['name']:55s} {v}{er}   {e['note']}")
    print(f"pooling check: {chk}")


if __name__ == "__main__":
    main()
