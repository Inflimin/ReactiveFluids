#!/usr/bin/env python3
"""Section 3 of the christmas2026 report: equilibrium transport at T = 1.

    python3 tools/report/transport.py          (from the repository root)

Reads only results/christmas2026 (and data/family_geometry.json for the
barrier labels and dH) and computes (runtime about 2 minutes, mostly the
synthetic tau_int test):

* per member of B_emd (6 members x 7 replicas, rho = 0.02, N = 1024) the
  pooled Green-Kubo lambda_0, lambda_eq, lambda_R, lambda_R(BB), the ratio
  h_ED / (dH/2), D_12, eta, zeta, zeta_full, k_d, K
  (pooled/B_emd/B_emd__<m>.json, aggregate.py: jackknife over replicas);
* chi-square tests of a constant over the barrier, and B20 against the
  reactive mean;
* lambda_R against lambda_R(BB): the excess, the "heat of transport"
  Q* = h_ED - dH/2, the dH that would remove the excess, and the
  sensitivity to the dimer definition (bound vs geometric flux, EH);
* self-diffusion from the MSD (runs/B_emd/*.json, D_self_MSD; mean and
  standard error over replicas; no VACF channel exists);
* Green-Kubo against Einstein-Helfand (runs/*/*.json, both per replica;
  jackknife of the difference over replicas);
* bulk viscosity: zeta (window [t1, t2]) and zeta_full (window of a few
  tau_int(N_D), capped at T_run/10) against tau_chem = 1/(k_d (1 + 4 K n_M))
  and the NVE estimate tau_NVE (section 2d), with the exact expectation of
  the Einstein-Helfand estimator for an exponential chemical relaxation
  (finite run, mean removed, bridge factor); generalised least-squares fit
  of its amplitude A and time factor c (replica covariance of zeta and
  zeta_full, shared zeta(B20) error) and profile errors in (A, c);
* the bias of analyse.integrated_time (tau_int) for synthetic exponential
  series of the B_emd length, and the measured tau_int(N_D) against the
  expected estimate for tau = tau_chem, tau_NVE and the fitted c;
* numbers shared with section 2, recomputed with the estimators of
  tools/report/equilibrium_kinetics.py from results/christmas2026/runs
  (van 't Hoff dH at rho = 0.02, tau_NVE, CSVR tau_int at T = 1, the 95 %
  bound on k_d of B20); x_D with replica errors; Student-t(6) p-values;
* size (B_emd_size256 N = 256, B_emd N = 1024, B_emd_size N = 4096) and
  density (B_emd_density rho = 0.01, 0.03) dependence.

Outputs: PNG figures in docs/figures/christmas2026/ (prefix transport_)
and the table of every quoted number in
results/christmas2026_report/03_transport.json.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results" / "christmas2026"
FIG = REPO / "docs" / "figures" / "christmas2026"
OUT = REPO / "results" / "christmas2026_report" / "03_transport.json"
MEMBERS = ["B6.5", "B7", "B8", "B9", "B10", "B20"]
REACTIVE = MEMBERS[:-1]
T_RUN = 20000.0           # B_emd production time (inputs/; checked below)
UNIT = "reduced units"


def load_analyse() -> types.ModuleType:
    """tools/analyse.py (for `derived`, the formulas behind the ratios)."""
    path = REPO / "tools" / "analyse.py"
    mod = types.ModuleType("analyse")
    mod.__file__ = str(path)
    sys.modules["analyse"] = mod
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102 (our own tool)
    return mod


AN = load_analyse()


def load_eqkin() -> types.ModuleType:
    """tools/report/equilibrium_kinetics.py (section 2): its run loader and
    pooled estimators (van 't Hoff dH, NVE relaxation time, CSVR tau_int,
    B20 rate bound) are reused so that both sections compute these numbers
    from results/christmas2026 in the same way. Only its functions are used;
    its main() (figures, its own JSON) is not run."""
    path = REPO / "tools" / "report" / "equilibrium_kinetics.py"
    mod = types.ModuleType("equilibrium_kinetics")
    mod.__file__ = str(path)
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102 (our own tool)
    return mod


EK = load_eqkin()


# ----------------------------------------------------------------------
# bookkeeping
# ----------------------------------------------------------------------

class Table:
    """Every quoted number: key -> value, error, source file, note."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def add(self, key: str, value, error=None, source: str = "", note: str = ""):
        f = lambda x: None if x is None or not np.isfinite(x) else float(x)  # noqa: E731
        self.rows[key] = {"value": f(value), "error": f(error), "source": source, "note": note}
        return value

    def write(self) -> None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"section": "03_transport", "script": "tools/report/transport.py",
                                   "numbers": self.rows}, indent=1))


TAB = Table()


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def pooled_path(group: str, member: str, grid: str = "") -> Path:
    stem = "__".join(x for x in (group, member, grid) if x)
    return RES / "pooled" / group / f"{stem}.json"


def pooled(group: str, member: str, grid: str = "") -> dict:
    return json.loads(pooled_path(group, member, grid).read_text())


def runs(group: str, name: str) -> list[tuple[Path, dict]]:
    """analyse.py results of the replicas <name>_r<k> of a group."""
    files = sorted((RES / "runs" / group).glob(f"{name}_r*.json"),
                   key=lambda p: int(p.stem.rsplit("_r", 1)[1]))
    return [(p, json.loads(p.read_text())[0]) for p in files]


def family() -> dict:
    rows = json.loads((REPO / "data" / "family_geometry.json").read_text())["rows"]
    return {r["name"]: r for r in rows}


FAM = family()


def val(x):
    """Value of an analyse entry (dict with value or a bare number)."""
    if isinstance(x, dict):
        x = x["value"]
    return float("nan") if x is None else float(x)


# ----------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------

def chi2_sf(chi2: float, dof: int) -> float:
    """P(X > chi2) for a chi-square with dof degrees of freedom
    (regularized upper incomplete gamma, series / continued fraction)."""
    a, x = dof / 2.0, chi2 / 2.0
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:
        s, term, n = 1.0 / a, 1.0 / a, a
        for _ in range(500):
            n += 1
            term *= x / n
            s += term
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = 1.0 / (an * d + b)
        c = b + an / c
        h *= d * c
    return h * math.exp(-x + a * math.log(x) - gln)


def const_test(v, e) -> dict:
    """Weighted mean of v (errors e) and the chi-square of a constant."""
    v, e = np.asarray(v, float), np.asarray(e, float)
    w = 1.0 / e**2
    m = float(np.sum(w * v) / np.sum(w))
    chi2 = float(np.sum(w * (v - m) ** 2))
    dof = len(v) - 1
    return {"mean": m, "se": float(np.sum(w) ** -0.5), "chi2": chi2, "dof": dof,
            "p": chi2_sf(chi2, dof)}


def signif(a, ea, b, eb) -> tuple[float, float, float]:
    """(a - b, combined error, (a - b)/combined error)."""
    d, s = a - b, math.hypot(ea, eb)
    return d, s, d / s if s > 0 else float("nan")


def t6_two_sided(t: float) -> float:
    """Two-sided p-value of Student's t with 6 degrees of freedom (a
    7-replica jackknife error): closed form for even dof,
    P(|T| > t) = 1 - sqrt(x) (1 + (1-x)/2 + 3(1-x)^2/8), x = t^2/(t^2 + 6)."""
    x = t * t / (t * t + 6.0)
    return 1.0 - math.sqrt(x) * (1 + (1 - x) / 2 + 3 * (1 - x) ** 2 / 8)


def gauss_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def jackknife(units: list, fn) -> tuple[float, float]:
    """fn(all units) and its jackknife error over the units."""
    full = fn(units)
    n = len(units)
    if n < 2:
        return full, float("nan")
    loo = np.array([fn(units[:i] + units[i + 1:]) for i in range(n)])
    return full, float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def linfit(x, y, e) -> dict:
    """Weighted straight line y = a + b x with parameter errors and chi2."""
    x, y, e = map(lambda z: np.asarray(z, float), (x, y, e))
    A = np.vstack([np.ones_like(x), x]).T
    w = 1 / e**2
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = float(np.sum(w * (y - A @ p) ** 2))
    return {"a": p[0], "se_a": math.sqrt(cov[0, 0]), "b": p[1], "se_b": math.sqrt(cov[1, 1]),
            "chi2": chi2, "dof": len(x) - 2}


# ----------------------------------------------------------------------
# 1. pooled B_emd table and constancy tests
# ----------------------------------------------------------------------

QTY = ["lambda_0", "lambda_eq", "lambda_R", "lambda_R_BB", "h_ED_over_dH_half", "D_12",
       "eta", "zeta", "zeta_full", "k_d", "K_bound", "x_D", "T", "L_EE", "L_ED", "L_DD"]


def barrier_table() -> dict:
    """{member: {quantity: (value, se)}} from pooled/B_emd, recorded."""
    tab = {}
    for m in MEMBERS:
        p = pooled_path("B_emd", m)
        d = json.loads(p.read_text())
        q = d["quantities"]
        tab[m] = {k: (q[k]["value"], q[k]["se"]) for k in QTY if k in q}
        tab[m]["dH"] = (d["dH"], 0.0)
        tab[m]["replicas"] = d["replicas"]
        for k in QTY:
            if k in q:
                TAB.add(f"B_emd.{m}.{k}", q[k]["value"], q[k]["se"], rel(p), q[k]["src"])
        # derived: lambda_R / lambda_R_BB = (h_ED / (dH/2))^2 identically
        h, eh = tab[m]["h_ED_over_dH_half"]
        r = tab[m]["lambda_R"][0] / tab[m]["lambda_R_BB"][0]
        TAB.add(f"B_emd.{m}.lambda_R_over_BB", r, 2 * h * eh, rel(p),
                "= (h_ED/(dH/2))^2; error 2 h se(h) (the ratio of the pooled values)")
        TAB.add(f"B_emd.{m}.identity_ratio_minus_h2", r - h * h, None, rel(p),
                "verified identity lambda_R/lambda_R_BB - (h_ED/(dH/2))^2 (should be 0)")
        TAB.add(f"B_emd.{m}.Qstar", h * d["dH"] / 2 - d["dH"] / 2, eh * abs(d["dH"]) / 2, rel(p),
                "h_ED - dH/2 (energy per unit dimer flux beyond dH/2)")
        TAB.add(f"B_emd.{m}.h_ED", h * d["dH"] / 2, eh * abs(d["dH"]) / 2, rel(p), "h_ED = L_ED/L_DD")
        TAB.add(f"B_emd.{m}.dH", d["dH"], None, rel(p), "family dH_vH_T1 (--dH auto)")
    return tab


def constancy_tests(tab: dict) -> dict:
    """chi2 of a constant over the barrier (all 6, reactive 5) and B20 vs
    the reactive weighted mean."""
    out = {}
    src = "pooled/B_emd/B_emd__<member>.json"
    for k in ["lambda_0", "lambda_eq", "lambda_R", "lambda_R_BB", "h_ED_over_dH_half", "D_12", "eta",
              "lambda_R_over_BB"]:
        if k == "lambda_R_over_BB":
            v = [TAB.rows[f"B_emd.{m}.lambda_R_over_BB"]["value"] for m in MEMBERS]
            e = [TAB.rows[f"B_emd.{m}.lambda_R_over_BB"]["error"] for m in MEMBERS]
        else:
            v = [tab[m][k][0] for m in MEMBERS]
            e = [tab[m][k][1] for m in MEMBERS]
        allm, rx = const_test(v, e), const_test(v[:-1], e[:-1])
        d, s, z = signif(v[-1], e[-1], rx["mean"], rx["se"])
        out[k] = {"all": allm, "reactive": rx, "B20_minus_reactive": (d, s, z)}
        for lab, t in (("all6", allm), ("reactive5", rx)):
            TAB.add(f"const.{k}.{lab}.mean", t["mean"], t["se"], src, "weighted mean")
            TAB.add(f"const.{k}.{lab}.chi2", t["chi2"], None, src, f"dof {t['dof']}")
            TAB.add(f"const.{k}.{lab}.p", t["p"], None, src, "P(chi2 > observed)")
        TAB.add(f"const.{k}.B20_minus_reactive", d, s, src, f"significance {z:.2f}")
    return out


def bb_excess(tab: dict) -> dict:
    """lambda_R - lambda_R(BB) per member with its significance. The two
    share L_DD; the error of the difference is propagated from h:
    lambda_R - BB = BB (h^2 - 1) with se(BB) and se(h) from the jackknife
    (treated as independent: conservative)."""
    out = {}
    for m in MEMBERS:
        lr, elr = tab[m]["lambda_R"]
        bb, ebb = tab[m]["lambda_R_BB"]
        h, eh = tab[m]["h_ED_over_dH_half"]
        diff = lr - bb
        err = math.hypot(ebb * (h * h - 1), bb * 2 * h * eh)
        out[m] = (diff, err, diff / err, (h - 1) / eh)
        TAB.add(f"BB.{m}.lambda_R_minus_BB", diff, err, rel(pooled_path("B_emd", m)),
                f"significance {diff / err:.2f}; (h-1)/se(h) = {(h - 1) / eh:.2f}")
    return out


def h_summary() -> None:
    """Weighted mean of h_ED/(dH/2) and of h_ED, and the dH that would make
    the ratio 1 (to compare with the van 't Hoff dH of section 2)."""
    for lab, ms in (("all6", MEMBERS), ("reactive5", REACTIVE)):
        h = const_test([TAB.rows[f"B_emd.{m}.h_ED_over_dH_half"]["value"] for m in ms],
                       [TAB.rows[f"B_emd.{m}.h_ED_over_dH_half"]["error"] for m in ms])
        TAB.add(f"hratio.{lab}.significance_above_1", (h["mean"] - 1) / h["se"], None, "pooled/B_emd",
                "(weighted mean - 1)/se of h_ED/(dH/2)")
        e = const_test([TAB.rows[f"B_emd.{m}.h_ED"]["value"] for m in ms],
                       [TAB.rows[f"B_emd.{m}.h_ED"]["error"] for m in ms])
        TAB.add(f"hratio.{lab}.h_ED_mean", e["mean"], e["se"], "pooled/B_emd",
                f"weighted mean of h_ED = L_ED/L_DD; chi2 {e['chi2']:.2f}/{e['dof']}")
        TAB.add(f"hratio.{lab}.dH_required", 2 * e["mean"], 2 * e["se"], "pooled/B_emd",
                "dH that would make lambda_R = lambda_R(BB) (= 2 h_ED)")
        TAB.add(f"hratio.{lab}.Qstar_mean", e["mean"] - np.mean([FAM[m]["dH_vH_T1"] for m in ms]) / 2, e["se"],
                "pooled/B_emd + family", "mean h_ED minus mean dH/2")


def section2_numbers() -> dict:
    """Numbers of section 2 that this section needs, recomputed here with
    section 2's own estimators (EK) from results/christmas2026/runs:
    van 't Hoff dH at rho = 0.02 (A_thermo, B6.5-B8, 4 temperatures),
    tau_chem isothermal and NVE per member (B_emd), tau_int(N_D) and the
    isothermal tau_chem of the CSVR runs at T = 1 (A_thermo), and the
    95 % bound on k_d of B20 (no event)."""
    fam = EK.load_family()
    b_runs, a_runs = EK.load_runs("B_emd"), EK.load_runs("A_thermo")
    b = {m: [r for r in b_runs if r["member"] == m] for m in MEMBERS}
    a_all = {(m, t): [r for r in a_runs if r["member"] == m and math.isclose(r["T_nom"], t)]
             for m in EK.MEMBERS_A for t in EK.TEMPS}
    vh = EK.part_b(a_all, fam)
    du, edu = vh["dU_mean_4T"]
    out = {"dH_vH": (du - 1.0, edu), "dU_vH": (du, edu), "nve": {}, "csvr": {}}
    srcA = "results/christmas2026/runs/A_thermo/{B6.5,B7,B8}_Temperature*_r*.json"
    TAB.add("sec2.dH_vH_rho0.02", du - 1.0, edu, srcA,
            "van 't Hoff dH = dU - kT at rho = 0.02, weighted mean of B6.5, B7, B8 over T = 0.95-1.1, "
            "homogeneous runs (equilibrium_kinetics.part_b)")
    for m in REACTIVE:
        src = f"results/christmas2026/runs/B_emd/{m}_r*.json"
        t_iso = EK.est(EK.tau_isothermal, b[m])
        t_nve = EK.est(lambda x, m=m: EK.tau_nve(x, fam[m]["dU_vH_T1"]), b[m])
        out["nve"][m] = {"iso": t_iso, "nve": t_nve}
        TAB.add(f"sec2.{m}.tau_chem_NVE", *t_nve, src,
                "1/(k_d (1 + 4 K n_M + N_D dU^2/(T^2 C_V))), C_V = 2.5 N (estimate; section 2d)")
        TAB.add(f"sec2.{m}.kd_inverse", 1 / EK.k_d(b[m]), None, src,
                "1/k_d (pooled event rate)")
    for m in EK.MEMBERS_A:
        runs1 = a_all[(m, 1.0)]
        src = f"results/christmas2026/runs/A_thermo/{m}_Temperature1.0_r*.json"
        ti = np.array([r["tau_ND"] for r in runs1])
        tint = (float(ti.mean()), float(ti.std(ddof=1) / math.sqrt(len(ti))))
        t_iso = EK.est(EK.tau_isothermal, runs1)
        r = tint[0] / t_iso[0]
        er = r * math.hypot(tint[1] / tint[0], t_iso[1] / t_iso[0])
        out["csvr"][m] = {"tau_int": tint, "iso": t_iso, "ratio": (r, er), "n": len(ti)}
        TAB.add(f"sec2.{m}.CSVR_tau_int_ND", *tint, src, f"CSVR, T = 1, {len(ti)} runs of 10000 tau, mean +- SE")
        TAB.add(f"sec2.{m}.CSVR_tau_chem_iso", *t_iso, src, "isothermal formula, A_thermo T = 1 rates")
        TAB.add(f"sec2.{m}.CSVR_tau_int_over_tau_iso", r, er, src, "CSVR: no energy feedback, so tau_iso applies")
    # B20: no event; one-sided 95 % Poisson bound (as section 2)
    runs20 = b["B20"]
    exp_d = sum(x["duration"] * x["ND_bound"] for x in runs20)
    kd_ul = -math.log(0.05) / exp_d
    out["B20_kd_ul"] = kd_ul
    TAB.add("sec2.B20.kd_upper95", kd_ul, None, "results/christmas2026/runs/B_emd/B20_r*.json",
            f"0 dissociations in {exp_d:.4g} dimer-tau; 1/k_d > {1 / kd_ul:.3g}")
    TAB.add("sec2.B20.kd_inverse_lower95", 1 / kd_ul, None, "results/christmas2026/runs/B_emd/B20_r*.json",
            "lower bound on 1/k_d of B20 (95 %, no event observed)")
    return out


def h_reference(s2: dict) -> None:
    """h_ED/(dH/2) against 1 with and without the uncertainty of the
    reference dH; the dH that would make the ratio 1 against the van 't
    Hoff dH at rho = 0.02; and the ratio with dU instead of dH."""
    dh, edh = s2["dH_vH"]
    for lab, ms in (("all6", MEMBERS), ("reactive5", REACTIVE)):
        h = const_test([TAB.rows[f"B_emd.{m}.h_ED_over_dH_half"]["value"] for m in ms],
                       [TAB.rows[f"B_emd.{m}.h_ED_over_dH_half"]["error"] for m in ms])
        eref = h["mean"] * edh / abs(dh)     # relative error of the reference dH/2
        etot = math.hypot(h["se"], eref)
        TAB.add(f"hratio.{lab}.mean", h["mean"], h["se"], "pooled/B_emd", "weighted mean of h_ED/(dH/2), dilute dH exact")
        TAB.add(f"hratio.{lab}.error_incl_dH", h["mean"], etot, "pooled/B_emd + sec2.dH_vH_rho0.02",
                f"error including the relative error {edh / abs(dh):.4f} of dH measured at rho = 0.02")
        TAB.add(f"hratio.{lab}.significance_incl_dH", (h["mean"] - 1) / etot, None,
                "pooled/B_emd + sec2.dH_vH_rho0.02", "(mean - 1)/combined error")
        req = TAB.rows[f"hratio.{lab}.dH_required"]
        d, e, z = signif(req["value"], req["error"], dh, edh)
        TAB.add(f"hratio.{lab}.dH_required_minus_vH", d, e, "pooled/B_emd + sec2.dH_vH_rho0.02", f"significance {z:.2f}")
        du = const_test([TAB.rows[f"B_emd.{m}.h_ED"]["value"] / (FAM[m]["dU_vH_T1"] / 2) for m in ms],
                        [TAB.rows[f"B_emd.{m}.h_ED"]["error"] / abs(FAM[m]["dU_vH_T1"] / 2) for m in ms])
        TAB.add(f"hratio.{lab}.h_over_dU_half", du["mean"], du["se"], "pooled/B_emd + family dU_vH_T1",
                "h_ED/(dU/2): the ratio if dU were used instead of dH")


def xd_replicas(group: str, name: str) -> tuple[float, float, int]:
    """x_D = N_D/(N - N_D) per replica (bound dimers): mean and standard
    error over replicas (the pooled se of x_D is 0 by construction)."""
    rs = [r for _, r in runs(group, name)]
    x = np.array([r["statics"]["ND_bound"]["value"] / (r["N"] - r["statics"]["ND_bound"]["value"]) for r in rs])
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))), len(x)


def xd_tests() -> dict:
    """x_D +- replica SE per B_emd member, chi2 of a constant over the
    reactive five, and B20 (exactly 49 dimers) against the reactive mean."""
    out = {m: xd_replicas("B_emd", m) for m in MEMBERS}
    for m in MEMBERS:
        TAB.add(f"B_emd.{m}.x_D_replicas", out[m][0], out[m][1], f"results/christmas2026/runs/B_emd/{m}_r*.json",
                "mean +- SE over replicas of N_D/(N - N_D), statics.ND_bound")
    t = const_test([out[m][0] for m in REACTIVE], [out[m][1] for m in REACTIVE])
    TAB.add("xD.reactive5.mean", t["mean"], t["se"], "runs/B_emd/*.json", f"chi2 {t['chi2']:.2f}/{t['dof']}, p {t['p']:.3g}")
    TAB.add("xD.reactive5.chi2", t["chi2"], None, "runs/B_emd/*.json", f"dof {t['dof']}, p {t['p']:.3g}")
    d, e, z = signif(out["B6.5"][0], out["B6.5"][1], out["B9"][0], out["B9"][1])
    TAB.add("xD.B6.5_minus_B9", d, e, "runs/B_emd/*.json", f"significance {z:.2f}")
    d, e, z = signif(out["B20"][0], 0.0, t["mean"], t["se"])
    TAB.add("xD.B20_minus_reactive", d, e, "runs/B_emd/*.json", f"significance {z:.2f} (B20 has no spread)")
    out["test"] = t
    return out


# ----------------------------------------------------------------------
# 2. per-replica quantities: D_self, GK vs EH
# ----------------------------------------------------------------------

def nd_of(xd: float, n: int) -> float:
    """Bound dimers from x_D = N_D / (N - N_D)."""
    return xd * n / (1 + xd)


def self_diffusion(group: str, name: str) -> tuple[float, float, int]:
    """Mean D_self_MSD over replicas and its standard error."""
    d = np.array([r["transport"]["D_self_MSD"] for _, r in runs(group, name)], float)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), len(d)


GKEH = ["L_EE", "L_DD", "L_ED", "eta", "lambda_eq", "lambda_0", "lambda_R", "D_12", "h_ED_over_dH_half"]


def gk_vs_eh(m: str, tab: dict) -> dict:
    """Pool the per-replica GK and EH Onsager coefficients the way
    aggregate.py does (mean of L's, then ratios) and jackknife the
    difference EH - GK over replicas."""
    rs = [r for _, r in runs("B_emd", m)]
    T, xd = tab[m]["T"][0], tab[m]["x_D"][0]
    n, v, dh = rs[0]["N"], rs[0]["V"], tab[m]["dH"][0]
    nd = nd_of(xd, n)
    units = [{"gk": {k: val(r["transport"][k]) for k in ("L_EE", "L_DD", "L_ED", "eta")},
              "eh": {k: val(r["transport"][k + "_EH"]) for k in ("L_EE", "L_DD", "L_ED", "eta")}}
             for r in rs]

    def pool(us, which, key):
        mean = {k: np.mean([u[which][k] for u in us]) for k in ("L_EE", "L_DD", "L_ED", "eta")}
        d = AN.derived(mean["L_EE"], mean["L_ED"], mean["L_DD"], T, v, n, nd, dh)
        d.update(mean)
        return d[key]

    out = {}
    for key in GKEH:
        g, eg = jackknife(units, lambda us: pool(us, "gk", key))
        e, ee = jackknife(units, lambda us: pool(us, "eh", key))
        dd, edd = jackknife(units, lambda us: pool(us, "eh", key) - pool(us, "gk", key))
        out[key] = {"gk": (g, eg), "eh": (e, ee), "diff": (dd, edd)}
        src = f"results/christmas2026/runs/B_emd/{m}_r*.json"
        TAB.add(f"GKEH.{m}.{key}.GK", g, eg, src, "repooled per-replica GK plateau values")
        TAB.add(f"GKEH.{m}.{key}.EH", e, ee, src, "pooled per-replica Einstein-Helfand")
        TAB.add(f"GKEH.{m}.{key}.EH_minus_GK", dd, edd, src,
                f"jackknife of the difference over replicas; significance {dd / edd:.2f}")
        # verified identity: our GK pooling reproduces aggregate.py
        if key in tab[m]:
            TAB.add(f"GKEH.{m}.{key}.repool_minus_pooled", g - tab[m][key][0], None,
                    rel(pooled_path("B_emd", m)), "verified identity (should be ~0)")
    geo = [{"L_ED": val(r["transport"]["L_ED_geom_EH"]), "L_DD": val(r["transport"]["L_DD_geom_EH"]),
            "L_EDb": val(r["transport"]["L_ED_EH"]), "L_DDb": val(r["transport"]["L_DD_EH"])} for r in rs]
    hg, ehg = jackknife(geo, lambda us: np.mean([u["L_ED"] for u in us]) / np.mean([u["L_DD"] for u in us])
                        / (0.5 * dh))
    dg, edg = jackknife(geo, lambda us: np.mean([u["L_ED"] for u in us]) / np.mean([u["L_DD"] for u in us])
                        / (0.5 * dh) - np.mean([u["L_EDb"] for u in us]) / np.mean([u["L_DDb"] for u in us])
                        / (0.5 * dh))
    TAB.add(f"hratio.{m}.geom_EH", hg, ehg, f"results/christmas2026/runs/B_emd/{m}_r*.json",
            "h_ED/(dH/2) with the geometric (r < 0.8) dimer flux, EH")
    TAB.add(f"hratio.{m}.geom_minus_bound_EH", dg, edg, f"results/christmas2026/runs/B_emd/{m}_r*.json",
            "geometric minus bound dimer definition (EH, jackknife of the difference)")
    zs = [(val(r["transport"]["zeta"]), val(r["transport"]["zeta_short_GK"])) for r in rs]
    out["zeta_pairs"] = zs
    return out


# ----------------------------------------------------------------------
# 3. bulk viscosity and the chemical relaxation
# ----------------------------------------------------------------------

def eh_capture(tau: float, l1: float, l2: float, t_run: float) -> float:
    """Expected Einstein-Helfand slope estimate (as in analyse.eh_slopes for
    the trace: increments about the sample mean of the run, divided by the
    bridge factor 1 - l/T, half the slope between l1 and l2) for a process
    with correlation exp(-|t|/tau), relative to its full integral tau.

    E[(A_l - (l/T) B)^2], A_l = int_t^{t+l} x, B = int_0^T x, averaged over
    origins t in [0, T - l]: Var A_l - 2 (l/T) <Cov(A_l, B)> + (l/T)^2 Var B
    with Var over a length a = 2 tau^2 (a/tau - 1 + exp(-a/tau))."""
    def var(a):
        return 2 * tau * tau * (a / tau - 1 + math.exp(-a / tau))

    def g(l):
        span = t_run - l
        mexp = tau / span * (1 - math.exp(-span / tau))        # <exp(-t/tau)> over origins
        cov = tau * (2 * l - 2 * tau * (1 - math.exp(-l / tau)) * mexp)
        e = var(l) - 2 * (l / t_run) * cov + (l / t_run) ** 2 * var(t_run)
        return e / (1 - l / t_run)

    return (g(l2) - g(l1)) / (2 * (l2 - l1)) / tau


def tau_chem(tab_m: dict, n: int, v: float) -> tuple[float, float]:
    """tau_chem = 1/(k_d (1 + 4 K n_M)) (docs/CAMPAIGN.md) and its error
    from k_d and K (bound definition, pooled)."""
    kd, ekd = tab_m["k_d"]
    K, eK = tab_m["K_bound"]
    nd = nd_of(tab_m["x_D"][0], n)
    nm = (n - 2 * nd) / v
    f = 1 + 4 * K * nm
    tau = 1 / (kd * f)
    etau = tau * math.hypot(ekd / kd, 4 * nm * eK / f)
    return tau, etau


def zeta_member_data(tab: dict) -> dict:
    """Per reactive member: tau_chem, measured tau_int(N_D), the windows of
    every replica, k_d tau_c(J_D), recorded."""
    out = {}
    for m in REACTIVE:
        rs = [r for _, r in runs("B_emd", m)]
        n, v = rs[0]["N"], rs[0]["V"]
        tau, etau = tau_chem(tab[m], n, v)
        tint = np.array([r["transport"]["tau_ND_bound"] for r in rs])
        miss = np.array([r["transport"]["zeta_full_chem_missed"] for r in rs])
        tcd = np.array([r["transport"]["tau_c"]["J_D"] for r in rs])
        out[m] = {"tau": tau, "etau": etau, "tau_int": float(tint.mean()),
                  "etau_int": float(tint.std(ddof=1) / math.sqrt(len(tint))),
                  "full_lags": [(*r["transport"]["zeta_full_lags"], r["time"]) for r in rs],
                  "short_lags": [(*r["transport"]["eh_lags"], r["time"]) for r in rs],
                  "r_zz": float(np.corrcoef([val(r["transport"]["zeta_full"]) for r in rs],
                                            [val(r["transport"]["zeta"]) for r in rs])[0, 1])}
        src = rel(pooled_path("B_emd", m))
        runsrc = f"results/christmas2026/runs/B_emd/{m}_r*.json"
        TAB.add(f"zeta.{m}.tau_chem", tau, etau, src, "1/(k_d (1 + 4 K_bound n_M)), pooled k_d, K")
        TAB.add(f"zeta.{m}.tau_int_ND", tint.mean(), out[m]["etau_int"], runsrc,
                "mean over replicas of tau_ND_bound (integrated autocorrelation time of N_D)")
        r = tint.mean() / tau
        TAB.add(f"zeta.{m}.tau_int_over_tau_chem", r, r * math.hypot(out[m]["etau_int"] / tint.mean(), etau / tau),
                runsrc, "should be ~1 for an exponential relaxation if T_run >> tau and the estimator is unbiased")
        TAB.add(f"zeta.{m}.replica_corr_zeta_full_zeta", out[m]["r_zz"], None, runsrc,
                "correlation over the 7 replicas of per-run zeta_full and zeta")
        TAB.add(f"zeta.{m}.analyse_missed", miss.mean(), None, runsrc,
                "analyse.py zeta_full_chem_missed (assumes tau = tau_int(N_D), infinite run)")
        TAB.add(f"zeta.{m}.zeta_full_minus_zeta", tab[m]["zeta_full"][0] - tab[m]["zeta"][0],
                math.hypot(tab[m]["zeta_full"][1], tab[m]["zeta"][1]), src,
                "errors combined as independent (they are positively correlated: conservative)")
        kt = tab[m]["k_d"][0] * tcd.mean()
        TAB.add(f"GKrate.{m}.kd_tauc_JD", kt, None, src + " + " + runsrc,
                "k_d x tau_c(J_D): expected relative reduction of L_DD by reactions during the GK decay")
    return out


def capture(md: dict, which: str, tau: float) -> float:
    """Mean over replicas of the EH capture fraction of one window."""
    return float(np.mean([eh_capture(tau, *lag) for lag in md[which]]))


def zeta_cov(tab: dict, md: dict, members: list, joint: bool) -> np.ndarray:
    """Covariance of y = (zeta_full - z0, zeta - z0) over the members:
    per member the replica correlation r of (zeta_full, zeta) (both are
    means over the same 7 replicas), and the error of z0 = zeta(B20) is
    shared by every point."""
    keys = ["zeta_full", "zeta"] if joint else ["zeta_full"]
    se = [tab[m][k][1] for m in members for k in keys]
    n = len(se)
    c = np.diag(np.square(se))
    if joint:
        for i, m in enumerate(members):
            c[2 * i, 2 * i + 1] = c[2 * i + 1, 2 * i] = md[m]["r_zz"] * se[2 * i] * se[2 * i + 1]
    return c + tab["B20"]["zeta"][1] ** 2 * np.ones((n, n))


def fit_amplitude(tab: dict, md: dict, taus: dict, joint: bool, corr: bool = True
                  ) -> tuple[float, float, float, int]:
    """Generalised least squares for A in zeta_X - z0 = A tau F_X(tau) over
    the reactive members, tau = taus[m] (X = full, and short when joint).
    corr=False: diagonal errors (z0 error added in quadrature, as before)."""
    z0 = tab["B20"]["zeta"][0]
    x, y = [], []
    for m in REACTIVE:
        t = taus[m]
        for key, which in (("zeta_full", "full_lags"), ("zeta", "short_lags")):
            if key == "zeta" and not joint:
                continue
            x.append(t * capture(md[m], which, t))
            y.append(tab[m][key][0] - z0)
    x, y = np.array(x), np.array(y)
    c = zeta_cov(tab, md, REACTIVE, joint)
    if not corr:
        c = np.diag(np.diag(c))
    ci = np.linalg.inv(c)
    fisher = float(x @ ci @ x)
    A = float(x @ ci @ y) / fisher
    r = y - A * x
    return A, fisher ** -0.5, float(r @ ci @ r), len(x) - 1


def c_scan(tab: dict, md: dict, base: str, corr: bool = True) -> dict:
    """Joint fit with tau = c x base time (base 'tau' = isothermal tau_chem,
    'tau_nve' = NVE estimate); grid scan in c. Returns the best c, its
    Delta chi2 = 1 interval, the scan and chi2 at c = 1."""
    cs = np.round(np.arange(0.2, 8.001, 0.02), 3)
    scan = [fit_amplitude(tab, md, {m: c * md[m][base] for m in REACTIVE}, True, corr) for c in cs]
    chis = np.array([q[2] for q in scan])
    ib = int(np.argmin(chis))
    ok = chis <= chis[ib] + 1.0
    A, eA, chi2, dof = scan[ib]
    return {"cs": cs, "scan": scan, "chis": chis, "c": float(cs[ib]), "lo": float(cs[ok].min()),
            "hi": float(cs[ok].max()), "A": A, "eA": eA, "chi2": chi2, "dof": dof - 1,
            "chi2_c1": float(chis[np.argmin(abs(cs - 1))]), "ok": ok}


def profile_range(sc: dict, fn) -> tuple[float, float]:
    """Min and max of fn(A, c) over the Delta chi2 <= 1 region of (A, c)
    (68 % profile interval of fn). For each c on the grid the region is
    A_hat(c) +- se_A(c) sqrt(chi2_min + 1 - chi2(c))."""
    vals = []
    for c, (A, eA, chi2, _), ok in zip(sc["cs"], sc["scan"], sc["ok"]):
        if not ok:
            continue
        w = eA * math.sqrt(max(sc["chi2"] + 1.0 - chi2, 0.0))
        vals += [fn(A - w, c), fn(A + w, c)]
    return min(vals), max(vals)


# tau_int estimator check: synthetic exponential series through analyse.integrated_time
TAUINT_GRID = np.round(np.logspace(2.0, 4.6, 12), 1)
TAUINT_DT, TAUINT_NREP, TAUINT_SEED = 2.0, 300, 20261228


def tau_int_estimator_curve() -> dict:
    """Mean and SD of analyse.integrated_time for a stationary AR(1)
    (sampled Ornstein-Uhlenbeck) series with correlation time tau, run
    length T_RUN, sampling interval TAUINT_DT (the B_emd series stride is
    not in results/; dt = 0.5 and 2 give the same mean within the
    Monte Carlo error), TAUINT_NREP series per tau, fixed seed."""
    rng = np.random.default_rng(TAUINT_SEED)
    n = int(round(T_RUN / TAUINT_DT))
    mean, sd = [], []
    for tau in TAUINT_GRID:
        r = math.exp(-TAUINT_DT / tau)
        x = np.empty((n, TAUINT_NREP))
        x[0] = rng.standard_normal(TAUINT_NREP)
        e = rng.standard_normal((n, TAUINT_NREP)) * math.sqrt(1 - r * r)
        for i in range(1, n):
            x[i] = r * x[i - 1] + e[i]
        est = np.array([AN.integrated_time(x[:, k], TAUINT_DT)[0] for k in range(TAUINT_NREP)])
        mean.append(est.mean())
        sd.append(est.std(ddof=1))
    for tau, mu, s_ in zip(TAUINT_GRID, mean, sd):
        TAB.add(f"tauint_mc.tau{tau:g}.mean", mu, s_ / math.sqrt(TAUINT_NREP), "synthetic AR(1), analyse.integrated_time",
                f"expected tau_int estimate for true tau {tau:g}, T_run {T_RUN:g}; per-run SD {s_:.4g}")
    return {"tau": TAUINT_GRID, "mean": np.array(mean), "sd": np.array(sd)}


def tau_int_expected(curve: dict, tau: float) -> tuple[float, float]:
    """Interpolated (in log tau) mean and per-run SD of the estimator."""
    lt = np.log(curve["tau"])
    return (float(np.interp(math.log(tau), lt, curve["mean"])), float(np.interp(math.log(tau), lt, curve["sd"])))


def tau_int_tests(md: dict, curve: dict, c_iso: float) -> dict:
    """Measured tau_int(N_D) against the estimator expectation for three
    hypotheses: tau = tau_chem (isothermal), tau = tau_NVE, tau = c_iso
    tau_chem (bulk-viscosity fit). z uses the measured replica SE.
    Also a fit of c (tau = c tau_chem) to the five tau_int values through
    the estimator curve."""
    out = {}
    for m in REACTIVE:
        meas, emeas = md[m]["tau_int"], md[m]["etau_int"]
        out[m] = {}
        for lab, tau in (("iso", md[m]["tau"]), ("nve", md[m]["tau_nve"]), ("fit", c_iso * md[m]["tau"])):
            mu, sd = tau_int_expected(curve, tau)
            z = (meas - mu) / emeas
            out[m][lab] = (tau, mu, sd / math.sqrt(7), z)
            TAB.add(f"tauint.{m}.{lab}.expected", mu, sd / math.sqrt(7),
                    f"runs/B_emd/{m}_r*.json + tauint_mc",
                    f"true tau {tau:.4g}: expected mean of 7 estimates; (measured - expected)/SE_meas = {z:.2f}")
            TAB.add(f"tauint.{m}.{lab}.z", z, None, f"runs/B_emd/{m}_r*.json + tauint_mc", "")
    cs = np.round(np.arange(0.3, 6.001, 0.01), 3)
    chis = np.array([sum(((md[m]["tau_int"] - tau_int_expected(curve, c * md[m]["tau"])[0]) / md[m]["etau_int"]) ** 2
                         for m in REACTIVE) for c in cs])
    ib = int(np.argmin(chis))
    ok = cs[chis <= chis[ib] + 1]
    out["c_fit"] = (float(cs[ib]), float(ok.min()), float(ok.max()), float(chis[ib]))
    TAB.add("tauint.c_fit", cs[ib], (ok.max() - ok.min()) / 2, "runs/B_emd/*.json + tauint_mc",
            f"tau = c tau_chem fitted to tau_int of B6.5-B10 through the estimator curve; "
            f"Delta chi2 = 1 [{ok.min():.2f}, {ok.max():.2f}]; chi2 {chis[ib]:.2f}/4")
    TAB.add("tauint.c_fit_chi2", chis[ib], None, "runs/B_emd/*.json + tauint_mc", "dof 4")
    nve_c = float(np.mean([md[m]["tau_nve"] / md[m]["tau"] for m in REACTIVE]))
    TAB.add("tauint.c_fit_relative_to_NVE", cs[ib] / nve_c, (ok.max() - ok.min()) / 2 / nve_c,
            "runs/B_emd/*.json + tauint_mc", f"c_fit / <tau_NVE/tau_chem> = c_fit / {nve_c:.3f}")
    TAB.add("tauint.chi2_at_nve", float(sum(out[m]["nve"][3] ** 2 for m in REACTIVE)), None,
            "runs/B_emd/*.json + tauint_mc", f"chi2 of the five tau_int against tau = tau_NVE (dof 5); "
            f"tau_NVE/tau_chem = {nve_c:.3f} on average")
    TAB.add("tauint.chi2_at_iso", float(sum(out[m]["iso"][3] ** 2 for m in REACTIVE)), None,
            "runs/B_emd/*.json + tauint_mc", "chi2 of the five tau_int against tau = tau_chem (dof 5)")
    return out


def zeta_analysis(tab: dict, s2: dict) -> dict:
    """zeta, zeta_full against tau_chem. Model: an exponential chemical part
    of the pressure-trace correlation, amplitude A (same for all members:
    same thermodynamics) and time tau = c x (tau_chem or tau_NVE), seen
    through each run's EH windows (eh_capture); zeta_0 = zeta(B20).
    (1) c = 1, A fitted to zeta_full, zeta predicted;
    (2) joint GLS fit of zeta_full and zeta with c free (grid scan), against
        the isothermal and the NVE baseline;
    (3) the measured tau_int(N_D) through the estimator's own bias."""
    md = zeta_member_data(tab)
    for m in REACTIVE:
        md[m]["tau_nve"] = s2["nve"][m]["nve"][0]
        md[m]["etau_nve"] = s2["nve"][m]["nve"][1]
        r = md[m]["tau_int"] / md[m]["tau_nve"]
        TAB.add(f"zeta.{m}.tau_int_over_tau_NVE", r,
                r * math.hypot(md[m]["etau_int"] / md[m]["tau_int"], md[m]["etau_nve"] / md[m]["tau_nve"]),
                f"results/christmas2026/runs/B_emd/{m}_r*.json", "measured tau_int(N_D) / NVE estimate")
    z0, ez0 = tab["B20"]["zeta"]
    out = {"members": md, "z0": z0, "ez0": ez0}
    A, eA, chi2, dof = fit_amplitude(tab, md, {m: md[m]["tau"] for m in REACTIVE}, joint=False)
    out.update(A=A, eA=eA)
    TAB.add("zeta.fit_c1.A", A, eA, "pooled/B_emd/*.json", "c = 1: zeta_full - zeta(B20) = A tau_chem F_full (GLS)")
    TAB.add("zeta.fit_c1.chi2_full", chi2, None, "pooled/B_emd/*.json", f"dof {dof}, p {chi2_sf(chi2, dof):.3g}")
    for m in REACTIVE:
        t = md[m]["tau"]
        TAB.add(f"zeta.fit_c1.{m}.F_full", capture(md[m], "full_lags", t), None,
                f"runs/B_emd/{m}_r*.json (zeta_full_lags)", "expected captured fraction, zeta_full window")
        TAB.add(f"zeta.fit_c1.{m}.F_short", capture(md[m], "short_lags", t), None,
                f"runs/B_emd/{m}_r*.json (eh_lags)", "expected captured fraction, main window")
    scans = {}
    for base, lab in (("tau", "iso"), ("tau_nve", "nve")):
        for corr in (True, False):
            sc = c_scan(tab, md, base, corr)
            tag = f"zeta.fit_joint_{lab}" + ("" if corr else "_diag")
            note = "GLS with replica correlation of (zeta_full, zeta) and shared z0 error" if corr else \
                "diagonal errors (correlations ignored)"
            TAB.add(f"{tag}.c", sc["c"], (sc["hi"] - sc["lo"]) / 2, "pooled/B_emd/*.json",
                    f"tau = c x {'tau_chem' if lab == 'iso' else 'tau_NVE'}; Delta chi2 = 1 interval "
                    f"[{sc['lo']:.2f}, {sc['hi']:.2f}]; {note}")
            TAB.add(f"{tag}.A", sc["A"], sc["eA"], "pooled/B_emd/*.json", "at the best c")
            TAB.add(f"{tag}.chi2", sc["chi2"], None, "pooled/B_emd/*.json",
                    f"dof {sc['dof']}, p {chi2_sf(sc['chi2'], sc['dof']):.3g} (approximate: 7-replica covariances)")
            TAB.add(f"{tag}.chi2_at_c1", sc["chi2_c1"], None, "pooled/B_emd/*.json",
                    f"joint chi2 at c = 1 (dof {sc['dof'] + 1}, p {chi2_sf(sc['chi2_c1'], sc['dof'] + 1):.3g})")
            scans[(lab, corr)] = sc
    sc = scans[("iso", True)]
    cb, Ab, eAb = sc["c"], sc["A"], sc["eA"]
    out.update(c=cb, c_lo=sc["lo"], c_hi=sc["hi"], Ab=Ab, eAb=eAb, chi2b=sc["chi2"], dofb=sc["dof"],
               nve=scans[("nve", True)])
    for m in REACTIVE:
        t = cb * md[m]["tau"]
        ff, fs = capture(md[m], "full_lags", t), capture(md[m], "short_lags", t)
        md[m].update(F_full=ff, F_short=fs, pred_full=z0 + Ab * t * ff, pred_short=z0 + Ab * t * fs)
        TAB.add(f"zeta.fit_joint.{m}.F_full", ff, None, "model", "captured fraction of the chemical part, zeta_full window")
        TAB.add(f"zeta.fit_joint.{m}.F_short", fs, None, "model", "captured fraction, main window")
        TAB.add(f"zeta.fit_joint.{m}.zeta_full_pred", z0 + Ab * t * ff, None, "model", "")
        TAB.add(f"zeta.fit_joint.{m}.zeta_pred", z0 + Ab * t * fs, None, "model", "")
        lo, hi = profile_range(sc, lambda A, c, m=m: A * c * md[m]["tau"])
        rel_tau = md[m]["etau"] / md[m]["tau"]
        half = math.hypot((hi - lo) / 2, Ab * t * rel_tau)
        md[m]["zchem"] = (Ab * t, half, lo, hi)
        TAB.add(f"zeta.fit_joint.{m}.zeta_chem_untruncated", Ab * t, half, "model",
                f"hypothesis: window-free A c tau_chem; error = half the Delta chi2 = 1 profile range "
                f"[{lo:.4g}, {hi:.4g}] in (A, c), with the tau_chem error in quadrature")
        ffn = capture(md[m], "full_lags", md[m]["tau_nve"])
        TAB.add(f"zeta.nve_c1.{m}.F_full", ffn, None, "model", "captured fraction if tau = tau_NVE")
    d, s, zsig = signif(tab["B20"]["zeta_full"][0], tab["B20"]["zeta_full"][1], z0, ez0)
    TAB.add("zeta.B20.full_minus_short", d, s, rel(pooled_path("B_emd", "B20")), f"significance {zsig:.2f}")
    out.update(ideal_A=ideal_amplitude(tab["B7"], rs_n=1024, v=51200.0))
    curve = tau_int_estimator_curve()
    out["curve"] = curve
    out["tauint"] = tau_int_tests(md, curve, cb)
    ct_, lo_, hi_, _ = out["tauint"]["c_fit"]
    d, e, z = signif(cb, (sc["hi"] - sc["lo"]) / 2, ct_, (hi_ - lo_) / 2)
    TAB.add("zeta_vs_tauint.c_difference", d, e, "zeta.fit_joint_iso.c - tauint.c_fit",
            f"significance {z:.2f} (half-widths of the Delta chi2 = 1 intervals as errors)")
    TAB.add("tauint.chi2_at_zeta_c", float(sum(out["tauint"][m]["fit"][3] ** 2 for m in REACTIVE)), None,
            "runs/B_emd/*.json + tauint_mc", f"chi2 of the five tau_int against tau = {cb:.2f} tau_chem (dof 5)")
    return out


def ideal_amplitude(tab_m: dict, rs_n: int, v: float) -> float:
    """Order-of-magnitude amplitude A = (d(PV)/dN_D)^2 Var(N_D) / (V T) of
    the chemical part of the trace correlation (hypothesis; ideal gas, NVE):
    forming a dimer removes one particle (-T) and releases -dU into the
    kinetic energy (C_V = (5N - 3)/2), so d(PV)/dN_D = -T + N_s (-dU)/C_V;
    Var(N_D) = 1/(1/N_D + 4/N_M + dU^2/(C_V T^2)) (mass action + energy
    conservation)."""
    T = tab_m["T"][0]
    nd = nd_of(tab_m["x_D"][0], rs_n)
    nm, ns = rs_n - 2 * nd, rs_n - nd
    du = FAM["B7"]["dU_vH_T1"]
    cv = (5 * rs_n - 3) / 2
    dpv = -T + ns * (-du) / cv
    var = 1 / (1 / nd + 4 / nm + du * du / (cv * T * T))
    a = dpv**2 * var / (v * T)
    TAB.add("zeta.ideal.dPV_dND", dpv, None, "estimate from B7 composition, family dU", "hypothesis (ideal gas)")
    TAB.add("zeta.ideal.Var_ND", var, None, "estimate", "hypothesis (ideal mass action + NVE)")
    TAB.add("zeta.ideal.A", a, None, "estimate", "hypothesis: compare zeta.fit_joint.A and zeta.fit_c1.A")
    return a


# ----------------------------------------------------------------------
# 4. size and density
# ----------------------------------------------------------------------

SIZE_Q = ["lambda_0", "lambda_eq", "lambda_R", "lambda_R_BB", "h_ED_over_dH_half", "D_12", "eta", "zeta", "zeta_full"]


def size_series() -> dict:
    """{member: {N: {q: (v, se)}}} for N = 256, 1024, 4096, plus fits in 1/L."""
    groups = {256: "B_emd_size256", 1024: "B_emd", 4096: "B_emd_size"}
    out = {}
    for m in ["B7", "B20"]:
        out[m] = {}
        for n, g in groups.items():
            p = pooled_path(g, m)
            d = json.loads(p.read_text())
            q = d["quantities"]
            ent = {k: (q[k]["value"], q[k]["se"]) for k in SIZE_Q}
            ds, eds, nr = self_diffusion(g, m)
            ent["D_self"] = (ds, eds)
            ent["replicas"] = d["replicas"]
            ent["L"] = (n / 0.02) ** (1 / 3)
            out[m][n] = ent
            for k in SIZE_Q:
                TAB.add(f"size.{m}.N{n}.{k}", q[k]["value"], q[k]["se"], rel(p), q[k]["src"])
            TAB.add(f"size.{m}.N{n}.D_self", ds, eds, f"results/christmas2026/runs/{g}/{m}_r*.json",
                    f"mean D_self_MSD, SE over {nr} replicas")
        for k in SIZE_Q + ["D_self"]:
            ns = [256, 1024, 4096]
            x = [1 / out[m][n]["L"] for n in ns]
            y = [out[m][n][k][0] for n in ns]
            e = [out[m][n][k][1] for n in ns]
            f = linfit(x, y, e)
            out[m].setdefault("fit", {})[k] = f
            TAB.add(f"size.{m}.{k}.slope_1overL", f["b"], f["se_b"], "pooled size groups",
                    f"weighted fit in 1/L (3 sizes); slope/se = {f['b'] / f['se_b']:.2f}; chi2 {f['chi2']:.2f}/1")
            TAB.add(f"size.{m}.{k}.intercept", f["a"], f["se_a"], "pooled size groups", "1/L -> 0")
            d, s, z = signif(out[m][256][k][0], out[m][256][k][1], out[m][1024][k][0], out[m][1024][k][1])
            TAB.add(f"size.{m}.{k}.N256_minus_N1024", d, s, "pooled size groups", f"significance {z:.2f}")
            d, s, z = signif(out[m][1024][k][0], out[m][1024][k][1], out[m][4096][k][0], out[m][4096][k][1])
            TAB.add(f"size.{m}.{k}.N1024_minus_N4096", d, s, "pooled size groups",
                    f"significance {z:.2f} (N = 4096 error from 2 replicas)")
    # Yeh-Hummer hydrodynamic correction of D_self with the measured eta
    for m in ["B7", "B20"]:
        eta = out[m][1024]["eta"][0]
        for n in (256, 1024, 4096):
            c = 2.837297 * out[m][n].get("T", 1.0) / (6 * math.pi * eta * out[m][n]["L"])
            TAB.add(f"size.{m}.N{n}.YehHummer_correction", c, None, "eta of B_emd",
                    "2.837 T/(6 pi eta L): expected D_self(inf) - D_self(L)")
        TAB.add(f"size.{m}.D_self.YehHummer_slope", -2.837297 / (6 * math.pi * eta), None, "eta of B_emd",
                "expected slope of D_self against 1/L (T = 1)")
    return out


def density_series() -> dict:
    """{member: {rho: {q: (v, se)}}} for rho = 0.01, 0.02, 0.03."""
    out = {}
    for m in ["B7", "B20"]:
        out[m] = {}
        for rho in (0.01, 0.02, 0.03):
            if rho == 0.02:
                g, grid, name = "B_emd", "", m
            else:
                g, grid, name = "B_emd_density", f"Density{rho}", f"{m}_Density{rho}"
            p = pooled_path(g, m, grid)
            d = json.loads(p.read_text())
            q = d["quantities"]
            ent = {k: (q[k]["value"], q[k]["se"]) for k in SIZE_Q + ["x_D", "K_bound"]}
            ds, eds, nr = self_diffusion(g, name)
            ent["D_self"] = (ds, eds)
            sk = [r["structure"] for _, r in runs(g, name)]
            k0 = sorted(sk[0], key=lambda s: float(s[2:-1]))[0]
            ent["S_kmin"] = (float(np.mean([s[k0][0] for s in sk])),
                             float(np.std([s[k0][0] for s in sk], ddof=1) / math.sqrt(len(sk))))
            out[m][rho] = ent
            for k in SIZE_Q + ["x_D"]:
                TAB.add(f"density.{m}.rho{rho}.{k}", q[k]["value"], q[k]["se"], rel(p), q[k]["src"])
            TAB.add(f"density.{m}.rho{rho}.D_self", ds, eds, f"results/christmas2026/runs/{g}/{name}_r*.json",
                    f"mean D_self_MSD, SE over {nr} replicas")
            TAB.add(f"density.{m}.rho{rho}.D12_times_rho", rho * q["D_12"]["value"], rho * q["D_12"]["se"],
                    rel(p), "kinetic theory: constant for a dilute gas")
            TAB.add(f"density.{m}.rho{rho}.D_self_times_rho", rho * ds, rho * eds,
                    f"results/christmas2026/runs/{g}/{name}_r*.json", "kinetic theory: constant for a dilute gas")
            xr = xd_replicas(g, name)
            ent["x_D_rep"] = xr[:2]
            TAB.add(f"density.{m}.rho{rho}.x_D_replicas", xr[0], xr[1], f"results/christmas2026/runs/{g}/{name}_r*.json",
                    "mean +- SE over replicas of N_D/(N - N_D)")
            TAB.add(f"density.{m}.rho{rho}.S_kmin", *ent["S_kmin"], f"results/christmas2026/runs/{g}/{name}_r*.json",
                    f"{k0} (smallest k) mean over replicas (homogeneity)")
        for k in ["lambda_0", "eta", "h_ED_over_dH_half"]:
            f = const_test([out[m][r][k][0] for r in (0.01, 0.02, 0.03)],
                           [out[m][r][k][1] for r in (0.01, 0.02, 0.03)])
            TAB.add(f"density.{m}.{k}.const_chi2", f["chi2"], None, "pooled density groups",
                    f"dof 2, p {f['p']:.3g}; mean {f['mean']:.4g} +- {f['se']:.2g}")
            out[m].setdefault("const", {})[k] = f
        f = const_test([r * out[m][r]["D_12"][0] for r in (0.01, 0.02, 0.03)],
                       [r * out[m][r]["D_12"][1] for r in (0.01, 0.02, 0.03)])
        TAB.add(f"density.{m}.D12_times_rho.const_chi2", f["chi2"], None, "pooled density groups",
                f"dof 2, p {f['p']:.3g}; mean {f['mean']:.4g} +- {f['se']:.2g}")
        out[m].setdefault("const", {})["D12rho"] = f
    for m in ["B7", "B20"]:
        a, b_ = out[m][0.01], out[m][0.02]
        d, e, z = signif(0.01 * a["D_self"][0], 0.01 * a["D_self"][1], 0.02 * b_["D_self"][0], 0.02 * b_["D_self"][1])
        TAB.add(f"density.{m}.rhoDself_0.01_minus_0.02", d, e, "runs/B_emd*/", f"significance {z:.2f}")
        eta = out[m][0.02]["eta"][0]
        yh = [rho * 2.837297 / (6 * math.pi * eta * (1024 / rho) ** (1 / 3)) for rho in (0.01, 0.02)]
        TAB.add(f"density.{m}.rhoDself_YehHummer_0.01_minus_0.02", yh[1] - yh[0], None, "eta of B_emd, L = (N/rho)^(1/3)",
                "expected (rho D_self) difference 0.01 - 0.02 from the finite-size correction alone "
                "(D(L) = D_inf - 2.837 T/(6 pi eta L))")
    x = [r for m in ("B7", "B20") for r in (0.01, 0.02, 0.03)]
    y = [out[m][r]["h_ED_over_dH_half"][0] for m in ("B7", "B20") for r in (0.01, 0.02, 0.03)]
    e = [out[m][r]["h_ED_over_dH_half"][1] for m in ("B7", "B20") for r in (0.01, 0.02, 0.03)]
    f = linfit(x, y, e)
    out["hfit"] = f
    TAB.add("hratio.vs_rho.intercept", f["a"], f["se_a"], "pooled B_emd + B_emd_density (B7, B20)",
            f"h_ED/(dH/2) extrapolated to rho = 0; (a - 1)/se = {(f['a'] - 1) / f['se_a']:.2f}")
    TAB.add("hratio.vs_rho.slope", f["b"], f["se_b"], "pooled B_emd + B_emd_density (B7, B20)",
            f"slope per unit rho; chi2 {f['chi2']:.2f}/{f['dof']}")
    return out


# ----------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------

def dw(m: str) -> float:
    return FAM[m]["dW"]


B20_POS = 12.0   # plotting position of B20 (dW = 20) behind an axis break


def xpos(m: str) -> float:
    """x position on the barrier axis (B20 moved closer, axis broken)."""
    return B20_POS if m == "B20" else dw(m)


def barrier_axis(ax) -> None:
    """Ticks at the members, labels 'B7 (7)', break marks before B20."""
    ax.set_xticks([xpos(m) for m in MEMBERS])
    ax.set_xticklabels([f"{m}" for m in MEMBERS], fontsize=8, rotation=45)
    ax.set_xlim(6.0, 12.6)
    ax.axvline(11.0, color="lightgray", lw=6, zorder=0)
    ax.text(11.0, 0.02, "axis\nbreak", transform=ax.get_xaxis_transform(), ha="center", fontsize=6,
            color="gray")
    ax.set_xlabel(r"barrier $\Delta W$ (reduced units); B20 has $\Delta W$ = 20")


def savefig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def fig_lambda(tab: dict) -> None:
    x = np.array([xpos(m) for m in MEMBERS])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    styles = [("lambda_eq", r"$\lambda_{eq}=L_{EE}/T^2$", "o", "C0"),
              ("lambda_0", r"$\lambda_0$ (frozen)", "s", "C1"),
              ("lambda_R", r"$\lambda_R=\lambda_{eq}-\lambda_0$", "^", "C2"),
              ("lambda_R_BB", r"$\lambda_R$(BB)$=(\Delta H/2)^2L_{DD}/T^2$", "v", "C3")]
    for i, (k, lab, mk, c) in enumerate(styles):
        a.errorbar(x + (i - 1.5) * 0.08, [tab[m][k][0] for m in MEMBERS], [tab[m][k][1] for m in MEMBERS],
                   fmt=mk, color=c, capsize=3, label=lab)
    a.set_ylabel(r"thermal conductivity (reduced units)")
    a.set_title("Green-Kubo conductivities, B_emd (T=1, rho=0.02, N=1024)", fontsize=9)
    a.set_ylim(0, 1.25)
    a.legend(fontsize=7.5, loc="lower left", ncol=2)
    h = [tab[m]["h_ED_over_dH_half"] for m in MEMBERS]
    b.errorbar(x, [v for v, _ in h], [e for _, e in h], fmt="o", color="k", capsize=3,
               label=r"$h_{ED}/(\Delta H/2)$, error from the jackknife only")
    hm = TAB.rows["hratio.all6.error_incl_dH"]
    b.axhspan(hm["value"] - hm["error"], hm["value"] + hm["error"], color="C0", alpha=0.2,
              label=f"weighted mean {hm['value']:.3f} $\\pm$ {hm['error']:.3f} (incl. error of $\\Delta H$)")
    b.axhline(1.0, color="gray", ls="--", lw=1, label="Butler-Brokaw ($h_{ED}=\\Delta H/2$)")
    b.set_ylabel(r"$h_{ED}/(\Delta H/2)$ (dimensionless)")
    b.set_ylim(0.9, 1.2)
    sec = b.secondary_yaxis("right", functions=(lambda r: np.sign(r) * r**2, lambda q: np.sqrt(np.abs(q))))
    sec.set_ylabel(r"$\lambda_R/\lambda_R$(BB) $= (h_{ED}/(\Delta H/2))^2$")
    b.set_title("energy per unit dimer flux against Butler-Brokaw", fontsize=9)
    b.legend(fontsize=7, loc="upper left")
    for ax in (a, b):
        barrier_axis(ax)
    savefig(fig, "transport_lambda_vs_barrier.png")


def fig_eta_d(tab: dict, dself: dict) -> None:
    x = np.array([xpos(m) for m in MEMBERS])
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    data = [("eta", r"shear viscosity $\eta$ (reduced units)", [tab[m]["eta"] for m in MEMBERS]),
            ("D_12", r"mutual diffusion $D_{12}$ (reduced units)", [tab[m]["D_12"] for m in MEMBERS]),
            ("D_self", r"self-diffusion $D_{self}$ (MSD) (reduced units)", [dself[m] for m in MEMBERS])]
    for ax, (k, lab, vals) in zip(axs, data):
        v = np.array([q[0] for q in vals]); e = np.array([q[1] for q in vals])
        ax.errorbar(x, v, e, fmt="o", capsize=3, color="C0")
        t = const_test(v, e)
        ax.axhline(t["mean"], color="gray", ls="--", lw=1,
                   label=f"weighted mean; $\\chi^2$={t['chi2']:.1f}/{t['dof']}")
        ax.set_ylabel(lab, fontsize=9)
        barrier_axis(ax)
        ax.set_xlabel(r"barrier $\Delta W$ (red. units); B20: 20", fontsize=9)
        ax.legend(fontsize=8)
    savefig(fig, "transport_eta_D_vs_barrier.png")


def fig_zeta(tab: dict, za: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.array([xpos(m) for m in MEMBERS])
    a.errorbar(x - 0.08, [tab[m]["zeta"][0] for m in MEMBERS], [tab[m]["zeta"][1] for m in MEMBERS],
               fmt="o", capsize=3, label=r"$\zeta$ (window $[t_1,t_2]\approx[55,165]$)")
    a.errorbar(x + 0.08, [tab[m]["zeta_full"][0] for m in MEMBERS], [tab[m]["zeta_full"][1] for m in MEMBERS],
               fmt="s", capsize=3, label=r"$\zeta_{full}$ (window up to $T_{run}/10=2000$)")
    a.set_yscale("log")
    a.set_ylabel(r"bulk viscosity (reduced units)")
    barrier_axis(a)
    a.legend(fontsize=7, loc="upper right")
    a.set_ylim(0.02, 8)
    a.set_title("bulk viscosity, B_emd", fontsize=9)
    # vs tau_chem
    tau = np.array([za["members"][m]["tau"] for m in REACTIVE])
    etau = np.array([za["members"][m]["etau"] for m in REACTIVE])
    b.errorbar(tau, [tab[m]["zeta"][0] for m in REACTIVE], [tab[m]["zeta"][1] for m in REACTIVE],
               xerr=etau, fmt="o", capsize=3, color="C0", label=r"$\zeta$ data")
    b.errorbar(tau, [tab[m]["zeta_full"][0] for m in REACTIVE], [tab[m]["zeta_full"][1] for m in REACTIVE],
               xerr=etau, fmt="s", capsize=3, color="C1", label=r"$\zeta_{full}$ data")
    tg = np.logspace(2, 4.6, 80)
    nv = za["nve"]
    i1 = int(np.argmin(abs(nv["cs"] - 1)))
    rnve = float(np.mean([za["members"][m]["tau_nve"] / za["members"][m]["tau"] for m in REACTIVE]))
    for c, A, ls, tag in ((1.0, za["A"], ":", "c=1, fit to $\\zeta_{full}$"),
                          (rnve, nv["scan"][i1][0], "-.", f"$\\tau=\\tau_{{NVE}}$ (c={rnve:.2f}), joint fit"),
                          (za["c"], za["Ab"], "-", f"c={za['c']:.2f}, joint fit")):
        b.plot(tg, [za["z0"] + A * c * t * eh_capture(c * t, 666.5, 2000.0, T_RUN) for t in tg], ls, color="C1",
               label=r"model $\zeta_{full}$, " + tag)
        b.plot(tg, [za["z0"] + A * c * t * eh_capture(c * t, 55.0, 165.0, T_RUN) for t in tg], ls, color="C0",
               label=r"model $\zeta$, " + tag)
    b.plot(tg, za["z0"] + za["Ab"] * za["c"] * tg, "--", color="k", lw=1,
           label=r"$\zeta_0 + A\,c\,\tau_{chem}$ (window-free)")
    b.axhline(za["z0"], color="gray", ls="--", lw=1, label=r"$\zeta_0$ = $\zeta$(B20)")
    for m, t in zip(REACTIVE, tau):
        b.annotate(m, (t, tab[m]["zeta_full"][0]), textcoords="offset points", xytext=(5, 6), fontsize=8)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_ylim(0.02, 100)
    b.set_xlabel(r"$\tau_{chem}=1/(k_d(1+4Kn_M))$ (reduced units)")
    b.set_ylabel("bulk viscosity (reduced units)")
    b.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    b.set_title("lines: exponential chemical part seen through the EH windows", fontsize=9)
    savefig(fig, "transport_zeta.png")


def fig_tau_int(za: dict) -> None:
    """Measured tau_int(N_D) against what the estimator returns for an
    exponential with tau = tau_chem, tau_NVE or c tau_chem."""
    md, ti, cv = za["members"], za["tauint"], za["curve"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    a.plot(cv["tau"], cv["mean"], "-o", color="k", ms=3, label="mean estimate (synthetic exponential series)")
    a.fill_between(cv["tau"], cv["mean"] - cv["sd"] / math.sqrt(7), cv["mean"] + cv["sd"] / math.sqrt(7),
                   color="gray", alpha=0.3, label=r"$\pm$ SD/$\sqrt{7}$ (mean of 7 runs)")
    a.plot(cv["tau"], cv["tau"], "--", color="gray", lw=1, label="unbiased estimator")
    a.axhline(T_RUN / 10, color="C3", ls=":", lw=1, label=r"$T_{run}/10$ = 2000")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"true relaxation time $\tau$ (reduced units)")
    a.set_ylabel(r"estimated $\tau_{int}$ (reduced units)")
    a.set_title(r"analyse.py $\tau_{int}$ estimator, $T_{run}$ = 20000", fontsize=9)
    a.legend(fontsize=7, loc="upper left")
    x = np.array([dw(m) for m in REACTIVE])
    b.errorbar(x, [md[m]["tau_int"] for m in REACTIVE], [md[m]["etau_int"] for m in REACTIVE], fmt="o", color="k",
               capsize=3, label=r"measured $\tau_{int}(N_D)$, B_emd (mean $\pm$ SE, 7 runs)")
    for k, (lab, mk, c) in {"iso": (r"expected if $\tau=\tau_{chem}$ (isothermal)", "s", "C0"),
                            "nve": (r"expected if $\tau=\tau_{NVE}$", "v", "C2"),
                            "fit": (rf"expected if $\tau$ = {za['c']:.2f} $\tau_{{chem}}$ (bulk-viscosity fit)", "D", "C1")}.items():
        b.errorbar(x + {"iso": -0.12, "nve": 0.12, "fit": 0.24}[k], [ti[m][k][1] for m in REACTIVE],
                   [ti[m][k][2] for m in REACTIVE], fmt=mk, color=c, mfc="none", capsize=3, label=lab)
    b.set_yscale("log")
    b.set_xticks(x)
    b.set_xticklabels(REACTIVE)
    b.set_xlabel(r"member (barrier $\Delta W$, reduced units)")
    b.set_ylabel(r"$\tau_{int}(N_D)$ (reduced units)")
    b.set_title("relaxation time of the dimer number through the same estimator", fontsize=9)
    b.legend(fontsize=7, loc="lower right")
    savefig(fig, "transport_tau_int.png")


def fig_size(sz: dict) -> None:
    keys = [("lambda_0", r"$\lambda_0$"), ("lambda_eq", r"$\lambda_{eq}$"), ("lambda_R", r"$\lambda_R$"),
            ("eta", r"$\eta$"), ("D_12", r"$D_{12}$"), ("D_self", r"$D_{self}$ (MSD)")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (k, lab) in zip(axs.flat, keys):
        for j, (m, c) in enumerate((("B7", "C0"), ("B20", "C3"))):
            ns = [256, 1024, 4096]
            x = np.array([1 / sz[m][n]["L"] for n in ns])
            ax.errorbar(x + (j - 0.5) * 0.0006, [sz[m][n][k][0] for n in ns], [sz[m][n][k][1] for n in ns],
                        fmt="o" if m == "B7" else "s", color=c, capsize=3, label=m)
        ax.set_xlabel(r"$1/L$ (reduced units$^{-1}$)")
        ax.set_ylabel(lab + " (reduced units)")
        ax.set_xlim(0, 0.047)
        ax.legend(fontsize=8)
    fig.suptitle("Size dependence: N = 256 (16 rep.), 1024 (7 rep.), 4096 (2 rep., error unreliable)", fontsize=10)
    savefig(fig, "transport_size.png")


def fig_density(den: dict) -> None:
    rhos = [0.01, 0.02, 0.03]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    a = axs[0]
    for j, (m, mk) in enumerate((("B7", "o"), ("B20", "s"))):
        dx = (j - 0.5) * 0.0006
        for k, c, lab in (("lambda_eq", "C0", r"$\lambda_{eq}$"), ("lambda_0", "C1", r"$\lambda_0$"),
                          ("lambda_R", "C2", r"$\lambda_R$"), ("lambda_R_BB", "C3", r"$\lambda_R$(BB)")):
            a.errorbar(np.array(rhos) + dx, [den[m][r][k][0] for r in rhos], [den[m][r][k][1] for r in rhos],
                       fmt=mk, color=c, capsize=3, mfc="none" if m == "B20" else c,
                       label=f"{lab} {m}")
    a.set_xlabel(r"density $\rho$ (reduced units)")
    a.set_ylabel("thermal conductivity (reduced units)")
    a.legend(fontsize=6, ncol=2)
    b = axs[1]
    for j, (m, mk) in enumerate((("B7", "o"), ("B20", "s"))):
        dx = (j - 0.5) * 0.0006
        b.errorbar(np.array(rhos) + dx, [r * den[m][r]["D_12"][0] for r in rhos],
                   [r * den[m][r]["D_12"][1] for r in rhos], fmt=mk, capsize=3, color="C0", label=rf"$\rho D_{{12}}$ {m}")
        b.errorbar(np.array(rhos) + dx, [r * den[m][r]["D_self"][0] for r in rhos],
                   [r * den[m][r]["D_self"][1] for r in rhos], fmt=mk, capsize=3, color="C4", label=rf"$\rho D_{{self}}$ {m}")
        b.errorbar(np.array(rhos) + dx, [den[m][r]["eta"][0] for r in rhos], [den[m][r]["eta"][1] for r in rhos],
                   fmt=mk, capsize=3, color="C5", label=rf"$\eta$ {m}")
    b.set_xlabel(r"density $\rho$ (reduced units)")
    b.set_ylabel(r"$\rho D$ and $\eta$ (reduced units)")
    b.legend(fontsize=7)
    c = axs[2]
    for j, (m, mk) in enumerate((("B7", "o"), ("B20", "s"))):
        dx = (j - 0.5) * 0.0006
        c.errorbar(np.array(rhos) + dx, [den[m][r]["h_ED_over_dH_half"][0] for r in rhos],
                   [den[m][r]["h_ED_over_dH_half"][1] for r in rhos], fmt=mk, capsize=3, label=m)
    c.axhline(1, color="gray", ls="--", lw=1)
    c.set_xlabel(r"density $\rho$ (reduced units)")
    c.set_ylabel(r"$h_{ED}/(\Delta H/2)$ (dimensionless)")
    c.legend(fontsize=8)
    for ax in axs:
        ax.set_xticks(rhos)
    savefig(fig, "transport_density.png")


def fig_gkeh(ge: dict) -> None:
    keys = ["lambda_eq", "lambda_0", "lambda_R", "D_12", "eta", "h_ED_over_dH_half"]
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, m in enumerate(MEMBERS):
        r = []; e = []
        for k in keys:
            g = ge[m][k]["gk"][0]
            d, ed = ge[m][k]["diff"]
            r.append(d / g); e.append(ed / abs(g))
        ax.errorbar(np.arange(len(keys)) + (j - 2.5) * 0.11, r, e, fmt="o", capsize=2, label=m)
    ax.axhline(0, color="gray", lw=1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([r"$\lambda_{eq}$", r"$\lambda_0$", r"$\lambda_R$", r"$D_{12}$", r"$\eta$",
                        r"$h_{ED}/(\Delta H/2)$"])
    ax.set_ylabel("(EH - GK) / GK (dimensionless)")
    ax.set_title("Einstein-Helfand against Green-Kubo, same window, jackknife over 7 replicas", fontsize=9)
    ax.legend(fontsize=8, ncol=6)
    savefig(fig, "transport_gk_vs_eh.png")


# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------

def gkeh_summary(ge: dict) -> None:
    """Per channel: number of members with EH < GK and the range of the
    relative difference (EH - GK)/GK with its largest significance."""
    for k in GKEH:
        rels = [ge[m][k]["diff"][0] / ge[m][k]["gk"][0] for m in MEMBERS]
        zs = [ge[m][k]["diff"][0] / ge[m][k]["diff"][1] for m in MEMBERS]
        low = sum(1 for m in MEMBERS if ge[m][k]["diff"][0] / ge[m][k]["gk"][0] < 0)
        TAB.add(f"GKEH.summary.{k}.n_EH_low", low, None, "runs/B_emd/*.json", "members (of 6) with EH < GK")
        TAB.add(f"GKEH.summary.{k}.rel_min", min(rels), None, "runs/B_emd/*.json", "(EH - GK)/GK, smallest")
        TAB.add(f"GKEH.summary.{k}.rel_max", max(rels), None, "runs/B_emd/*.json", "(EH - GK)/GK, largest")
        TAB.add(f"GKEH.summary.{k}.z_range", min(zs), max(zs), "runs/B_emd/*.json",
                "value = smallest, error field = largest (EH - GK)/se over the members")


def key_significances(ct: dict, bb: dict, ge: dict) -> None:
    """Gaussian and Student-t (6 dof, 7-replica jackknife) two-sided
    p-values of the single-member significances quoted in the text, and
    the share of the B20 lambda_R excess already in lambda_R(BB)."""
    items = {"GKEH_B7_eta": ge["B7"]["eta"]["diff"][0] / ge["B7"]["eta"]["diff"][1],
             "B20_minus_reactive_lambda_eq": ct["lambda_eq"]["B20_minus_reactive"][2],
             "B20_minus_reactive_lambda_R": ct["lambda_R"]["B20_minus_reactive"][2],
             "BB_B8": bb["B8"][2], "BB_B20": bb["B20"][2],
             "hratio_all6_dH_exact": TAB.rows["hratio.all6.significance_above_1"]["value"]}
    for k, z in items.items():
        TAB.add(f"signif.{k}.z", z, None, "this table", "")
        TAB.add(f"signif.{k}.p_gauss", gauss_two_sided(z), None, "this table", "two-sided Gaussian p")
        TAB.add(f"signif.{k}.p_t6", t6_two_sided(z), None, "this table",
                "two-sided Student-t p, 6 dof (conservative for 7-replica jackknife errors)")
    a = ct["lambda_R_BB"]["B20_minus_reactive"]
    b = ct["lambda_R"]["B20_minus_reactive"]
    TAB.add("B20_excess.BB_share", a[0] / b[0], None, "pooled/B_emd",
            f"(B20 - reactive) of lambda_R(BB) / of lambda_R = {a[0]:.4f} / {b[0]:.4f}")


def check_inputs() -> None:
    """The B_emd production length used by the capture model."""
    for p in (RES / "inputs" / "B_emd").glob("*.json"):
        t = json.loads(p.read_text())["Production"]["Time"]
        if abs(t - T_RUN) > 1e-6:
            raise SystemExit(f"{p}: Production.Time {t} != {T_RUN}")


def main() -> None:
    import os
    os.chdir(REPO)          # equilibrium_kinetics uses paths relative to the repository root
    check_inputs()
    tab = barrier_table()
    ct = constancy_tests(tab)
    bb = bb_excess(tab)
    h_summary()
    s2 = section2_numbers()
    h_reference(s2)
    xd_tests()
    vh = {}
    dself = {}
    for m in MEMBERS:
        ds = self_diffusion("B_emd", m)
        dself[m] = ds[:2]
        TAB.add(f"B_emd.{m}.D_self", ds[0], ds[1], f"results/christmas2026/runs/B_emd/{m}_r*.json",
                "mean D_self_MSD, SE over 7 replicas (no VACF channel)")
        TAB.add(f"B_emd.{m}.D_self_over_D12", ds[0] / tab[m]["D_12"][0],
                ds[0] / tab[m]["D_12"][0] * math.hypot(ds[1] / ds[0], tab[m]["D_12"][1] / tab[m]["D_12"][0]),
                "runs + pooled B_emd", "")
    t = const_test([dself[m][0] for m in MEMBERS], [dself[m][1] for m in MEMBERS])
    TAB.add("const.D_self.all6.mean", t["mean"], t["se"], "runs/B_emd/*.json", "")
    TAB.add("const.D_self.all6.chi2", t["chi2"], None, "runs/B_emd/*.json", f"dof {t['dof']}, p {t['p']:.3g}")
    ge = {m: gk_vs_eh(m, tab) for m in MEMBERS}
    zgk = np.array([p for m in MEMBERS for p in ge[m]["zeta_pairs"]])
    TAB.add("zeta.GK_trace.min", zgk[:, 1].min(), None, "runs/B_emd/*.json", "zeta_short_GK over 42 runs")
    TAB.add("zeta.GK_trace.max", zgk[:, 1].max(), None, "runs/B_emd/*.json", "zeta_short_GK over 42 runs")
    gkeh_summary(ge)
    key_significances(ct, bb, ge)
    za = zeta_analysis(tab, s2)
    sz = size_series()
    den = density_series()
    fig_lambda(tab)
    fig_eta_d(tab, dself)
    fig_zeta(tab, za)
    fig_tau_int(za)
    fig_size(sz)
    fig_density(den)
    fig_gkeh(ge)
    TAB.write()
    summary(tab, ct, bb, vh, dself, ge, za, sz, den)


def summary(tab, ct, bb, vh, dself, ge, za, sz, den) -> None:
    """Short printed overview (the report text quotes the JSON table)."""
    print("member  lambda_0  lambda_eq  lambda_R  BB  h/(dH/2)  D12  eta  zeta  zeta_full  D_self")
    for m in MEMBERS:
        q = tab[m]
        print(m, *(f"{q[k][0]:.4g}±{q[k][1]:.2g}" for k in
                   ("lambda_0", "lambda_eq", "lambda_R", "lambda_R_BB", "h_ED_over_dH_half", "D_12", "eta",
                    "zeta", "zeta_full")), f"{dself[m][0]:.3f}±{dself[m][1]:.3f}")
    for k, c in ct.items():
        print(f"const {k}: all chi2 {c['all']['chi2']:.2f}/{c['all']['dof']} p {c['all']['p']:.3g}; "
              f"reactive chi2 {c['reactive']['chi2']:.2f}/{c['reactive']['dof']} p {c['reactive']['p']:.3g}; "
              f"B20-reactive {c['B20_minus_reactive'][0]:.4g}±{c['B20_minus_reactive'][1]:.2g} "
              f"({c['B20_minus_reactive'][2]:.2f} sigma); mean {c['all']['mean']:.4g}±{c['all']['se']:.2g}")
    for m, (d, e, z, zh) in bb.items():
        print(f"BB {m}: lambda_R - BB = {d:.4f} ± {e:.4f} ({z:.2f}); (h-1)/se {zh:.2f}")
    for m in MEMBERS:
        print(m, "EH-GK:", ", ".join(f"{k} {ge[m][k]['diff'][0]:.3g}±{ge[m][k]['diff'][1]:.2g}" for k in GKEH))
    for k, r in TAB.rows.items():
        if k.startswith(("zeta.", "GKrate.", "hratio.", "const.lambda_R_BB")):
            print(k, r["value"], r["error"], r["note"])
    for m in sz:
        for k, f in sz[m]["fit"].items():
            print(f"size {m} {k}: slope {f['b']:.3g}±{f['se_b']:.2g} ({f['b'] / f['se_b']:.2f}) chi2 {f['chi2']:.2f} "
                  f"intercept {f['a']:.4g}±{f['se_a']:.2g}; "
                  + " ".join(f"N{n}={sz[m][n][k][0]:.4g}±{sz[m][n][k][1]:.2g}" for n in (256, 1024, 4096)))
    for m in ("B7", "B20"):
        for r in (0.01, 0.02, 0.03):
            print(f"dens {m} {r}:", " ".join(f"{k}={den[m][r][k][0]:.4g}±{den[m][r][k][1]:.2g}"
                                            for k in ("lambda_0", "lambda_eq", "lambda_R", "lambda_R_BB",
                                                      "h_ED_over_dH_half", "D_12", "eta", "D_self", "zeta",
                                                      "zeta_full", "x_D", "S_kmin")))
        print("  const", {k: (round(v["chi2"], 2), round(v["p"], 3)) for k, v in den[m]["const"].items()})
    print(f"wrote {rel(OUT)} ({len(TAB.rows)} numbers) and figures in {rel(FIG)}")


if __name__ == "__main__":
    main()
