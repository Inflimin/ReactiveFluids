#!/usr/bin/env python3
"""Run health and validity checks of the DelftBlue campaign christmas2026.

    python3 tools/report/health.py          (from the repository root)

Reads only results/christmas2026/ (and data/family_geometry.json,
data/finite_density_K.json for family constants) and computes:

* inventory: runs per group, finished, steps against Time/Dt
  (summaries/<g>/<run>.json, inputs/<g>/<run>.json);
* temperature: analyse.py T_meas against the nominal T per cell
  (runs/<g>/<run>.json), and the NVE identity
  T = 2 (E_target - <U>) / (5N - 3) (summaries); the NVE replica spread of T
  against the per-run SE and 2 SD(E_target)/(5N - 3) (runs, summaries);
* NVE energy restores, mean |f - 1|, max |P|, bond and rotor-norm errors,
  bonding conflicts, HEX energy added against 2 F A t (summaries, inputs);
* speed: us_per_molecule_step_production by group and N against the 0.09 us
  cost model, core-hours used from wall_seconds (summaries, packing.json);
* equilibration: ND_bound_drift (last - first quarter) per run and cell,
  inserted dimers against the measured mean (runs, inputs);
* homogeneity: S(k_min) from the analyse.py structure section (whole run,
  first half, second half), against the ideal mixture of monomers and
  dimers and the second-virial estimate (runs, data/family_geometry.json);
* every FLAG and WARNING line of runs/*/*.txt and hex/*/*.txt by kind, and
  zero or missing errors in pooled/*/*.json;
* V_rotor against V_rattle (pooled/V_rotor, pooled/V_rattle, runs, summaries,
  MC reference with its seed SE from data/finite_density_K.json) and V_dt
  against B_emd B7 (pooled/V_dt, pooled/B_emd), with the implied bias at the
  production dt, (4/3)(1 - ratio), if the error goes as dt^2.

Writes figures to docs/figures/christmas2026/ and every quoted number to
results/christmas2026_report/01_health.json. Errors over replicas are
standard errors of the mean (SD / sqrt(n)) unless the pooled jackknife
error of tools/aggregate.py is used (stated in each entry's source).
"""

from __future__ import annotations

import collections
import glob
import heapq
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results" / "christmas2026"
FIG = REPO / "docs" / "figures" / "christmas2026"
OUT = REPO / "results" / "christmas2026_report" / "01_health.json"
US_MODEL = 0.09
RESTORE_EVERY = 100.0   # default Production.RestoreEvery (docs/INPUT_OUTPUT.md)

TABLE: list[dict] = []


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def put(key: str, value, error=None, source: str = "", note: str = "") -> None:
    """Record one quoted number in the machine-readable table."""
    def clean(x):
        if x is None:
            return None
        if isinstance(x, (int, np.integer)):
            return int(x)
        x = float(x)
        return x if math.isfinite(x) else None
    TABLE.append({"id": key, "value": clean(value), "error": clean(error),
                  "source": source, "note": note})


def mean_se(x) -> tuple[float, float]:
    """Mean and standard error of the mean over replicas (nan if n < 2)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def signif(a: float, ea: float, b: float, eb: float) -> float:
    """(a - b) / sqrt(ea^2 + eb^2)."""
    e = math.hypot(ea, eb)
    return (a - b) / e if e > 0 else float("nan")


def cell_of(label: str) -> str:
    """'B_emd B7_r3 (dW 7.0)' -> 'B7'; 'A_thermo B7_Temperature0.9_r0 ...' -> 'B7_Temperature0.9'."""
    return label.split()[1].rsplit("_r", 1)[0]


def load_json(path: Path):
    return json.loads(path.read_text())


# ----------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------

def load_runs() -> list[dict]:
    """One record per run: input, summary, analyse result, txt lines."""
    runs = []
    for spath in sorted(RES.glob("summaries/*/*.json")):
        group, name = spath.parent.name, spath.stem
        summ = load_json(spath)
        inp = load_json(RES / "inputs" / group / f"{name}.json")
        ana = load_json(RES / "runs" / group / f"{name}.json")[0]
        txt = (RES / "runs" / group / f"{name}.txt").read_text().splitlines()
        ens = inp["Production"]["Ensemble"]
        runs.append({"group": group, "name": name, "cell": cell_of(summ["label"]),
                     "member": ana.get("member", cell_of(summ["label"]).split("_")[0]),
                     "inp": inp, "summ": summ, "ana": ana, "txt": txt,
                     "N": int(inp["N"]), "rho": float(inp["Density"]),
                     "T_nom": float(inp["Temperature"]),
                     "ensemble": ens if isinstance(ens, str) else "Csvr",
                     "hex": "Hex" in inp})
    return runs


def cells(runs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Runs grouped by (group, cell), in a stable order."""
    out: dict = collections.OrderedDict()
    for r in runs:
        out.setdefault((r["group"], r["cell"]), []).append(r)
    return out


# ----------------------------------------------------------------------
# 1. inventory, conservation, integrator health
# ----------------------------------------------------------------------

def inventory(runs: list[dict]) -> dict:
    by_group = collections.Counter(r["group"] for r in runs)
    finished = sum(bool(r["summ"]["finished"]) for r in runs)
    steps_ok = sum(abs(r["summ"]["steps"] - r["inp"]["Production"]["Time"] / r["inp"]["Dt"]) < 0.5
                   for r in runs)
    gits = collections.Counter(r["summ"]["git"] for r in runs)
    camp = load_json(RES / "campaign.json")
    put("runs_total", len(runs), source="summaries/*/*.json")
    put("runs_finished", finished, source="summaries/*/*.json: finished")
    put("runs_steps_equal_Time_over_Dt", steps_ok, source="summaries: steps; inputs: Production.Time/Dt")
    for g, n in sorted(by_group.items()):
        put(f"runs_in_{g}", n, source=f"summaries/{g}/")
    return {"by_group": dict(sorted(by_group.items())), "finished": finished, "steps_ok": steps_ok,
            "gits": dict(gits), "camp_git": camp["git"], "camp_dirty": camp["dirty"]}


def conservation(runs: list[dict]) -> dict:
    """Energy restores, restore factor, momentum, constraints, conflicts, HEX energy."""
    res: dict = {}
    nve = [r for r in runs if r["ensemble"] == "Nve"]
    csvr = [r for r in runs if r["ensemble"] == "Csvr"]
    exp_ok = sum(r["summ"]["energy_restores"] == round(r["inp"]["Production"]["Time"] / RESTORE_EVERY)
                 for r in nve)
    res["nve"], res["csvr"] = len(nve), len(csvr)
    res["restores_as_expected"] = exp_ok
    res["csvr_restores_zero"] = sum(r["summ"]["energy_restores"] == 0 for r in csvr)
    put("nve_runs", len(nve), source="inputs: Production.Ensemble")
    put("nve_restores_equal_Time_over_100", exp_ok, source="summaries: energy_restores")
    # restore factor per group, and the implied energy error per molecule 2|f-1| K/N
    rows = []
    for g in sorted({r["group"] for r in nve}):
        rr = [r for r in nve if r["group"] == g]
        f = np.array([r["summ"]["mean_abs_restore_factor_minus_1"] for r in rr])
        de = np.array([2 * r["summ"]["mean_abs_restore_factor_minus_1"]
                       * (5 * r["N"] - 3) / 2 * r["summ"]["temperature"] / r["N"] for r in rr])
        m, se = mean_se(f)
        rows.append((g, len(rr), m, se, f.max(), float(de.mean())))
        put(f"restore_f_minus_1_mean_{g}", m, se, f"summaries/{g}/*.json: mean_abs_restore_factor_minus_1",
            "mean over runs, SE over runs")
        put(f"restore_energy_per_molecule_{g}", float(de.mean()), None,
            f"summaries/{g}/*.json", "2|f-1| (5N-3)T/(2N): energy error per molecule corrected per restore")
    res["restore_rows"] = rows
    # NVE identity T = 2 (E_target - <U>) / (5N - 3)
    dev = []
    for r in nve:
        s = r["summ"]
        t_id = 2 * (s["preparation"]["energy_target"] - r["N"] * s["potential_per_molecule"]) / (5 * r["N"] - 3)
        dev.append(abs(s["temperature"] - t_id))
    tgt = max(abs(r["summ"]["preparation"]["equilibration"]["energy_target"]
                  - r["summ"]["preparation"]["energy_target"]) for r in nve)
    res["T_identity_maxdev"], res["target_maxdev"] = max(dev), tgt
    put("nve_T_identity_max_abs_dev", max(dev), None, "summaries: temperature, potential_per_molecule, "
        "preparation.energy_target", "max |T - 2(E_target - N<u>)/(5N-3)| over NVE runs")
    put("nve_energy_target_change_over_equilibration_max", tgt, None,
        "summaries: preparation.energy_target, preparation.equilibration.energy_target")
    # momentum and constraints
    pmax = max(r["summ"]["max_abs_momentum"] for r in runs)
    res["pmax"] = pmax
    put("max_abs_momentum_all_runs", pmax, None, "summaries: max_abs_momentum")
    for integ in ("Rattle", "Rotor"):
        rr = [r for r in runs if r["inp"]["Integrator"] == integ]
        b = max(r["summ"]["max_bond_error"] for r in rr)
        u = max(r["summ"]["max_rotor_norm_error"] for r in rr)
        res[f"bond_{integ}"], res[f"norm_{integ}"], res[f"n_{integ}"] = b, u, len(rr)
        put(f"max_bond_error_{integ}", b, None, "summaries: max_bond_error")
        put(f"max_rotor_norm_error_{integ}", u, None, "summaries: max_rotor_norm_error")
    res["conflicts"] = sum(r["summ"]["conflicts"] for r in runs)
    put("bonding_conflicts_total", res["conflicts"], None, "summaries: conflicts")
    # HEX energy added = 2 F A t
    ratios = []
    for r in runs:
        if not r["hex"]:
            continue
        inp, s = r["inp"], r["summ"]
        bx, by, bz = inp["BoxShape"]
        v = s["volume"]
        edge = (v / (bx * by * bz)) ** (1 / 3)
        area = bx * by * edge ** 2
        ratios.append(s["hex_energy_added"] / (2 * inp["Hex"]["Flux"] * area * s["time"]))
    res["hex_ratio"] = (min(ratios), max(ratios), len(ratios))
    put("hex_energy_added_over_2FAt_min", min(ratios), None, "summaries: hex_energy_added; inputs: Hex.Flux, BoxShape")
    put("hex_energy_added_over_2FAt_max", max(ratios), None, "summaries: hex_energy_added; inputs: Hex.Flux, BoxShape")
    return res


# ----------------------------------------------------------------------
# 2. temperature
# ----------------------------------------------------------------------

def temperature(cl: dict) -> list[tuple]:
    """Per cell: T_meas mean +- SE over replicas, SD over replicas, (T - T_nom)/SE."""
    rows = []
    for (g, c), rr in cl.items():
        t = [r["ana"]["T_measured"]["value"] for r in rr]
        m, se = mean_se(t)
        sd = float(np.std(t, ddof=1)) if len(t) > 1 else float("nan")
        z = (m - rr[0]["T_nom"]) / se if se > 0 else float("nan")
        rows.append((g, c, rr[0]["ensemble"], len(rr), rr[0]["T_nom"], m, se, sd, z))
        put(f"T_meas_{g}_{c}", m, se, f"runs/{g}/{c}_r*.json: T_measured", f"SD over replicas {sd:.4g}")
    return rows


def t_vs_nd(runs: list[dict]) -> tuple[float, float, int, float]:
    """Slope of T_meas against <N_D,geom> over the reactive B_emd and V_dt runs
    (N = 1024, rho = 0.02, NVE), and the slope expected at fixed total energy
    if only the composition moved: T = 2 (E - U) / (5N - 3) and one more dimer
    lowers U by |dU_vH|, so +2 |dU_vH| / (5N - 3). Not a discriminating test:
    van 't Hoff (a hotter replica holds fewer dimers) gives the opposite sign,
    and the two roughly cancel (see the section text)."""
    rr = [r for r in runs if r["group"] in ("B_emd", "V_dt") and r["member"] != "B20"]
    x = np.array([r["ana"]["statics"]["ND_geom"]["value"] for r in rr])
    y = np.array([r["ana"]["T_measured"]["value"] for r in rr])
    p, cov = np.polyfit(x, y, 1, cov=True)
    du = abs(family()["B7"]["dU_vH_T1"])
    exp = 2 * du / (5 * 1024 - 3)
    put("T_vs_ND_slope_Bemd_Vdt", p[0], math.sqrt(cov[0, 0]), "runs/B_emd/*.json, runs/V_dt/*.json "
        "(reactive members): T_measured vs statics.ND_geom", "least-squares slope, error from the fit; "
        "not used as evidence (opposing effects cancel)")
    put("T_vs_ND_slope_expected_fixed_E", exp, None, "data/family_geometry.json B7 dU_vH_T1",
        "+2|dU|/(5N-3), N = 1024: forming a dimer at fixed E heats the system")
    return float(p[0]), float(math.sqrt(cov[0, 0])), len(rr), exp


def t_scatter(cl: dict) -> list[tuple]:
    """NVE cells (no HEX, n > 2): SD of T_meas over replicas, rms of the per-run
    SE of T_meas, the quadrature remainder sqrt(SD^2 - rmsSE^2), the spread
    2 SD(E_target) / (5N - 3) of the energy set at the reset, and corr(E_target, T).
    E_target = (5N - 3)/2 T + U(t0) (src/run.rs), so in a frozen (B20) run the
    replica T spread is the spread of U(t0)."""
    rows = []
    for (g, c), rr in cl.items():
        if rr[0]["ensemble"] != "Nve" or rr[0]["hex"] or len(rr) < 3:
            continue
        n = rr[0]["N"]
        t = np.array([r["ana"]["T_measured"]["value"] for r in rr])
        se = np.array([r["ana"]["T_measured"]["se"] for r in rr])
        et = np.array([r["summ"]["preparation"]["energy_target"] for r in rr])
        sd, rms = float(t.std(ddof=1)), float(np.sqrt(np.mean(se ** 2)))
        rem = math.sqrt(max(sd ** 2 - rms ** 2, 0.0))
        sde = float(2 * et.std(ddof=1) / (5 * n - 3))
        corr = float(np.corrcoef(et, t)[0, 1])
        rows.append((g, c, len(rr), sd, rms, rem, sde, corr))
        src = f"runs/{g}/{c}_r*.json: T_measured; summaries/{g}/{c}_r*.json: preparation.energy_target"
        put(f"T_replica_SD_{g}_{c}", sd, None, src, "SD of T_meas over replicas")
        put(f"T_per_run_rmsSE_{g}_{c}", rms, None, src, "rms of the per-run analyse.py SE of T_meas")
        put(f"T_replica_SD_remainder_{g}_{c}", rem, None, src, "sqrt(max(SD^2 - rmsSE^2, 0))")
        put(f"T_from_Etarget_spread_{g}_{c}", sde, None, src, "2 SD(E_target)/(5N - 3)")
        put(f"corr_Etarget_T_{g}_{c}", corr, None, src, "Pearson correlation over replicas")
    react = [r for (g, c), rr in cl.items() if g == "B_emd" and c != "B20" for r in rr]
    t = np.array([r["ana"]["T_measured"]["value"] for r in react])
    dev = np.concatenate([[r["ana"]["T_measured"]["value"] for r in rr]
                          - np.mean([r["ana"]["T_measured"]["value"] for r in rr])
                          for (g, c), rr in cl.items() if g == "B_emd" and c != "B20"])
    sd = float(np.sqrt(np.sum(dev ** 2) / (len(dev) - 5)))
    rms = float(np.sqrt(np.mean([r["ana"]["T_measured"]["se"] ** 2 for r in react])))
    rem = math.sqrt(max(sd ** 2 - rms ** 2, 0.0))
    rows.append(("B_emd", "B6.5-B10 pooled", len(t), sd, rms, rem, float("nan"), float("nan")))
    src = "runs/B_emd/B{6.5,7,8,9,10}_r*.json: T_measured"
    put("T_replica_SD_B_emd_reactive_pooled", sd, None, src, "within-member SD, pooled over 5 members (30 dof)")
    put("T_per_run_rmsSE_B_emd_reactive_pooled", rms, None, src)
    put("T_replica_SD_remainder_B_emd_reactive_pooled", rem, None, src, "sqrt(SD^2 - rmsSE^2)")
    return rows


# ----------------------------------------------------------------------
# 3. speed and core-hours
# ----------------------------------------------------------------------

def predicted_hours(inp: dict, us: float) -> float:
    """hpc/costmodel.run_hours, reimplemented: N x (prep + equil + prod steps) x us."""
    prep, prod = inp["Preparation"], inp["Production"]
    steps = (prep["LangevinTime"] / prep.get("Dt", inp["Dt"])
             + (prod.get("EquilibrationTime", 0.0) + prod["Time"]) / inp["Dt"])
    return inp["N"] * steps * us * 1e-6 / 3600


def makespan(hours: list[float], cores: int) -> float:
    """List scheduling of `hours` in order on `cores` cores (run_tasks.sh queue)."""
    free = [0.0] * cores
    for h in hours:
        heapq.heapreplace(free, free[0] + h)
    return max(free)


def speed(runs: list[dict], cl: dict) -> dict:
    res: dict = {"rows": []}
    for g in sorted({r["group"] for r in runs}):
        rr = [r for r in runs if r["group"] == g]
        u = np.array([r["summ"]["us_per_molecule_step_production"] for r in rr])
        m, se = mean_se(u)
        sd = float(u.std(ddof=1)) if len(u) > 1 else float("nan")
        res["rows"].append((g, sorted({r["N"] for r in rr}), rr[0]["ensemble"], len(rr), m, sd, u.min(), u.max()))
        put(f"us_prod_{g}", m, se, f"summaries/{g}/*.json: us_per_molecule_step_production",
            f"mean +- SE over runs; SD {sd:.3g}, range {u.min():.4f}-{u.max():.4f}")
    allu = np.array([r["summ"]["us_per_molecule_step_production"] for r in runs])
    res["all_median"] = float(np.median(allu))
    put("us_prod_median_all", res["all_median"], None, "summaries: us_per_molecule_step_production")
    # A_thermo at T = 0.9 apart (clustering slows the force loop)
    wall = np.array([r["summ"]["wall_seconds"] for r in runs]) / 3600
    pred = np.array([predicted_hours(r["inp"], US_MODEL) for r in runs])
    res["core_h_used"], res["core_h_pred"] = float(wall.sum()), float(pred.sum())
    put("core_hours_used_sum_wall_seconds", wall.sum(), None, "summaries: wall_seconds / 3600, summed")
    put("core_hours_predicted_0.09us", pred.sum(), None, "inputs (N, steps) x 0.09 us, hpc/costmodel formula")
    res["ratio_used_pred"] = float(wall.sum() / pred.sum())
    pk = load_json(RES / "packing.json")
    res["packing"] = pk
    put("packing_work_core_h", pk["work_core_h"], None, "packing.json: work_core_h")
    put("packing_charged_core_h", pk["charged_core_h"], None, "packing.json: charged_core_h")
    # element wall time: replay the LPT order (longest predicted first) with measured hours
    elems = collections.defaultdict(list)
    for r, w, p in zip(runs, wall, pred):
        elems[r["summ"]["slurm_array_task_id"]].append((p, w))
    est = {}
    for k, lst in sorted(elems.items()):
        lst.sort(key=lambda t: -t[0])
        est[k] = (len(lst), makespan([w for _, w in lst], pk["cores"]), sum(w for _, w in lst), max(w for _, w in lst))
        put(f"element_{k}_wall_h_estimate", est[k][1], None, "summaries: wall_seconds, slurm_array_task_id",
            "makespan of the measured run times on 16 cores, longest-predicted first (estimate)")
    res["elements"] = est
    charged = sum(v[1] for v in est.values()) * pk["cores"]
    lower = sum(max(v[2] / pk["cores"], v[3]) for v in est.values()) * pk["cores"]
    res["charged_est"], res["charged_lower"] = charged, lower
    put("charged_core_h_estimate", charged, None, "element wall-time estimates x 16 cores", "estimate")
    put("charged_core_h_lower_bound", lower, None, "summaries: wall_seconds, slurm_array_task_id",
        "16 x sum over elements of max(sum of run hours / 16, longest run)")
    # per group: used against predicted
    res["group_hours"] = []
    for g in sorted({r["group"] for r in runs}):
        idx = [i for i, r in enumerate(runs) if r["group"] == g]
        u, q = float(wall[idx].sum()), float(pred[idx].sum())
        res["group_hours"].append((g, u, q, u / q, float(wall[idx].max())))
        put(f"core_h_used_{g}", u, None, f"summaries/{g}/*.json: wall_seconds", f"predicted at 0.09 us: {q:.1f}")
    jobs = collections.defaultdict(set)
    for r in runs:
        jobs[r["summ"]["slurm_array_task_id"]].add(r["summ"]["slurm_job_id"])
    res["jobs"] = {k: sorted(v) for k, v in jobs.items()}
    # speed vs N for the plot: by (N, kind)
    pts = collections.defaultdict(list)
    for r in runs:
        pts[(speed_kind(r), r["N"])].append(r["summ"]["us_per_molecule_step_production"])
    res["pts"] = pts
    return res


SPEED_KINDS = {  # label: (colour, marker, x offset factor)
    "EMD NVE, rho 0.01": ("#9ecae1", "o", 0.94),
    "EMD NVE, rho 0.02": ("#1f77b4", "o", 1.00),
    "EMD NVE, rho 0.03": ("#08306b", "o", 1.06),
    "CSVR (A_thermo), T = 0.95-1.1": ("#ff7f0e", "s", 1.12),
    "CSVR (A_thermo), T = 0.9": ("#d62728", "s", 1.18),
    "CSVR rotor, rho 0.03": ("#9467bd", "^", 0.94),
    "CSVR RATTLE, rho 0.03": ("#8c564b", "v", 1.06),
    "HEX (NVE), rho 0.02": ("#2ca02c", "D", 1.00),
}


def speed_kind(r: dict) -> str:
    """Plot category of a run: thermostat, integrator, density, T = 0.9."""
    if r["hex"]:
        return "HEX (NVE), rho 0.02"
    if r["ensemble"] == "Csvr":
        if r["group"] in ("V_rotor", "V_rattle"):
            return f"CSVR {'rotor' if r['group'] == 'V_rotor' else 'RATTLE'}, rho 0.03"
        return "CSVR (A_thermo), T = 0.9" if r["T_nom"] < 0.925 else "CSVR (A_thermo), T = 0.95-1.1"
    return f"EMD NVE, rho {r['rho']:.2f}"


def fig_speed(sp: dict) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    done = set()
    for (kind, n), u in sorted(sp["pts"].items(), key=lambda t: list(SPEED_KINDS).index(t[0][0])):
        col, mk, off = SPEED_KINDS[kind]
        u = np.array(u)
        sd = u.std(ddof=1) if len(u) > 1 else 0.0
        ax.errorbar(n * off, u.mean(), yerr=sd, fmt=mk, color=col, capsize=3, ms=5,
                    label=None if kind in done else kind)
        done.add(kind)
    ax.axhline(US_MODEL, color="k", ls="--", lw=1, label="cost model 0.09 us")
    ax.set_xscale("log")
    ax.set_xticks([256, 346, 691, 1024, 1382, 2765, 4096])
    ax.set_xticklabels(["256", "346", "691", "1024", "1382", "2765", "4096"], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("number of molecules N (points shifted slightly sideways for legibility)")
    ax.set_ylabel("production cost (microseconds per molecule-step)")
    ax.set_title("Measured speed on DelftBlue (mean +- SD over runs)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    name = "health_speed_vs_N.png"
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    return name


# ----------------------------------------------------------------------
# 4. equilibration (composition drift)
# ----------------------------------------------------------------------

def equilibration(cl: dict) -> dict:
    rows, zs = [], collections.defaultdict(list)
    n3 = 0
    outside, pos3, ratios = [], 0, collections.defaultdict(list)
    nd_ratio, cell_ratio = {}, {}
    for (g, c), rr in cl.items():
        d = [r["ana"]["statics"]["ND_bound_drift"]["value"] for r in rr]
        ses = [r["ana"]["statics"]["ND_bound_drift"]["se"] for r in rr]
        if len(rr) > 2 and all(ses) and "Temperature0.9" not in c:
            ratios[g].append(float(np.std(d, ddof=1) / np.sqrt(np.mean(np.square(ses)))))
            ndv = [r["ana"]["statics"]["ND_geom"]["value"] for r in rr]
            nds = [r["ana"]["statics"]["ND_geom"]["se"] for r in rr]
            nd_ratio[(g, c)] = float(np.std(ndv, ddof=1) / np.sqrt(np.mean(np.square(nds))))
            cell_ratio[(g, c)] = ratios[g][-1]
        for r in rr:
            dd = r["ana"]["statics"]["ND_bound_drift"]
            z = dd["value"] / dd["se"] if dd["se"] else float("nan")
            zs[g].append((z, r["T_nom"]))
            n3 += bool(np.isfinite(z) and abs(z) > 3)
            pos3 += bool(np.isfinite(z) and z > 3)
            if np.isfinite(z) and abs(z) > 8:
                outside.append((f"{g}/{r['name']}", z))
        dm, dse = mean_se(d)
        nd = [r["ana"]["statics"]["ND_geom"]["value"] for r in rr]
        ndm, ndse = mean_se(nd)
        ins = rr[0]["inp"]["Dimers"]
        start = np.mean([r["summ"]["preparation"]["equilibration"]["geometric"] for r in rr])
        zd = dm / dse if dse > 0 else float("nan")
        zi = (ndm - ins) / ndse if ndse > 0 else float("nan")
        rows.append((g, c, len(rr), ins, start, ndm, ndse, zi, dm, dse, zd))
        put(f"ND_drift_{g}_{c}", dm, dse, f"runs/{g}/{c}_r*.json: statics.ND_bound_drift",
            "mean of (last - first quarter) over replicas, SE over replicas")
        put(f"ND_geom_mean_{g}_{c}", ndm, ndse, f"runs/{g}/{c}_r*.json: statics.ND_geom",
            f"inserted {ins}; (mean - inserted)/SE = {zi:.2f}")
    put("runs_with_abs_drift_z_gt_3", n3, None, "runs/*/*.json: statics.ND_bound_drift value/se")
    put("runs_with_drift_z_gt_plus3", pos3, None, "runs/*/*.json: statics.ND_bound_drift value/se")
    nz = sum(np.isfinite(z) for v in zs.values() for z, _ in v)
    put("runs_with_finite_drift_z", nz, None, "runs/*/*.json (B20 runs have se = 0)")
    for g, v in ratios.items():
        put(f"drift_SD_over_SE_median_{g}", float(np.median(v)), None, f"runs/{g}/*.json: ND_bound_drift",
            "median over cells (n > 2, T = 0.9 excluded) of SD(drift over replicas) / rms(per-run SE); 1 if the SEs are right")
    for (g, c), v in cell_ratio.items():
        put(f"drift_SD_over_SE_{g}_{c}", v, None, f"runs/{g}/{c}_r*.json: ND_bound_drift",
            "SD(drift over replicas) / rms(per-run SE)")
        put(f"ND_SD_over_SE_{g}_{c}", nd_ratio[(g, c)], None, f"runs/{g}/{c}_r*.json: ND_geom",
            "SD(<N_D> over replicas) / rms(per-run SE)")
    for key, d in (("drift", cell_ratio), ("ND", nd_ratio)):
        put(f"{key}_SD_over_SE_min_over_cells", min(d.values()), None, "runs/*/*.json", "cells with n > 2, T != 0.9, reactive")
        put(f"{key}_SD_over_SE_max_over_cells", max(d.values()), None, "runs/*/*.json", "cells with n > 2, T != 0.9, reactive")
        put(f"{key}_SD_over_SE_median_over_cells", float(np.median(list(d.values()))), None, "runs/*/*.json",
            "cells with n > 2, T != 0.9, reactive")
    react = [r["ana"]["statics"]["ND_geom"]["value"] for (g, c), rr in cl.items() if g == "B_emd" and c != "B20"
             for r in rr]
    rm, rse = mean_se(react)
    put("ND_geom_mean_B_emd_reactive_all", rm, rse, "runs/B_emd/B{6.5,7,8,9,10}_r*.json: statics.ND_geom",
        f"35 runs; B20 keeps the inserted 49 exactly; (mean - 49)/SE = {(rm - 49) / rse:.2f}")
    return {"rows": rows, "zs": zs, "n3": n3, "react": (rm, rse, len(react)), "outside": outside, "pos3": pos3,
            "nz": nz, "ratios": {g: float(np.median(v)) for g, v in ratios.items()},
            "cell_ratio": cell_ratio, "nd_ratio": nd_ratio}


T_COLOURS = {0.9: "#d62728", 0.95: "#ff7f0e", 1.0: "#1f77b4", 1.05: "#2ca02c", 1.1: "#9467bd"}


def fig_drift(eq: dict) -> str:
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    groups = sorted(eq["zs"])
    used = set()
    for i, g in enumerate(groups):
        pts = [(z, t) for z, t in eq["zs"][g] if np.isfinite(z)]
        x = i + (np.linspace(-0.22, 0.22, len(pts)) if len(pts) > 1 else np.zeros(1))
        for xi, (z, t) in zip(x, pts):
            ax.plot(xi, np.clip(z, -7.9, 7.9), "o", ms=3.5, color=T_COLOURS[round(t, 2)],
                    label=None if t in used else f"T = {t:g}")
            used.add(t)
    ax.axhline(3, color="k", ls="--", lw=1)
    ax.axhline(-3, color="k", ls="--", lw=1, label="|z| = 3")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45, ha="right", fontsize=8)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("composition drift z = (last - first quarter of N_D) / SE", fontsize=9)
    ax.set_title("Composition drift per run, coloured by nominal T (B20 runs: no reactions, z undefined, omitted)",
                 fontsize=9)
    ax.set_ylim(-8, 8)
    if eq["outside"]:
        ax.text(0.01, 0.97, "outside +-8 (clipped): " + ", ".join(f"{n} ({z:+.1f})" for n, z in eq["outside"]),
                transform=ax.transAxes, va="top", fontsize=7)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k])
    ax.legend([handles[k] for k in order], [labels[k] for k in order], fontsize=7, loc="lower right", ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    name = "health_drift_z.png"
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    return name


# ----------------------------------------------------------------------
# 5. homogeneity: S(k_min)
# ----------------------------------------------------------------------

_FAM: dict | None = None


def family() -> dict:
    global _FAM
    if _FAM is None:
        fam = load_json(REPO / "data" / "family_geometry.json")
        _FAM = {row["name"]: row for row in fam["rows"]}
    return _FAM


def s_entries(r: dict) -> list[tuple[float, list[float]]]:
    return sorted((float(k[2:-1]), v) for k, v in r["ana"]["structure"].items())


def homog_k(r: dict) -> float:
    """The |k| used for homogeneity: k_min of a cubic box; for a HEX box the
    smallest transverse k = 2 pi / Lx (the z modes carry the imposed profile)."""
    ks = [k for k, _ in s_entries(r)]
    if not r["hex"]:
        return ks[0]
    bx, by, bz = r["inp"]["BoxShape"]
    lx = (r["summ"]["volume"] / (bx * by * bz)) ** (1 / 3) * bx
    kt = 2 * math.pi / lx
    return min(ks, key=lambda k: abs(k - kt))


def s_ideal(r: dict, k: float) -> float:
    """Ideal mixture of monomers and rigid dimers (bond length <r>, geometric
    count): S(k) = [N_M + 2 N_D (1 + sin(k d)/(k d))] / N."""
    nd = r["ana"]["statics"]["ND_geom"]["value"]
    d = r["summ"]["geom_pair_r_mean"]
    nm = r["N"] - 2 * nd
    return (nm + 2 * nd * (1 + math.sin(k * d) / (k * d))) / r["N"]


def homogeneity(cl: dict) -> list[tuple]:
    rows = []
    for (g, c), rr in cl.items():
        k = homog_k(rr[0])
        s = np.array([dict(s_entries(r))[min(dict(s_entries(r)), key=lambda q: abs(q - k))] for r in rr])
        sw, swe = mean_se(s[:, 0])
        s1, s1e = mean_se(s[:, 1])
        s2, s2e = mean_se(s[:, 2])
        gr, gre = mean_se(s[:, 2] - s[:, 1])
        zg = gr / gre if gre > 0 else float("nan")
        sid = float(np.mean([s_ideal(r, k) for r in rr]))
        b2 = family()[rr[0]["member"]]["B2_T1"]
        svir = 1 / (1 + 2 * b2 * rr[0]["rho"]) if abs(rr[0]["T_nom"] - 1) < 1e-9 else float("nan")
        kz = None
        if rr[0]["hex"]:
            kz0 = s_entries(rr[0])[0][0]
            sz = np.array([s_entries(r)[0][1][0] for r in rr])
            kz = (kz0, *mean_se(sz))
        rows.append((g, c, len(rr), k, sw, swe, s1, s1e, s2, s2e, gr, gre, zg, sid, svir, kz, float(s[:, 0].max())))
        put(f"S_kmin_{g}_{c}", sw, swe, f"runs/{g}/{c}_r*.json: structure S({k:.4f}) whole run",
            f"first half {s1:.3f}+-{s1e:.2g}, second half {s2:.3f}+-{s2e:.2g}; max over runs {s[:, 0].max():.3g}")
        put(f"S_growth_{g}_{c}", gr, gre, f"runs/{g}/{c}_r*.json: structure, second - first half")
        put(f"S_ideal_mixture_{g}_{c}", sid, None, f"runs/{g}/{c}_r*.json: ND_geom; summaries: geom_pair_r_mean",
            "[N_M + 2N_D(1 + sinc(k d))]/N")
        if np.isfinite(svir):
            put(f"S_virial_estimate_{g}_{c}", svir, None, "data/family_geometry.json: B2_T1",
                "1/(1 + 2 B2 rho), second-virial compressibility estimate")
        if kz:
            put(f"S_kz_min_HEX_{g}_{c}", kz[1], kz[2], f"runs/{g}/{c}_r*.json: structure S({kz[0]:.4f})",
                "smallest k along z: carries the imposed temperature/density profile")
    return rows


def hex_profile_excess(rows: list[tuple]) -> list[tuple]:
    """Excess S(k_z,min) - S(k_transverse) of C_hex240 and C_hex240_flux2; an
    imposed density profile proportional to the flux gives a ratio of 4."""
    d = {(g, c): r for g, c, *_ in rows for r in [next(x for x in rows if x[0] == g and x[1] == c)]}
    out = []
    for c in ("B7", "B20"):
        e = []
        for g in ("C_hex240", "C_hex240_flux2"):
            r = d[(g, c)]
            e.append((r[15][1] - r[4], math.hypot(r[15][2], r[5])))
        ratio = e[1][0] / e[0][0]
        rerr = ratio * math.hypot(e[0][1] / e[0][0], e[1][1] / e[1][0])
        out.append((c, *e[0], *e[1], ratio, rerr))
        put(f"S_kz_excess_C_hex240_{c}", *e[0], f"runs/C_hex240/{c}_r*.json: structure", "S(k_z,min) - S(2pi/Lx)")
        put(f"S_kz_excess_C_hex240_flux2_{c}", *e[1], f"runs/C_hex240_flux2/{c}_r*.json: structure",
            "S(k_z,min) - S(2pi/Lx)")
        put(f"S_kz_excess_ratio_flux2_over_flux1_{c}", ratio, rerr, "runs/C_hex240*/*.json",
            "4 expected for a profile amplitude proportional to the flux")
    return out


def fig_sk(rows: list[tuple]) -> str:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1, 1.6]})
    lab = [f"{g.replace('B_emd_', 'B_').replace('A_thermo', 'A')} {c.replace('_Temperature', ' T').replace('_Density', ' rho')}"
           for g, c, *_ in rows]
    y = np.arange(len(rows))
    sw = np.array([r[4] for r in rows])
    se = np.nan_to_num(np.array([r[5] for r in rows]))
    a1.errorbar(sw, y, xerr=se, fmt="o", ms=3, color="#1f77b4", capsize=2)
    a1.set_xscale("log")
    a1.set_yticks(y)
    a1.set_yticklabels(lab, fontsize=7)
    a1.invert_yaxis()
    a1.axvline(1, color="k", lw=0.8)
    a1.set_xlabel("S(k_min), whole run (log scale)")
    a1.set_title("All cells (HEX: transverse k)", fontsize=9)
    a1.grid(alpha=0.3)
    keep = [i for i, r in enumerate(rows) if r[4] < 3]
    yy = np.arange(len(keep))
    for off, idx, col, name in ((-0.2, 6, "#9ecae1", "first half"), (0.2, 8, "#08519c", "second half")):
        a2.errorbar([rows[i][idx] for i in keep], yy + off, xerr=np.nan_to_num([rows[i][idx + 1] for i in keep]),
                    fmt="s", ms=3, color=col, capsize=2, label=name)
    a2.plot([rows[i][13] for i in keep], yy, "|", ms=9, mew=2, color="#2ca02c", label="ideal mixture (measured N_D)")
    a2.plot([rows[i][14] for i in keep], yy, "x", ms=6, color="#d62728", label="1/(1 + 2 B2 rho), T = 1 only")
    a2.set_yticks(yy)
    a2.set_yticklabels([lab[i] for i in keep], fontsize=7)
    a2.invert_yaxis()
    a2.axvline(1, color="k", lw=0.8)
    a2.set_xlabel("S(k_min) (dimensionless)")
    a2.set_title("Cells with S < 3: first and second half (mean +- SE over replicas)", fontsize=9)
    a2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    name = "health_S_kmin.png"
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    return name


# ----------------------------------------------------------------------
# 6. FLAG / WARNING census, zero errors
# ----------------------------------------------------------------------

def warning_kind(w: str) -> str:
    m = re.match(r"(\S+): tau_int > T_run", w)
    if m:
        return f"tau_int > T/40: {m.group(1)}"
    if w.startswith("ND_bound drifts"):
        return "ND_bound drifts (> 3 SE)"
    if w.startswith("zeta_full: lags capped"):
        return "zeta_full lags capped at T_run/10"
    return re.sub(r"[-+]?\d[\d.e+-]*", "#", w)[:60]


def flags(runs: list[dict]) -> dict:
    flag_q = collections.Counter()
    flag_g = collections.defaultdict(collections.Counter)
    warn = collections.Counter()
    warn_g = collections.defaultdict(collections.Counter)
    runs_flagged = 0
    for r in runs:
        any_flag = False
        for line in r["txt"]:
            if "FLAG" in line:
                q = "T measured (header)" if line.strip().startswith("T nominal") else line.split()[1]
                flag_q[q] += 1
                flag_g[r["group"]][q] += 1
                any_flag = True
            if line.strip().startswith("WARNING:"):
                k = warning_kind(line.strip()[len("WARNING:"):].strip())
                warn[k] += 1
                warn_g[k][r["group"]] += 1
        runs_flagged += any_flag
    put("FLAG_lines_total", sum(flag_q.values()), None, "runs/*/*.txt")
    put("FLAG_lines_excluding_T_header", sum(n for q, n in flag_q.items() if q != "T measured (header)"), None,
        "runs/*/*.txt", "the 'T nominal ... T measured' header repeats the T_meas FLAG")
    put("runs_with_any_FLAG", runs_flagged, None, "runs/*/*.txt")
    for q, n in flag_q.items():
        put(f"FLAG_count_{q}", n, None, "runs/*/*.txt: 'FLAG tau_int > T/40'")
    for k, n in warn.items():
        put(f"WARNING_count_{k}", n, None, "runs/*/*.txt: WARNING lines")
    hexw = collections.Counter()
    fails = []
    for p in sorted(RES.glob("hex/*/*.txt")):
        t = p.read_text()
        if "==" not in t.splitlines()[0]:
            fails.append((f"{p.parent.name}/{p.stem}", t.strip().splitlines()[-1]))
        for line in t.splitlines():
            if "WARNING" in line:
                hexw[re.sub(r"\(significance [\d.]+\)", "(significance #)", line.strip())] += 1
    put("hex_txt_files", len(list(RES.glob("hex/*/*.txt"))), None, "hex/*/*.txt")
    put("hex_failures", len(fails), None, "hex/*/*.txt (no result header)")
    # zero / missing errors in pooled results
    zero = []
    for p in sorted(RES.glob("pooled/*/*.json")):
        q = load_json(p)["quantities"]
        for name, e in q.items():
            v, s = e.get("value"), e.get("se")
            if v is None:
                continue
            if s is None or s == 0 or (v != 0 and abs(s) < 1e-10 * abs(v)):
                zero.append((p.relative_to(RES).as_posix(), name, v, s))
    put("pooled_entries_zero_or_missing_error", len(zero), None, "pooled/*/*.json")
    for q, n in collections.Counter((z[1], "B20" in z[0]) for z in zero).items():
        put(f"pooled_zero_error_{q[0]}_{'B20' if q[1] else 'reactive'}", n, None, "pooled/*/*.json")
    nan_q = collections.Counter(line.split()[1] for r in runs for line in r["txt"] if "+- nan" in line)
    for q, n in nan_q.items():
        put(f"run_txt_nan_error_{q}", n, None, "runs/*/*.txt: '+- nan'")
    nan_runs = sum(1 for r in runs for line in r["txt"] if "+- nan" in line)
    put("run_txt_lines_with_nan_error", nan_runs, None, "runs/*/*.txt: '+- nan'")
    return {"flag_q": flag_q, "flag_g": flag_g, "runs_flagged": runs_flagged, "warn": warn,
            "warn_g": warn_g, "hexw": hexw, "fails": fails, "zero": zero, "nan_lines": nan_runs}


# ----------------------------------------------------------------------
# 7. integrator and timestep checks
# ----------------------------------------------------------------------

def pooled(group: str, member: str = "B7") -> dict:
    return load_json(RES / "pooled" / group / f"{group}__{member}.json")["quantities"]


def per_replica(runs: list[dict], group: str, getter) -> tuple[float, float]:
    return mean_se([getter(r) for r in runs if r["group"] == group])


def rotor_rattle(runs: list[dict]) -> dict:
    out = {}
    for q in ("K_bound", "k_d", "T"):
        a, b = pooled("V_rotor")[q], pooled("V_rattle")[q]
        out[q] = (a["value"], a["se"], b["value"], b["se"], signif(a["value"], a["se"], b["value"], b["se"]),
                  "pooled/V_rotor/V_rotor__B7.json, pooled/V_rattle/V_rattle__B7.json (jackknife)")
    getters = {"ND_geom": lambda r: r["ana"]["statics"]["ND_geom"]["value"],
               "U_per_N": lambda r: r["ana"]["statics"]["U_per_N"]["value"],
               "P": lambda r: r["ana"]["statics"]["P"]["value"],
               "u_pair_geom": lambda r: r["summ"]["geom_pair_energy_mean"],
               "S_kmin": lambda r: s_entries(r)[0][1][0]}
    for q, f in getters.items():
        a = per_replica(runs, "V_rotor", f)
        b = per_replica(runs, "V_rattle", f)
        out[q] = (*a, *b, signif(*a, *b), "runs/V_ro*/*.json, summaries/V_ro*/*.json (mean +- SE over 16 replicas)")
    for q, v in out.items():
        put(f"V_rotor_{q}", v[0], v[1], v[5])
        put(f"V_rattle_{q}", v[2], v[3], v[5])
        put(f"V_rotor_minus_rattle_signif_{q}", v[4], None, v[5], "(rotor - rattle)/combined error")
    # MC reference (Thijs Vlugt, N = 256, rho = 0.03, B7); the seed values are
    # listed in the entry's "source" string of data/finite_density_K.json
    nd_mc, nd_mc_se, k_mc, k_mc_se, seeds = mc_reference()
    out["MC"] = (nd_mc, k_mc, nd_mc_se, k_mc_se)
    src_mc = "data/finite_density_K.json (densities 0.03, N = 256; seeds " + ", ".join(f"{x:g}" for x in seeds) + ")"
    put("MC_dimers_N256_rho0.03", nd_mc, nd_mc_se, src_mc, "mean of the MC seeds, SE = SD/sqrt(n)")
    put("MC_K_N256_rho0.03", k_mc, k_mc_se, src_mc, "N_D V/(N - 2N_D)^2, error propagated from N_D")
    for integ in ("V_rotor", "V_rattle"):
        k = out["K_bound"][0:2] if integ == "V_rotor" else out["K_bound"][2:4]
        nd = out["ND_geom"][0:2] if integ == "V_rotor" else out["ND_geom"][2:4]
        put(f"{integ}_K_minus_MC_signif", signif(k[0], k[1], k_mc, k_mc_se), None,
            "pooled K_bound vs " + src_mc, "MD and MC errors combined")
        put(f"{integ}_ND_minus_MC_signif", signif(nd[0], nd[1], nd_mc, nd_mc_se), None,
            "runs ND_geom vs " + src_mc, "MD and MC errors combined")
    return out


def mc_reference() -> tuple[float, float, float, float, list[float]]:
    """Vlugt MC at B7, rho = 0.03, N = 256: mean N_D +- SE over the seeds, and
    K = N_D V/(N - 2N_D)^2 with the error propagated (dlnK/dlnN_D = 1 + 4N_D/(N - 2N_D))."""
    fd = load_json(REPO / "data" / "finite_density_K.json")
    ent = [e for e in fd["densities"]["0.03"] if e["N"] == 256][0]
    m = re.search(r"seeds ([\d., and]+)", ent["source"])
    seeds = [float(x) for x in re.findall(r"\d+\.\d+", m.group(1))]
    n, v = 256, 256 / 0.03
    nd, nd_se = mean_se(seeds)
    assert abs(nd - ent["dimers"]) < 0.01, "seed mean does not match the 'dimers' entry"
    nd = ent["dimers"]
    k = nd * v / (n - 2 * nd) ** 2
    k_se = k * (1 + 4 * nd / (n - 2 * nd)) * nd_se / nd
    return nd, nd_se, k, k_se, seeds


def fig_rotor(rr: dict) -> str:
    qs = [("K_bound", "K = n_D / n_M^2 (reduced units)"), ("k_d", "k_d (1 / reduced time)"),
          ("U_per_N", "potential energy per molecule (reduced units)"), ("T", "temperature (reduced units)"),
          ("u_pair_geom", "mean pair energy of dimers (reduced units)"), ("P", "pressure (reduced units)")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (q, lab) in zip(axes.flat, qs):
        v = rr[q]
        ax.errorbar([0, 1], [v[0], v[2]], yerr=[v[1], v[3]], fmt="o", capsize=4, color="#1f77b4")
        if q == "K_bound":
            ax.axhspan(rr["MC"][1] - rr["MC"][3], rr["MC"][1] + rr["MC"][3], color="#d62728", alpha=0.15)
            ax.axhline(rr["MC"][1], color="#d62728", ls="--", lw=1, label="MC (Vlugt), N = 256, +- SE")
            ax.legend(fontsize=7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["rotor", "RATTLE"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_title(f"{q}: difference {v[4]:+.1f} sigma", fontsize=9)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
        ax.grid(alpha=0.3)
    fig.suptitle("V_rotor vs V_rattle: B7, rho = 0.03, N = 256, CSVR, 16 replicas each (mean +- SE)", fontsize=10)
    fig.tight_layout()
    name = "health_rotor_vs_rattle.png"
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    return name


VDT_Q = ["lambda_0", "lambda_eq", "lambda_R", "eta", "D_12", "K_bound", "k_d", "T", "L_EE", "L_DD", "L_ED"]


def vdt(runs: list[dict]) -> dict:
    a, b = pooled("V_dt"), pooled("B_emd")
    out = {}
    for q in VDT_Q:
        va, vb = a[q], b[q]
        z = signif(va["value"], va["se"], vb["value"], vb["se"])
        ratio = va["value"] / vb["value"]
        rerr = abs(ratio) * math.hypot(va["se"] / va["value"], vb["se"] / vb["value"])
        out[q] = (va["value"], va["se"], vb["value"], vb["se"], z, ratio, rerr)
        src = "pooled/V_dt/V_dt__B7.json, pooled/B_emd/B_emd__B7.json (jackknife)"
        put(f"V_dt_{q}", va["value"], va["se"], src)
        put(f"B_emd_B7_{q}", vb["value"], vb["se"], src)
        put(f"V_dt_minus_Bemd_signif_{q}", z, None, src, "(V_dt - B_emd)/combined error")
        put(f"V_dt_over_Bemd_ratio_{q}", ratio, rerr, src, "relative errors added in quadrature")
        put(f"dt_bias_production_{q}", 4 / 3 * (1 - ratio), 4 / 3 * rerr, src,
            "relative bias at dt = 2.5e-4 if the error goes as dt^2: (4/3)(1 - ratio); 1 SE; "
            "jackknife over 4 (V_dt) and 7 (B_emd) replicas")
    fa = per_replica(runs, "V_dt", lambda r: r["summ"]["mean_abs_restore_factor_minus_1"])
    fb = mean_se([r["summ"]["mean_abs_restore_factor_minus_1"] for r in runs
                  if r["group"] == "B_emd" and r["member"] == "B7"])
    rat = fb[0] / fa[0]
    rat_e = rat * math.hypot(fa[1] / fa[0], fb[1] / fb[0])
    expo, expo_e = math.log2(rat), rat_e / rat / math.log(2)
    out["restore"] = (*fa, *fb, rat, rat_e, expo, expo_e)
    put("V_dt_restore_f_minus_1", fa[0], fa[1], "summaries/V_dt/*.json")
    put("B_emd_B7_restore_f_minus_1", fb[0], fb[1], "summaries/B_emd/B7_r*.json")
    put("restore_ratio_dt2.5e-4_over_dt1.25e-4", rat, rat_e, "summaries/V_dt/*.json, summaries/B_emd/B7_r*.json",
        "dt^2 scaling would give 4; relative SEs over runs added in quadrature")
    put("restore_dt_exponent", expo, expo_e, "summaries/V_dt/*.json, summaries/B_emd/B7_r*.json",
        "log2(ratio): |f - 1| ~ dt^exponent")
    return out


def fig_vdt(v: dict) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(len(VDT_Q))
    ax.errorbar(x, [v[q][5] for q in VDT_Q], yerr=[v[q][6] for q in VDT_Q], fmt="o", capsize=4, color="#1f77b4")
    ax.axhline(1, color="k", lw=0.8)
    for i, q in enumerate(VDT_Q):
        ax.text(i, v[q][5] + v[q][6] + 0.006, f"{v[q][4]:+.1f}", ha="center", fontsize=7)
    ax.set_ylim(top=max(v[q][5] + v[q][6] for q in VDT_Q) + 0.03)
    ax.set_xticks(x)
    ax.set_xticklabels(VDT_Q, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("V_dt (dt = 1.25e-4) / B_emd B7 (dt = 2.5e-4)")
    ax.set_title("Timestep check: ratio of pooled values (jackknife errors propagated);\n"
                 "labels = (V_dt - B_emd) / combined standard error", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    name = "health_Vdt_vs_Bemd.png"
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    return name


# ----------------------------------------------------------------------
# printing
# ----------------------------------------------------------------------

def show(title: str, rows, fmt: str) -> None:
    print(f"\n## {title}")
    for r in rows:
        print(fmt.format(*r))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    cl = cells(runs)
    inv = inventory(runs)
    print("inventory:", inv)
    cons = conservation(runs)
    print({k: v for k, v in cons.items() if k != "restore_rows"})
    show("restore factor by group (g, n, mean|f-1|, SE, max, energy/molecule)", cons["restore_rows"],
         "{:16s} {:3d} {:.3e} {:.1e} {:.3e} {:.2e}")
    trows = temperature(cl)
    show("temperature (g, cell, ens, n, Tnom, mean, SE, SD, z)", trows,
         "{:15s} {:22s} {:4s} {:2d} {:.2f} {:.5f} {:.5f} {:.5f} {:+.2f}")
    print("T vs ND slope:", t_vs_nd(runs))
    show("NVE T scatter (g, cell, n, SD, rmsSE, remainder, 2SD(Et)/(5N-3), corr(Et,T))", t_scatter(cl),
         "{:15s} {:16s} {:2d} {:.4f} {:.4f} {:.4f} {:.4f} {:+.2f}")
    sp = speed(runs, cl)
    show("speed (g, N, ens, n, mean, SD, min, max)", sp["rows"], "{:15s} {} {:4s} {:3d} {:.4f} {:.4f} {:.4f} {:.4f}")
    print({k: v for k, v in sp.items() if k not in ("rows", "pts", "group_hours")})
    eq = equilibration(cl)
    show("equilibration (g, cell, n, inserted, start, ND, SE, z_ins, drift, SE, z)", eq["rows"],
         "{:15s} {:22s} {:2d} {:4d} {:6.1f} {:7.2f} {:5.2f} {:+6.2f} {:+7.2f} {:5.2f} {:+6.2f}")
    print("drift SD/SE per cell:", {k: round(v, 2) for k, v in eq["cell_ratio"].items()})
    print("N_D SD/SE per cell:", {k: round(v, 2) for k, v in eq["nd_ratio"].items()})
    print("runs |z|>3:", eq["n3"], "of", eq["nz"], "positive", eq["pos3"], "outside", eq["outside"], "SD/SE", eq["ratios"])
    hrows = homogeneity(cl)
    show("S(k) (g, cell, n, k, S, SE, S1, SE, S2, SE, growth, SE, z, ideal, virial, kz, max)", hrows,
         "{:15s} {:22s} {:2d} {:.4f} {:.3f} {:.3f} {:.3f} {:.3f} {:.3f} {:.3f} {:+.3f} {:.3f} {:+.2f} {:.3f} {:.3f} {} {:.3g}")
    print("hex k_z excess (cell, e1, se, e2, se, ratio, err):", hex_profile_excess(hrows))
    print("group hours:", sp["group_hours"], "charged lower", sp["charged_lower"])
    print("reactive B_emd ND:", eq["react"])
    fl = flags(runs)
    print("\nFLAGs by quantity:", dict(fl["flag_q"]), "runs flagged", fl["runs_flagged"])
    print("FLAGs by group:", {g: dict(c) for g, c in fl["flag_g"].items()})
    print("WARNINGs:", dict(fl["warn"]))
    print("WARNINGs by group:", {k: dict(c) for k, c in fl["warn_g"].items()})
    print("hex warnings:", dict(fl["hexw"]), "fails:", fl["fails"])
    print("zero errors:", fl["zero"], "nan lines:", fl["nan_lines"])
    rr = rotor_rattle(runs)
    show("rotor vs rattle (q: rotor, SE, rattle, SE, z)", [(q, *v[:5]) for q, v in rr.items() if q != "MC"],
         "{:12s} {:.5g} {:.2g} {:.5g} {:.2g} {:+.2f}")
    print("MC:", rr["MC"])
    vd = vdt(runs)
    show("V_dt vs B_emd B7 (q: Vdt, SE, Bemd, SE, z, ratio, err, bias%, err%, 2sigma interval %)",
         [(q, *v, 400 / 3 * (1 - v[5]), 400 / 3 * v[6], 400 / 3 * (1 - v[5]) - 800 / 3 * v[6],
           400 / 3 * (1 - v[5]) + 800 / 3 * v[6]) for q, v in vd.items() if q != "restore"],
         "{:10s} {:.5g} {:.2g} {:.5g} {:.2g} {:+.2f} {:.4f} {:.4f} {:+.1f} {:.1f} [{:+.1f}, {:+.1f}]")
    print("restore:", vd["restore"])
    figs = [fig_speed(sp), fig_drift(eq), fig_sk(hrows), fig_rotor(rr), fig_vdt(vd)]
    print("\nfigures:", figs)
    OUT.write_text(json.dumps({"section": "01_health", "generator": "tools/report/health.py",
                               "data": "results/christmas2026", "entries": TABLE}, indent=1))
    print(f"wrote {OUT.relative_to(REPO)} ({len(TABLE)} entries)")


if __name__ == "__main__":
    main()
