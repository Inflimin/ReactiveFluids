#!/usr/bin/env python3
"""Section 4 of the christmas2026 report: HEX NEMD conductivity and the
finite-rate (Brokaw) theory.

    python3 tools/report/hex_finite_rate.py      (from the repository root)

Reads only results/christmas2026 (and data/family_geometry.json):

* hex/<group>/<run>.json      tools/hex.py per HEX run: lambda_interior,
                              lambda_e2e_edge, lambda_e2e_slab, jump
                              fraction, composition, profiles, <T>
* runs/<group>/<run>.json     tools/analyse.py per run: T_measured +- se
                              (molecule average) of the HEX runs; x_D of
                              the single B_emd replicas
* pooled/B_emd/B_emd__<member>.json   jackknife over 7 replicas: lambda_0,
                              lambda_R, lambda_eq, D_12, k_d, K_bound, x_D
* inputs/B_emd/<member>_r0.json       N and density (for n_s)
* pooled/A_thermo/A_thermo__<member>__Temperature*.json   k_d(T) for the
                              Arrhenius E_a (temperature sensitivity)
* runs/B_emd/<member>_r*.json statics.ND_bound.tau (effective-k_d sensitivity)
* data/family_geometry.json   dU_vH_T1 (van 't Hoff, temperature sensitivity)

Computes per run and per (member, Lz) (plain mean of the two replicas,
error sqrt(se1^2 + se2^2)/2, replica consistency z), the linear-response
check C_hex240_flux2 against C_hex240, the Brokaw continuum-cell prediction
(tools/brokaw.py hex_view: the HEX estimators applied to the continuum
solution) with input errors propagated by sampling, the penetration
lengths and Damkohler numbers; controls (B10 as a second nearly frozen
member, the B20 composition excess and its Soret expectation), and
sensitivity estimates of the prediction to lambda_R(BB), to the measured
run temperatures and to an effective k_d (Tables 4.7, 4.8); the slab
composition difference against the cell (Table 4.9); for the runs that
reached hex.py's split-half fallback the conductivity implied by each half,
the extension needed for the 3 tau1 rule (Table 4.10), and the distribution
of the split-half z on stationary synthetic runs (tools/test_hex.py
generator; about 30 s). A run kept whole with split-half |z| >= 3 is marked
"borderline stationary" in Tables 4.2, 4.6 and in hex_lambda_vs_Lz.png.

Writes figures to docs/figures/christmas2026/hex_*.png, every quoted
number to results/christmas2026_report/04_hex.json, and prints markdown
tables (copied into docs/results_sections/04_hex.md).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import brokaw  # noqa: E402  (tools/brokaw.py, imports tools/hex.py)

RES = ROOT / "results" / "christmas2026"
FIG = ROOT / "docs" / "figures" / "christmas2026"
OUT = ROOT / "results" / "christmas2026_report" / "04_hex.json"

GROUPS = {"C_hex120": 120, "C_hex240": 240, "C_hex480": 480, "C_hex960": 960}
FLUX2 = "C_hex240_flux2"
MEMBERS = ["B6.5", "B7", "B10", "B20"]
ESTIMATORS = ["lambda_interior", "lambda_e2e_edge", "lambda_e2e_slab"]
#: Box lengths for the theory curve: campaign boxes plus two longer ones.
THEORY_LZ = [120, 240, 480, 960, 1920, 3840]
N_SAMPLES = 400
SEED = 20261228
COLORS = {"B6.5": "#d62728", "B7": "#1f77b4", "B10": "#2ca02c", "B20": "#555555"}
#: A run that reached the split-half fallback of hex.py and kept all blocks
#: (|z| < hex.DRIFT_Z = 5) is called borderline stationary when |z| >= 3
#: (section 4.6: such runs should be looked at by eye).
BORDERLINE_Z = 3.0
#: Boxes with a frozen B20 control; for a box without B20 (960) the
#: interior increment uses the B20 weighted mean over these boxes (B20
#: lambda_interior does not depend on Lz there, chi^2 = 1.8 for 2 dof).
B20_BOXES = ("C_hex120", "C_hex240", "C_hex480")
#: Synthetic calibration of the split-half z (generator of tools/test_hex.py).
CALIB_SEEDS = 1000
CALIB_PHI = (0.9, 0.95)

QUOTED: list[dict] = []


def quote(name: str, value, error, source: str, note: str = "") -> None:
    """Record a number that the section quotes."""
    QUOTED.append({"name": name, "value": None if value is None else float(value),
                   "error": None if error is None else float(error), "source": source, "note": note})


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def load_json(p: Path):
    return json.loads(p.read_text())


# ----------------------------------------------------------------------
# HEX data
# ----------------------------------------------------------------------

def load_runs() -> dict:
    """{(group, member, rep): record} of every HEX run (failed runs carry
    `failed` = the error text)."""
    runs = {}
    for group in list(GROUPS) + [FLUX2]:
        for txt in sorted((RES / "hex" / group).glob("*.txt")):
            member, rep = txt.stem.rsplit("_r", 1)
            js = txt.with_suffix(".json")
            rec = {"group": group, "member": member, "rep": int(rep), "src": rel(txt)}
            if js.exists():
                rec.update(load_json(js)[0])
                rec["src"] = rel(js)
            else:
                # hex.py aborted: its message is the last line of the .txt
                # (if stderr was redirected too); an empty .txt still counts.
                lines = txt.read_text().strip().splitlines()
                rec["failed"] = lines[-1] if lines else "no output (hex.py aborted, stderr not captured)"
            ana = RES / "runs" / group / f"{member}_r{rep}.json"
            if ana.exists():
                t = load_json(ana)[0]["T_measured"]
                rec["T_measured"] = (t["value"], t["se"], bool(t.get("flag")))
                rec["T_src"] = rel(ana)
            runs[(group, member, int(rep))] = rec
    return runs


def borderline(r: dict) -> bool:
    """True for a run that reached hex.py's split-half fallback, was kept
    whole (stationary) and has BORDERLINE_Z <= |z| < DRIFT_Z."""
    sh = r.get("split_half")
    return (sh is not None and r.get("stationary") is not False
            and str(r.get("skip_reason", "")).startswith("split-half")
            and abs(sh["z"]) >= BORDERLINE_Z)


def replicas(runs: dict, group: str, member: str) -> list[dict]:
    return [r for (g, m, _), r in sorted(runs.items()) if g == group and m == member and "failed" not in r]


def combine(vals: list[tuple[float, float]]) -> tuple[float, float, float | None]:
    """Plain mean of replica values, its propagated error and (for two)
    the replica-difference z."""
    v = np.array([a for a, _ in vals])
    s = np.array([b for _, b in vals])
    mean, err = float(v.mean()), float(math.sqrt((s**2).sum()) / len(v))
    z = float((v[0] - v[1]) / math.hypot(s[0], s[1])) if len(v) == 2 else None
    return mean, err, z


def combined_table(runs: dict) -> dict:
    """{(group, member): {quantity: (mean, err, z_rep, n)}}."""
    out = {}
    for group in list(GROUPS) + [FLUX2]:
        for member in MEMBERS:
            reps = replicas(runs, group, member)
            if not reps:
                continue
            row = {}
            for q in ESTIMATORS + ["jump_fraction", "x_bound_hot", "x_bound_cold", "dx_bound_dzeta"]:
                row[q] = (*combine([tuple(r[q]) for r in reps]), len(reps))
            dx = [(r["x_bound_cold"][0] - r["x_bound_hot"][0],
                   math.hypot(r["x_bound_cold"][1], r["x_bound_hot"][1])) for r in reps]
            row["x_cold_minus_hot"] = (*combine(dx), len(reps))
            row["T_mean"] = float(np.mean([r["T_mean"] for r in reps]))
            row["last_third"] = any(r.get("stationary") is False for r in reps)
            row["borderline"] = [r["split_half"]["z"] for r in reps if borderline(r)]
            tm = [r["T_measured"] for r in reps if "T_measured" in r]
            row["T_measured"] = (float(np.mean([t[0] for t in tm])),
                                 float(math.sqrt(sum(t[1] ** 2 for t in tm)) / len(tm))) if tm else None
            row["lz"] = reps[0]["lz"]
            row["flux"] = float(np.mean([r["flux_measured"] for r in reps]))
            out[(group, member)] = row
    return out


# ----------------------------------------------------------------------
# Brokaw inputs and prediction
# ----------------------------------------------------------------------

def brokaw_inputs(member: str) -> dict:
    """Central values and errors of the Brokaw inputs from pooled B_emd.
    x_D: the pooled jackknife error is exactly 0 (aggregate.py holds the
    pooled <N_D> fixed), so the error used is the replica standard error
    from runs/B_emd/<member>_r*.json."""
    src = RES / "pooled" / "B_emd" / f"B_emd__{member}.json"
    q = load_json(src)["quantities"]
    reps = sorted((RES / "runs" / "B_emd").glob(f"{member}_r*.json"))
    xd_rep = np.array([load_json(p)[0]["transport"]["x_D"]["value"] for p in reps])
    inp = load_json(RES / "inputs" / "B_emd" / f"{member}_r0.json")
    rho = inp["Density"]                                  # N / V
    d = {k: (q[k]["value"], q[k]["se"]) for k in ("lambda_0", "lambda_R", "lambda_eq", "D_12",
                                                  "k_d", "K_bound", "T", "lambda_R_BB")}
    d["x_D"] = (q["x_D"]["value"], float(xd_rep.std(ddof=1) / math.sqrt(len(xd_rep))))
    d["x_D_pooled_se"] = q["x_D"]["se"]
    d["rho"] = rho
    d["src"] = rel(src)
    return d


def transport(v: dict) -> brokaw.Transport:
    """brokaw.Transport from a dict of plain values; n_s = rho / (1 + x_D)."""
    return brokaw.Transport(lf=v["lambda_0"], lr=v["lambda_R"], D12=v["D_12"], kd=v["k_d"],
                            xD=v["x_D"], ns=v["rho"] / (1.0 + v["x_D"]), T=v.get("T", 1.0))


def draw(inp: dict, rng: np.random.Generator) -> dict:
    """One sample of the inputs: independent normals (positive quantities
    redrawn until positive). Correlations between lambda_0 and lambda_R are
    not available from the pooled file and are neglected."""
    v = {"rho": inp["rho"]}
    for k in ("lambda_0", "lambda_R", "D_12", "k_d", "x_D"):
        mu, se = inp[k]
        if se == 0.0:
            v[k] = mu
            continue
        x = -1.0
        while x <= 0.0:
            x = rng.normal(mu, se)
        v[k] = x
    return v


def central(inp: dict) -> dict:
    v = {k: inp[k][0] for k in ("lambda_0", "lambda_R", "D_12", "k_d", "x_D")}
    v["rho"] = inp["rho"]
    return v


def chem_lengths(v: dict, lz: float) -> dict:
    """tau_chem = 1/(k_d (1 + 4 K n_M)), ell_D = sqrt(D_12 tau_chem),
    Brokaw's ell (brokaw.Transport.ell), Da = (Lz/4)^2 / (D_12 tau_chem),
    phi = (Lz/4) / ell. K n_M = n_D / n_M = x_D / (1 - x_D) exactly, so
    tau_chem depends only on k_d and x_D (K_bound is not sampled
    separately; it would count the x_D error twice)."""
    p = transport(v)
    if v["k_d"] == 0.0:
        return {"tau_chem": math.inf, "ell_D": math.inf, "ell": math.inf, "Da": 0.0, "phi": 0.0}
    tau = 1.0 / (v["k_d"] * (1.0 + 4.0 * p.xD / (1.0 - p.xD)))
    ell_d = math.sqrt(v["D_12"] * tau)
    return {"tau_chem": tau, "ell_D": ell_d, "ell": p.ell, "Da": (lz / 4.0) ** 2 / ell_d**2,
            "phi": lz / 4.0 / p.ell}


def theory_geometry(lz: float, comb: dict) -> tuple[int, float, float]:
    """(bins, margin length, flux) of the HEX analysis at Lz: taken from a
    measured run of that box when there is one, else bins of width 3 and
    the flux rule F Lz = 0.12."""
    for (g, _), row in comb.items():
        if g in GROUPS and GROUPS[g] == lz:
            r = row
            break
    else:
        r = None
    if r is not None:
        return r["bins"], r["margin"], r["flux"]
    return int(round(lz / 3.0 / 40.0)) * 40, 1.0 / (math.sqrt(2.0) * math.pi * 0.02), 0.12 / lz


def predict(v: dict, lz: float, geo: tuple[int, float, float]) -> dict:
    """Continuum-cell estimators at one Lz (x_D gradient converted to the
    MD column x_bound = 2 x_D / (1 + x_D))."""
    bins, margin, flux = geo
    p = transport(v)
    r = brokaw.hex_view(p, float(lz), 20, bins, margin, cells_per_bin=16, flux=flux)
    out = {k: r[k] for k in ESTIMATORS}
    out["dx_bound_dzeta"] = r["dx_bound_dzeta"] * 2.0 / (1.0 + p.xD) ** 2
    # slab-mean x_D difference converted to x_bound (linear, d x_bound / d x_D = 2/(1+x_D)^2)
    out["x_cold_minus_hot"] = (r["x_bound_cold"] - r["x_bound_hot"]) * 2.0 / (1.0 + p.xD) ** 2
    out["lambda_star"] = brokaw.lambda_star(p.lf, p.lr, lz / 4.0 / p.ell) if v["k_d"] > 0 else p.lf
    out["plate_to_plate"] = r["plate_to_plate"]
    out.update(chem_lengths(v, lz))
    return out


def prediction_band(inp: dict, geos: dict, rng: np.random.Generator) -> dict:
    """{lz: {quantity: (central, lo16, hi84, sd)}} from N_SAMPLES draws."""
    cen = {lz: predict(central(inp), lz, geos[lz]) for lz in THEORY_LZ}
    samples = {lz: [] for lz in THEORY_LZ}
    for _ in range(N_SAMPLES):
        v = draw(inp, rng)
        for lz in THEORY_LZ:
            samples[lz].append(predict(v, lz, geos[lz]))
    band = {}
    for lz in THEORY_LZ:
        band[lz] = {}
        for k, c in cen[lz].items():
            arr = np.array([s[k] for s in samples[lz]], float)
            if not np.all(np.isfinite(arr)):
                band[lz][k] = (c, c, c, 0.0)
                continue
            lo, hi = np.percentile(arr, [16, 84])
            band[lz][k] = (c, float(lo), float(hi), float(arr.std(ddof=1)))
    return band


# ----------------------------------------------------------------------
# Tables (markdown on stdout) and quoted numbers
# ----------------------------------------------------------------------

def f(v: float, e: float | None = None, nd: int = 3) -> str:
    if e is None:
        return f"{v:.{nd}g}"
    return f"{v:.{nd}f} ± {e:.{nd}f}"


def table_runs(runs: dict) -> None:
    print("\n### Table 4.6 per run (source results/christmas2026/hex/<group>/<run>.json, runs/<group>/<run>.json)\n")
    print("| group | run | lambda_interior | lambda_e2e_edge | lambda_e2e_slab | jump fraction | <T> (hex) | T_measured | x_bound hot | x_bound cold | dx_bound/dzeta (1e-5) | z(dx/dzeta) | tau_int(slope) blocks |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (g, m, rep), r in sorted(runs.items(), key=lambda kv: (kv[0][0], MEMBERS.index(kv[0][1]), kv[0][2])):
        name = f"{m}_r{rep}"
        if "failed" in r:
            print(f"| {g} | {name} | failed: `{r['failed'].split(': ', 1)[-1]}` | | | | | "
                  f"{f(*r['T_measured'][:2], 4) if 'T_measured' in r else ''} | | | | | |")
            quote(f"{g}/{name}/failed", None, None, r["src"], r["failed"])
            continue
        if r.get("stationary") is False:      # hex.py with the split-half fallback
            name += " (NOT STATIONARY: last third)"
        elif borderline(r):
            name += f" (borderline stationary: split-half z = {r['split_half']['z']:+.2f})"
        dx, dxe = r["dx_bound_dzeta"]
        tm = r.get("T_measured")
        print(f"| {g} | {name} | {f(*r['lambda_interior'])} | {f(*r['lambda_e2e_edge'])} | "
              f"{f(*r['lambda_e2e_slab'])} | {f(*r['jump_fraction'], 2)} | {r['T_mean']:.4f} | "
              f"{f(tm[0], tm[1], 4) if tm else ''} | {f(*r['x_bound_hot'], 4)} | {f(*r['x_bound_cold'], 4)} | "
              f"{dx * 1e5:.1f} ± {dxe * 1e5:.1f} | {dx / dxe:+.1f} | {r['tau_int_slope_blocks']:.2f} |")
        for q in ESTIMATORS + ["jump_fraction", "x_bound_hot", "x_bound_cold", "dx_bound_dzeta"]:
            quote(f"{g}/{name}/{q}", r[q][0], r[q][1], r["src"])
        quote(f"{g}/{name}/T_mean_hex", r["T_mean"], None, r["src"], "bin average of folded profile, no error in hex.py")
        if tm:
            quote(f"{g}/{name}/T_measured", tm[0], tm[1], r["T_src"],
                  "FLAG tau_int > T/40" if tm[2] else "")
        quote(f"{g}/{name}/tau_int_slope_blocks", r["tau_int_slope_blocks"], None, r["src"])


def table_combined(comb: dict) -> dict:
    print("\n### Table 4.2 replica means (mean of 2 replicas, error sqrt(se1^2+se2^2)/2; z_rep = replica difference / combined error)\n")
    print("| Lz | member | n | lambda_interior | z_rep | lambda_e2e_edge | z_rep | lambda_e2e_slab | z_rep | jump fraction | x_cold - x_hot | dx_bound/dzeta (1e-5) | z |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    zs = {k: [] for k in ESTIMATORS}
    for (g, m), row in sorted(comb.items(), key=lambda kv: (kv[1]["lz"], kv[0][0], MEMBERS.index(kv[0][1]))):
        lab = f"{GROUPS.get(g, 240)}" + (" (flux2)" if g == FLUX2 else "")
        cells = []
        for q in ESTIMATORS:
            mu, e, z, n = row[q]
            cells += [f(mu, e), "" if z is None else f"{z:+.1f}"]
            if z is not None:
                zs[q].append(z)
            quote(f"{g}/{m}/{q}/mean", mu, e, f"results/christmas2026/hex/{g}/{m}_r*.json",
                  f"mean of {n} replicas" + ("" if z is None else f"; replica z {z:+.2f}"))
        jm, je, _, n = row["jump_fraction"]
        dm, de, _, _ = row["x_cold_minus_hot"]
        sm, se, _, _ = row["dx_bound_dzeta"]
        quote(f"{g}/{m}/jump_fraction/mean", jm, je, f"results/christmas2026/hex/{g}/{m}_r*.json")
        quote(f"{g}/{m}/x_cold_minus_hot/mean", dm, de, f"results/christmas2026/hex/{g}/{m}_r*.json",
              "hot and cold errors combined as independent")
        quote(f"{g}/{m}/dx_bound_dzeta/mean", sm, se, f"results/christmas2026/hex/{g}/{m}_r*.json")
        if row["last_third"]:
            lab += " (a replica on its last third: NOT STATIONARY)"
        for zb in row["borderline"]:
            lab += f" (borderline stationary, split-half z = {zb:+.2f})"
        print(f"| {lab} | {m} | {n} | " + " | ".join(cells) +
              f" | {f(jm, je, 2)} | {dm:.4f} ± {de:.4f} | {sm * 1e5:.1f} ± {se * 1e5:.1f} | {sm / se:+.1f} |")
    pos = [row["x_cold_minus_hot"][0] > 0 for row in comb.values()]
    print(f"\nx_cold - x_hot > 0 in {sum(pos)} of {len(pos)} (group, member) cells")
    quote("x_cold_minus_hot/positive_cells", sum(pos), None, "results/christmas2026/hex/*/*.json",
          f"of {len(pos)} (group, member) cells")
    a, b = comb[("C_hex480", "B7")]["lambda_interior"], comb[("C_hex120", "B7")]["lambda_interior"]
    rise, rerr = a[0] - b[0], math.hypot(a[1], b[1])
    print(f"B7 lambda_interior rise 120 -> 480: {rise:.3f} +- {rerr:.3f} (z {rise / rerr:+.1f})")
    quote("B7/lambda_interior/rise_120_to_480", rise, rerr, "results/christmas2026/hex/C_hex{120,480}/B7_r*.json")
    a, b = comb[("C_hex480", "B20")]["lambda_interior"], comb[("C_hex120", "B20")]["lambda_interior"]
    print(f"B20 lambda_interior change 120 -> 480: {a[0] - b[0]:.3f} +- {math.hypot(a[1], b[1]):.3f}")
    quote("B20/lambda_interior/change_120_to_480", a[0] - b[0], math.hypot(a[1], b[1]),
          "results/christmas2026/hex/C_hex{120,480}/B20_r*.json")
    print()
    calib = {}
    for q, z in zs.items():
        z = np.array(z)
        calib[q] = (float(np.sqrt((z**2).mean())), len(z))
        print(f"replica z of {q}: rms {calib[q][0]:.2f} over {len(z)} pairs (expected about 1)")
        quote(f"replica_z_rms/{q}", calib[q][0], None, "results/christmas2026/hex/*/*.json",
              f"{len(z)} replica pairs; 1 if the hex.py errors are right")
    return calib


def table_temperature(runs: dict) -> None:
    rows = [r for r in runs.values() if "T_measured" in r]
    t = np.array([r["T_measured"][0] for r in rows])
    s = np.array([r["T_measured"][1] for r in rows])
    z = (t - 1.0) / s
    print(f"\nT_measured of {len(t)} HEX runs: mean {t.mean():.4f}, sd {t.std(ddof=1):.4f}, "
          f"min {t.min():.4f}, max {t.max():.4f}; rms of (T-1)/se {np.sqrt((z**2).mean()):.1f}; "
          f"flagged tau_int > T/40: {sum(r['T_measured'][2] for r in rows)}")
    quote("T_measured/mean_over_runs", t.mean(), t.std(ddof=1) / math.sqrt(len(t)), "results/christmas2026/runs/C_hex*/*.json",
          f"{len(t)} runs; error = sd/sqrt(n)")
    quote("T_measured/sd_over_runs", t.std(ddof=1), None, "results/christmas2026/runs/C_hex*/*.json")
    quote("T_measured/min", t.min(), None, "results/christmas2026/runs/C_hex*/*.json")
    quote("T_measured/max", t.max(), None, "results/christmas2026/runs/C_hex*/*.json")
    dt = np.array([r["T_mean"] - r["T_measured"][0] for r in rows if "T_mean" in r])
    print(f"hex.py <T> - T_measured: min {dt.min():.4f}, max {dt.max():.4f} over {len(dt)} runs")
    quote("T_hex_minus_T_measured/min", dt.min(), None, "results/christmas2026/{hex,runs}/C_hex*/*.json")
    quote("T_hex_minus_T_measured/max", dt.max(), None, "results/christmas2026/{hex,runs}/C_hex*/*.json")
    reactive = [r for r in rows if r["member"] != "B20"]
    big = max(reactive, key=lambda r: abs(r["T_measured"][0] - 1.0) / r["T_measured"][1])
    print(f"largest reactive-run offset: {big['group']}/{big['member']}_r{big['rep']} "
          f"T = {big['T_measured'][0]:.4f} +- {big['T_measured'][1]:.4f}, "
          f"z = {(big['T_measured'][0] - 1) / big['T_measured'][1]:+.1f}")
    quote("T_measured/largest_offset_z_reactive", (big["T_measured"][0] - 1) / big["T_measured"][1], None, big["T_src"])
    big = max(rows, key=lambda r: abs(r["T_measured"][0] - 1.0) / r["T_measured"][1])
    zb = (big["T_measured"][0] - 1) / big["T_measured"][1]
    print(f"largest offset of all runs: {big['group']}/{big['member']}_r{big['rep']} "
          f"T = {big['T_measured'][0]:.5f} +- {big['T_measured'][1]:.5f}, z = {zb:+.1f}")
    quote("T_measured/largest_offset_z_all", zb, None, big["T_src"], f"{big['group']}/{big['member']}_r{big['rep']}")
    quote("T_measured/largest_offset_all_value", big["T_measured"][0], big["T_measured"][1], big["T_src"])
    for r in rows:
        if r["member"] == "B20":
            zr = (r["T_measured"][0] - 1) / r["T_measured"][1]
            print(f"  B20 {r['group']}/r{r['rep']}: T = {r['T_measured'][0]:.5f} +- {r['T_measured'][1]:.5f}, z = {zr:+.1f}")
            quote(f"T_measured/z_from_1/{r['group']}/B20_r{r['rep']}", zr, None, r["T_src"])
    quote("T_measured/rms_z_from_1", float(np.sqrt((z**2).mean())), None, "results/christmas2026/runs/C_hex*/*.json")


def table_inputs(inputs: dict) -> None:
    print("\n### Table 4.1 Brokaw inputs (pooled B_emd, jackknife over 7 replicas; x_D error from replica scatter)\n")
    print("| member | lambda_0 | lambda_R | lambda_eq | D_12 | k_d (1e-3) | K | x_D | n_s | dH implied by lambda_R | tau_chem | ell_D = sqrt(D_12 tau_chem) | ell (Brokaw) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, inp in inputs.items():
        p = transport(central(inp))
        band = inp["band"][120]
        def pm(k):
            c, lo, hi, sd = band[k]
            return "inf" if not math.isfinite(c) else f"{c:.0f} ± {sd:.0f}"
        kd, kde = inp["k_d"]
        print(f"| {m} | {f(*inp['lambda_0'])} | {f(*inp['lambda_R'])} | {f(*inp['lambda_eq'])} | "
              f"{f(*inp['D_12'], 2)} | {kd * 1e3:.4f} ± {kde * 1e3:.4f} | {f(*inp['K_bound'], 2)} | "
              f"{f(*inp['x_D'], 4)} | {p.ns:.5f} | {p.dH:.2f} | {pm('tau_chem')} | {pm('ell_D')} | {pm('ell')} |")
        for k in ("lambda_0", "lambda_R", "lambda_eq", "D_12", "k_d", "K_bound", "x_D"):
            quote(f"brokaw_input/{m}/{k}", inp[k][0], inp[k][1], inp["src"],
                  "error: replica s.e. from runs/B_emd (pooled jackknife s.e. is 0)" if k == "x_D" else "")
        quote(f"brokaw_input/{m}/n_s", p.ns, None, inp["src"] + " + inputs/B_emd", "rho/(1+x_D)")
        quote(f"brokaw_input/{m}/dH_implied", p.dH, None, inp["src"], "Butler-Brokaw dH implied by lambda_R")
        for k in ("tau_chem", "ell_D", "ell"):
            c, lo, hi, sd = band[k]
            quote(f"chem/{m}/{k}", c if math.isfinite(c) else None, sd if math.isfinite(c) else None,
                  inp["src"], f"sampling, {N_SAMPLES} draws" if math.isfinite(c) else "frozen: infinite")


def table_prediction(inputs: dict, comb: dict) -> None:
    print("\n### Table 4.4 Brokaw continuum cell vs HEX (prediction: central ± sd over input samples)\n")
    print("| member | Lz | phi = (Lz/4)/ell | Da | lambda* two-plate | pred. interior | HEX interior | z | pred. e2e_edge | HEX e2e_edge | z | pred. dx_bound/dzeta (1e-5) | HEX dx_bound/dzeta (1e-5) | z |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, inp in inputs.items():
        for lz in THEORY_LZ:
            b = inp["band"][lz]
            row = comb.get((next((g for g, L in GROUPS.items() if L == lz), ""), m))
            cells = [f"{b['phi'][0]:.2f}", f"{b['Da'][0]:.2f}", f"{b['lambda_star'][0]:.3f}"]
            for q, scale in (("lambda_interior", 1), ("lambda_e2e_edge", 1), ("dx_bound_dzeta", 1e5)):
                c, _, _, sd = b[q]
                cells.append(f"{c * scale:.3f} ± {sd * scale:.3f}" if scale == 1 else f"{c * scale:.1f} ± {sd * scale:.1f}")
                quote(f"brokaw_pred/{m}/Lz{lz}/{q}", c, sd, inp["src"], f"brokaw.hex_view, {N_SAMPLES} samples")
                if row:
                    mu, e = row[q][0], row[q][1]
                    z = (mu - c) / math.hypot(e, sd)
                    cells += [f"{mu * scale:.3f} ± {e * scale:.3f}" if scale == 1 else f"{mu * scale:.1f} ± {e * scale:.1f}",
                              f"{z:+.1f}"]
                    quote(f"hex_vs_brokaw_z/{m}/Lz{lz}/{q}", z, None,
                          f"results/christmas2026/hex/*/{m}_r*.json + {inp['src']}")
                else:
                    cells += ["–", ""]
            for k in ("phi", "Da", "lambda_star"):
                quote(f"brokaw_pred/{m}/Lz{lz}/{k}", b[k][0], b[k][3], inp["src"])
            print(f"| {m} | {lz} | " + " | ".join(cells) + " |")


def table_enhancement(inputs: dict, comb: dict) -> None:
    """Reactive increment against the frozen control in the same box:
    measured lambda(member) - lambda(B20), predicted cell(member) - lambda_0(member)."""
    print("\n### Table 4.5 reactive increment over B20 in the same box\n")
    print("| Lz | member | estimator | HEX member - B20 | predicted cell - lambda_0 | z |")
    print("|---|---|---|---|---|---|")
    b20w = wmean([comb[(g, "B20")]["lambda_interior"][:2] for g in B20_BOXES])
    for g, lz in GROUPS.items():
        has_b20 = (g, "B20") in comb
        for m in MEMBERS[:-1]:
            if (g, m) not in comb:
                continue
            # without B20 in the box: interior only, against the B20 weighted
            # mean over 120-480 (the B20 end-to-end values depend on Lz)
            for q in ("lambda_interior", "lambda_e2e_edge") if has_b20 else ("lambda_interior",):
                a = comb[(g, m)][q]
                b = comb[(g, "B20")][q] if has_b20 else b20w
                d, de = a[0] - b[0], math.hypot(a[1], b[1])
                c, _, _, sd = inputs[m]["band"][lz][q]
                pred = c - inputs[m]["lambda_0"][0]
                psd = math.hypot(sd, inputs[m]["lambda_0"][1])   # upper bound: c and lambda_0 correlated
                z = (d - pred) / math.hypot(de, psd)
                lab = f"{lz}" if has_b20 else f"{lz} (B20: weighted mean 120-480)"
                print(f"| {lab} | {m} | {q} | {d:+.3f} ± {de:.3f} | {pred:+.3f} ± {psd:.3f} | {z:+.1f} |")
                quote(f"increment/{m}/Lz{lz}/{q}/hex", d, de, f"results/christmas2026/hex/{g}/*.json"
                      + ("" if has_b20 else " + results/christmas2026/hex/C_hex{120,240,480}/B20_r*.json"),
                      "" if has_b20 else "no B20 run at this Lz: B20 weighted mean over 120-480")
                quote(f"increment/{m}/Lz{lz}/{q}/z", z, None, f"results/christmas2026/hex/{g}/*.json + {inputs[m]['src']}")
                quote(f"increment/{m}/Lz{lz}/{q}/pred", pred, psd, inputs[m]["src"],
                      "error neglects the correlation of cell and lambda_0 (conservative)")


def b20_flatness(comb: dict, inputs: dict) -> None:
    print("\nB20 (frozen) against lambda_0 of B_emd B20:")
    l0, l0e = inputs["B20"]["lambda_0"]
    for q in ESTIMATORS:
        pts = [(GROUPS[g], comb[(g, "B20")][q]) for g in GROUPS if (g, "B20") in comb]
        v = np.array([p[1][0] for p in pts])
        e = np.array([p[1][1] for p in pts])
        w = 1 / e**2
        mean = float((w * v).sum() / w.sum())
        merr = float(1 / math.sqrt(w.sum()))
        chi2 = float((w * (v - mean) ** 2).sum())
        z = (mean - l0) / math.hypot(merr, l0e)
        print(f"  {q}: weighted mean over Lz {[p[0] for p in pts]} = {mean:.3f} ± {merr:.3f}, "
              f"chi2 {chi2:.2f} for {len(v) - 1} dof; vs lambda_0 {l0:.3f} ± {l0e:.3f}: z = {z:+.1f}")
        quote(f"B20/{q}/weighted_mean_over_Lz", mean, merr, "results/christmas2026/hex/C_hex{120,240,480}/B20_r*.json")
        quote(f"B20/{q}/chi2_flat", chi2, None, "results/christmas2026/hex/C_hex{120,240,480}/B20_r*.json",
              f"{len(v) - 1} degrees of freedom")
        quote(f"B20/{q}/z_vs_lambda0", z, None, inputs["B20"]["src"])


def linear_response(comb: dict) -> None:
    print("\n### Table 4.3 linear response: C_hex240_flux2 (F = 1e-3) vs C_hex240 (F = 5e-4)\n")
    print("| member | quantity | F = 5e-4 | F = 1e-3 | ratio (expected 1 for lambda, 2 for gradients) | z of difference from linear |")
    print("|---|---|---|---|---|---|")
    for m in ("B7", "B20"):
        a, b = comb[("C_hex240", m)], comb[(FLUX2, m)]
        for q in ESTIMATORS + ["dx_bound_dzeta", "x_cold_minus_hot"]:
            expect = 2.0 if q in ("dx_bound_dzeta", "x_cold_minus_hot") else 1.0
            va, ea = a[q][0], a[q][1]
            vb, eb = b[q][0], b[q][1]
            z = (vb - expect * va) / math.hypot(eb, expect * ea)
            sc = 1e5 if q == "dx_bound_dzeta" else 1
            if expect == 1.0:     # ratios only where the denominator is well away from zero
                ratio = vb / va
                rerr = abs(ratio) * math.hypot(ea / va, eb / vb)
                rtxt = f"{ratio:.2f} ± {rerr:.2f}"
                quote(f"linear_response/{m}/{q}/ratio", ratio, rerr,
                      f"results/christmas2026/hex/C_hex240{{,_flux2}}/{m}_r*.json")
                quote(f"linear_response/{m}/{q}/ratio_2sigma_bound", abs(1 - ratio) + 2 * rerr, None,
                      f"results/christmas2026/hex/C_hex240{{,_flux2}}/{m}_r*.json",
                      "largest relative departure from linear response allowed at 2 sigma")
            else:
                rtxt = "– (denominator compatible with 0)"
            print(f"| {m} | {q}{' (1e-5)' if sc != 1 else ''} | {va * sc:.4g} ± {ea * sc:.2g} | {vb * sc:.4g} ± {eb * sc:.2g} | "
                  f"{rtxt} | {z:+.1f} |")
            quote(f"linear_response/{m}/{q}/z", z, None,
                  f"results/christmas2026/hex/C_hex240{{,_flux2}}/{m}_r*.json", f"vb - {expect:g} va over combined error")


# ----------------------------------------------------------------------
# Controls and sensitivities (review items: B10, composition, T, k_d)
# ----------------------------------------------------------------------

def wmean(vals: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Weighted mean, its error and chi^2 against a constant."""
    v = np.array([a for a, _ in vals])
    w = 1.0 / np.array([b for _, b in vals]) ** 2
    m = float((w * v).sum() / w.sum())
    return m, float(1.0 / math.sqrt(w.sum())), float((w * (v - m) ** 2).sum())


def frozen_like_members(comb: dict, inputs: dict) -> None:
    """B10 is nearly frozen in the campaign boxes (phi <= 0.7 up to 480):
    a second check of the interior estimator besides B20; and every member
    at Lz = 120 against its own Green-Kubo lambda_0."""
    src = "results/christmas2026/hex/C_hex{120,240,480}/{B10,B20}_r*.json"
    print("\nNearly frozen B10 and the absolute level at Lz = 120:")
    boxes = ("C_hex120", "C_hex240", "C_hex480")
    b10 = wmean([comb[(g, "B10")]["lambda_interior"][:2] for g in boxes])
    b20 = wmean([comb[(g, "B20")]["lambda_interior"][:2] for g in boxes])
    l0, l0e = inputs["B10"]["lambda_0"]
    z = (b10[0] - l0) / math.hypot(b10[1], l0e)
    d, de = b10[0] - b20[0], math.hypot(b10[1], b20[1])
    print(f"  B10 lambda_interior weighted mean 120-480: {b10[0]:.3f} +- {b10[1]:.3f} (chi2 {b10[2]:.1f}, 2 dof);"
          f" lambda_0(B10) {l0:.3f} +- {l0e:.3f}: z = {z:+.1f}; B10 - B20 = {d:+.3f} +- {de:.3f} ({d / de:+.1f} sigma)")
    quote("B10/lambda_interior/weighted_mean_120_480", b10[0], b10[1], src, f"chi2 {b10[2]:.2f} for 2 dof")
    quote("B10/lambda_interior/z_vs_lambda0", z, None, src + " + " + inputs["B10"]["src"])
    quote("B10_minus_B20/lambda_interior/weighted_means_120_480", d, de, src)
    chi2 = 0.0
    for g, lz in GROUPS.items():
        if (g, "B10") in comb:
            mu, e = comb[(g, "B10")]["lambda_interior"][:2]
            c, _, _, sd = inputs["B10"]["band"][lz]["lambda_interior"]
            chi2 += ((mu - c) / math.hypot(e, sd)) ** 2
    print(f"  B10 against its own cell prediction, 4 boxes: chi2 {chi2:.1f} for 4 dof")
    quote("B10/lambda_interior/chi2_vs_cell_4_boxes", chi2, None, src.replace("{120,240,480}", "*"), "4 dof")
    for m in MEMBERS:
        mu, e = comb[("C_hex120", m)]["lambda_interior"][:2]
        l0, l0e = inputs[m]["lambda_0"]
        print(f"  Lz 120 {m}: lambda_interior - lambda_0 = {mu - l0:+.3f} +- {math.hypot(e, l0e):.3f}")
        quote(f"Lz120/{m}/lambda_interior_minus_lambda0", mu - l0, math.hypot(e, l0e),
              f"results/christmas2026/hex/C_hex120/{m}_r*.json + {inputs[m]['src']}")


def composition_controls(comb: dict) -> None:
    """The frozen B20 also has x_cold > x_hot: combined excess, members
    minus B20 in the same box, and the Soret expectation (x_cold - x_hot
    independent of Lz at fixed F Lz, doubled at double flux)."""
    src = "results/christmas2026/hex/C_hex{120,240,480}/B20_r*.json"
    print("\nComposition controls (x_cold - x_hot):")
    b20 = wmean([comb[(g, "B20")]["x_cold_minus_hot"][:2] for g in ("C_hex120", "C_hex240", "C_hex480")])
    print(f"  B20 weighted mean 120-480: {b20[0]:.4f} +- {b20[1]:.4f} ({b20[0] / b20[1]:.1f} sigma), chi2 {b20[2]:.1f} for 2 dof")
    quote("B20/x_cold_minus_hot/weighted_mean_120_480", b20[0], b20[1], src, f"chi2 {b20[2]:.2f} for 2 dof")
    fx, fxe = comb[(FLUX2, "B20")]["x_cold_minus_hot"][:2]
    zs = (fx - 2 * b20[0]) / math.hypot(fxe, 2 * b20[1])
    print(f"  Soret expectation at double flux: 2 x {b20[0]:.4f} = {2 * b20[0]:.4f} +- {2 * b20[1]:.4f}; "
          f"measured {fx:.4f} +- {fxe:.4f}: z = {zs:+.1f}")
    quote("B20/x_cold_minus_hot/flux2_vs_soret_expectation_z", zs, None,
          "results/christmas2026/hex/C_hex240_flux2/B20_r*.json + " + src, "Soret: doubled at double flux")
    for g in list(GROUPS) + [FLUX2]:
        if (g, "B20") not in comb:
            continue
        for m in MEMBERS[:-1]:
            if (g, m) not in comb:
                continue
            a, b = comb[(g, m)]["x_cold_minus_hot"], comb[(g, "B20")]["x_cold_minus_hot"]
            d, de = a[0] - b[0], math.hypot(a[1], b[1])
            print(f"  {g} {m} - B20: {d:+.4f} +- {de:.4f} ({d / de:+.1f} sigma)")
            quote(f"x_cold_minus_hot/{g}/{m}_minus_B20", d, de, f"results/christmas2026/hex/{g}/{{{m},B20}}_r*.json")


def lambda_r_bb(inputs: dict, geos: dict) -> None:
    """lambda_R (Green-Kubo) against lambda_R(BB) (Butler-Brokaw with the
    family dH), and the B7 prediction with lambda_R(BB)."""
    print("\nlambda_R / lambda_R(BB):")
    for m in MEMBERS:
        (a, ae), (b, be) = inputs[m]["lambda_R"], inputs[m]["lambda_R_BB"]
        r, re = a / b, a / b * math.hypot(ae / a, be / b)
        print(f"  {m}: {r:.3f} +- {re:.3f} (errors as if independent)")
        quote(f"lambda_R_over_lambda_R_BB/{m}", r, re, inputs[m]["src"], "errors combined as independent (upper bound)")
    for m in ("B6.5", "B7"):
        v = central(inputs[m])
        v["lambda_R"] = inputs[m]["lambda_R_BB"][0]
        for lz in (120, 240, 480):
            c = predict(v, lz, geos[lz])["lambda_interior"] - v["lambda_0"]
            print(f"  {m} Lz {lz}: predicted interior increment with lambda_R(BB) {c:+.3f} "
                  f"(with lambda_R {inputs[m]['band'][lz]['lambda_interior'][0] - v['lambda_0']:+.3f})")
            quote(f"increment/{m}/Lz{lz}/lambda_interior/pred_with_lambda_R_BB", c, None, inputs[m]["src"], "central inputs")


def arrhenius_ea(member: str) -> tuple[float, float, str]:
    """E_a of k_d from pooled A_thermo (T >= 0.95): weighted fit of ln k_d
    against 1/T. Only B6.5, B7, B8 have A_thermo runs."""
    xs, ys, ss = [], [], []
    for T in ("0.95", "1.0", "1.05", "1.1"):
        q = load_json(RES / "pooled" / "A_thermo" / f"A_thermo__{member}__Temperature{T}.json")["quantities"]
        xs.append(1.0 / q["T"]["value"])
        ys.append(math.log(q["k_d"]["value"]))
        ss.append(q["k_d"]["se"] / q["k_d"]["value"])
    a = np.vstack([np.ones(len(xs)), xs]).T / np.array(ss)[:, None]
    cov = np.linalg.inv(a.T @ a)
    coef = cov @ a.T @ (np.array(ys) / np.array(ss))
    return float(-coef[1]), float(math.sqrt(cov[1, 1])), f"results/christmas2026/pooled/A_thermo/A_thermo__{member}__Temperature*.json"


def at_temperature(v: dict, T: float, du: float, ea: float) -> dict:
    """Inputs moved from T = 1 to T at the fixed total density of the HEX
    box (sensitivity estimate, not a measurement): K by van 't Hoff with
    the family dU, x_D from K at fixed rho, k_d by Arrhenius, lambda_0 and
    D_12 proportional to sqrt(T) (dilute-gas scaling, assumed), lambda_R
    by Butler-Brokaw with the same dH (so lambda_R ~ D_12 n_s X(x_D) / T^2)."""
    w = dict(v)
    rho, x = v["rho"], v["x_D"]
    ns = rho / (1.0 + x)
    k1 = x * ns / ((1.0 - x) * ns) ** 2
    k = k1 * math.exp(-du * (1.0 / T - 1.0))
    n_m = (-1.0 + math.sqrt(1.0 + 8.0 * k * rho)) / (4.0 * k)
    n_d = k * n_m**2
    w["x_D"] = n_d / (n_m + n_d)
    w["k_d"] = v["k_d"] * math.exp(-ea * (1.0 / T - 1.0))
    w["lambda_0"] = v["lambda_0"] * math.sqrt(T)
    w["D_12"] = v["D_12"] * math.sqrt(T)
    dh = transport(v).dH
    p = transport(w)
    w["lambda_R"] = p.ns * w["D_12"] * p.X * dh**2 / T**2
    w["T"] = T
    return w


def temperature_sensitivity(inputs: dict, comb: dict, geos: dict) -> None:
    """Predicted interior increment over B20 evaluated at the measured
    mean temperature of each cell instead of T = 1."""
    fam = {r["name"]: r for r in load_json(ROOT / "data" / "family_geometry.json")["rows"]}
    ea = {m: arrhenius_ea(m) for m in ("B6.5", "B7", "B8")}
    for m, (e, ee, src) in ea.items():
        print(f"\nE_a(k_d) {m} from A_thermo (T >= 0.95): {e:.2f} +- {ee:.2f}")
        quote(f"E_a_kd/{m}", e, ee, src, "weighted fit of ln k_d vs 1/T, T = 0.95-1.1")
    ea["B10"] = ea["B8"]          # no A_thermo runs for B10: B8 value assumed
    print("\n### Table 4.7 temperature sensitivity of the predicted interior increment (central inputs)\n")
    print("| Lz | member | T (member, mean of replicas) | T (B20) | dln lambda_R/dT | dln k_d/dT | pred. increment at T = 1 | at measured T, k_d kept at T = 1 | pred. increment at measured T | HEX member - B20 | z (at measured T) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for g, lz in GROUPS.items():
        if (g, "B20") not in comb:
            continue
        tb = comb[(g, "B20")]["T_measured"][0]
        for m in MEMBERS[:-1]:
            if (g, m) not in comb:
                continue
            tm = comb[(g, m)]["T_measured"][0]
            v = central(inputs[m])
            du, e = fam[m]["dU_vH_T1"], ea[m][0]
            h = 0.01
            lr = [at_temperature(v, 1 + s, du, e)["lambda_R"] for s in (-h, h)]
            dlr = (math.log(lr[1]) - math.log(lr[0])) / (2 * h)
            p1 = inputs[m]["band"][lz]["lambda_interior"][0] - v["lambda_0"]
            wt = at_temperature(v, tm, du, e)
            pt = predict(wt, lz, geos[lz])["lambda_interior"] - v["lambda_0"] * math.sqrt(tb)
            pk = predict(dict(wt, k_d=v["k_d"]), lz, geos[lz])["lambda_interior"] - v["lambda_0"] * math.sqrt(tb)
            a, b = comb[(g, m)]["lambda_interior"], comb[(g, "B20")]["lambda_interior"]
            d, de = a[0] - b[0], math.hypot(a[1], b[1])
            psd = math.hypot(inputs[m]["band"][lz]["lambda_interior"][3], inputs[m]["lambda_0"][1])
            z = (d - pt) / math.hypot(de, psd)
            print(f"| {lz} | {m} | {tm:.4f} | {tb:.4f} | {dlr:+.1f} | {e:+.1f} | {p1:+.3f} | {pk:+.3f} | {pt:+.3f} | {d:+.3f} ± {de:.3f} | {z:+.1f} |")
            sname = f"results/christmas2026/runs/{g}/*.json + {inputs[m]['src']} + data/family_geometry.json"
            quote(f"T_sensitivity/{m}/Lz{lz}/T_member", tm, comb[(g, m)]["T_measured"][1], f"results/christmas2026/runs/{g}/{m}_r*.json")
            quote(f"T_sensitivity/{m}/Lz{lz}/T_B20", tb, comb[(g, "B20")]["T_measured"][1], f"results/christmas2026/runs/{g}/B20_r*.json")
            quote(f"T_sensitivity/{m}/dlnlambdaR_dT", dlr, None, sname, "at fixed density, Butler-Brokaw scaling")
            quote(f"T_sensitivity/{m}/Lz{lz}/pred_increment_at_T", pt, psd, sname,
                  "sensitivity estimate (assumed sqrt(T) scaling of lambda_0, D_12; B10 uses E_a of B8)")
            quote(f"T_sensitivity/{m}/Lz{lz}/z_at_T", z, None, sname)
            quote(f"T_sensitivity/{m}/Lz{lz}/pred_increment_at_T_kd_fixed", pk, None, sname,
                  "only K, x_D, lambda_R, lambda_0, D_12 moved to T")


def geminate_sensitivity(inputs: dict, geos: dict) -> None:
    """If part of the dissociations re-associate geminately, the k_d that
    relaxes the composition is smaller than the counted one. Effective
    k_d = k_d / f with f = tau_int(N_D) / tau_chem from the B_emd runs
    (flagged estimates; section 02)."""
    print("\n### Table 4.8 sensitivity to an effective k_d = k_d / f (f = tau_int(N_D) / tau_chem, B_emd)\n")
    print("| member | f | Lz | ell | phi | lambda* two-plate | pred. interior increment (k_d) | pred. interior increment (k_d / f) |")
    print("|---|---|---|---|---|---|---|---|")
    for m in ("B6.5", "B7"):
        reps = sorted((RES / "runs" / "B_emd").glob(f"{m}_r*.json"))
        t = np.array([load_json(p)[0]["statics"]["ND_bound"]["tau"] for p in reps])
        tau = inputs[m]["band"][120]["tau_chem"][0]
        f, fe = t.mean() / tau, t.std(ddof=1) / math.sqrt(len(t)) / tau
        quote(f"geminate/{m}/f_tauint_over_tauchem", f, fe, f"results/christmas2026/runs/B_emd/{m}_r*.json",
              "tau_int(N_D) flagged > T/40 in the runs; estimator unreliable (section 02)")
        v = central(inputs[m])
        w = dict(v, k_d=v["k_d"] / f)
        for lz in (120, 240, 480, 960):
            pw = predict(w, lz, geos[lz])
            inc0 = inputs[m]["band"][lz]["lambda_interior"][0] - v["lambda_0"]
            inc1 = pw["lambda_interior"] - v["lambda_0"]
            print(f"| {m} | {f:.2f} ± {fe:.2f} | {lz} | {pw['ell']:.1f} | {pw['phi']:.2f} | {pw['lambda_star']:.3f} | {inc0:+.3f} | {inc1:+.3f} |")
            for k, val in (("ell", pw["ell"]), ("phi", pw["phi"]), ("lambda_star", pw["lambda_star"]),
                           ("pred_increment", inc1)):
                quote(f"geminate/{m}/Lz{lz}/{k}_with_kd_over_f", val, None, inputs[m]["src"], "central inputs, k_d / f")



def split_half_report(runs: dict, comb: dict, inputs: dict) -> None:
    """The runs that reached hex.py's split-half fallback (the two reruns):
    the conductivity implied by each half, lambda_h = F / |slope_h| (error
    F se_h / slope_h^2; the half errors use the tau_int of the whole-series
    residuals after removing a constant, a step and a trend, not the raw
    tau_int(slope) of the whole-run error, and are 2-3 times too small,
    section 4.6), the asymptote of the
    relaxation fit a + b exp(-t / tau1) (lambda at t -> infinity = F / |a|,
    an extrapolation), and the extension needed for hex.py's 3 tau1 rule
    (3 tau1 must leave MIN_KEEP_FRACTION = 1/3 of the run, so the run must
    be at least 4.5 tau1 long)."""
    import hex as hexmod
    keep = hexmod.MIN_KEEP_FRACTION
    print("\n### Split-half reruns (hex.py fallback): conductivity implied by each half\n")
    print("| run | blocks | tau1 | 3 tau1 / run | split-half z | lambda first half | lambda second half | "
          "second - first | second / first | lambda whole run | fit asymptote F/abs(a) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (g, m, rep), r in sorted(runs.items()):
        sh = r.get("split_half")
        if not sh or not str(r.get("skip_reason", "")).startswith("split-half"):
            continue
        name, src = f"{g}/{m}_r{rep}", r["src"]
        fl = r["flux_measured"]
        lam = []
        for h in ("first", "second"):
            sl, se = sh[h]
            lam.append((fl / abs(sl), fl * se / sl**2))
        d, de = lam[1][0] - lam[0][0], math.hypot(lam[0][1], lam[1][1])
        ratio = lam[1][0] / lam[0][0]
        rerr = ratio * math.hypot(lam[0][1] / lam[0][0], lam[1][1] / lam[1][0])
        fit = r["relaxation"]
        run_t = r["blocks_total"] * r["block_time"]
        asym = fl / abs(fit["a"])
        print(f"| {name} | {r['blocks_total']} | {fit['tau1']:.0f} | {3 * fit['tau1'] / run_t:.2f} | {sh['z']:+.2f} | "
              f"{f(*lam[0])} | {f(*lam[1])} | {d:+.3f} ± {de:.3f} | {ratio:.2f} ± {rerr:.2f} | "
              f"{f(*r['lambda_interior'])} | {asym:.3f} |")
        for i, h in enumerate(("first", "second")):
            quote(f"split_half/{name}/lambda_{h}_half", *lam[i], src,
                  "F/|mean interior slope of the half|; nominal half errors (tau_int of detrended whole-series residuals, 2-3 times too small)")
            quote(f"split_half/{name}/slope_{h}_half", *sh[h], src)
        quote(f"split_half/{name}/z", sh["z"], None, src, "hex.py split-half test")
        quote(f"split_half/{name}/lambda_second_minus_first", d, de, src)
        quote(f"split_half/{name}/lambda_second_over_first", ratio, rerr, src)
        quote(f"split_half/{name}/tau1", fit["tau1"], None, src, f"significance {fit['significance']:.1f}")
        quote(f"split_half/{name}/run_time", run_t, None, src)
        quote(f"split_half/{name}/fit_asymptote_lambda", asym, None, src,
              "F/|a| of the fit a + b exp(-t/tau1): an extrapolation beyond the run")
        quote(f"split_half/{name}/fit_start_lambda", fl / abs(fit["a"] + fit["b"]), None, src, "F/|a + b|")
        # extension for the 3 tau1 rule
        need = 3.0 * fit["tau1"] / (1.0 - keep)
        ext_min = need - run_t
        ext_rec = 1000.0 * math.ceil(3.0 * fit["tau1"] / 1000.0)
        summ = RES / "summaries" / g / f"{m}_r{rep}.json"
        wall = None
        if summ.exists():
            sm = load_json(summ)
            wall = sm["production_wall_seconds"] / run_t
        print(f"  {name}: 3 tau1 rule needs a run of >= {need:.0f} (extension >= {ext_min:.0f}); "
              f"extension by 3 tau1 rounded up = {ext_rec:.0f} -> run {run_t + ext_rec:.0f}, "
              f"window after a 3 tau1 skip {run_t + ext_rec - 3 * fit['tau1']:.0f}"
              + (f"; production speed {wall:.3f} s per time unit -> {ext_rec * wall / 3600:.1f} h" if wall else ""))
        quote(f"split_half/{name}/run_needed_for_3tau1_rule", need, None, src, "3 tau1 / (1 - 1/3)")
        quote(f"split_half/{name}/extension_min", ext_min, None, src)
        quote(f"split_half/{name}/extension_recommended", ext_rec, None, src, "3 tau1 rounded up to 1000")
        quote(f"split_half/{name}/window_after_skip", run_t + ext_rec - 3 * fit["tau1"], None, src)
        if wall:
            quote(f"split_half/{name}/production_seconds_per_time_unit", wall, None, rel(summ))
            quote(f"split_half/{name}/extension_wall_hours", ext_rec * wall / 3600, None, rel(summ),
                  "same node speed as the original run, one core")
        # each half against the reference conductivities of the member
        lz = GROUPS.get(g)
        if lz in inputs[m]["band"]:
            c, _, _, sd = inputs[m]["band"][lz]["lambda_interior"]
            refs = (("Brokaw cell", c, sd), ("lambda_0", *inputs[m]["lambda_0"]),
                    ("lambda_eq", *inputs[m]["lambda_eq"]))
            for i, h in enumerate(("first", "second")):
                zz = [(lab, (lam[i][0] - v) / math.hypot(lam[i][1], e)) for lab, v, e in refs]
                print(f"  {name} {h} half {lam[i][0]:.3f} ± {lam[i][1]:.3f}: " +
                      ", ".join(f"z vs {lab} {z:+.1f}" for lab, z in zz))
                for lab, z in zz:
                    quote(f"split_half/{name}/lambda_{h}_half_z_vs_{lab.replace(' ', '_')}", z, None,
                          f"{src} + {inputs[m]['src']}")
        # The half errors come from detrended residuals (tau_int_blocks of the
        # split_half record), not from the raw series that sets the whole-run
        # error (tau_int_slope_blocks). Factor by which they are smaller than
        # sqrt(2) x the whole-run slope error implied by lambda_interior, and
        # the comparisons with the half errors scaled by 2 (synthetic
        # calibration, sd of z 1.9-2.4) and by that factor.
        lw, lwe = r["lambda_interior"]
        se_whole = fl * lwe / lw**2
        k_whole = math.sqrt(2.0) * se_whole / sh["first"][1]
        print(f"  {name}: half-error tau_int {sh['tau_int_blocks']:.2f} blocks (detrended) vs "
              f"tau_int(slope) {r['tau_int_slope_blocks']:.2f} (raw, whole run); sqrt(2) x whole-run slope "
              f"error {math.sqrt(2.0) * se_whole:.3g} = {k_whole:.2f} x half error {sh['first'][1]:.3g}; "
              f"split-half z / {k_whole:.2f} = {sh['z'] / k_whole:+.2f}")
        quote(f"split_half/{name}/tau_int_blocks_half_errors", sh["tau_int_blocks"], None, src,
              "from residuals after removing constant, step and trend")
        quote(f"split_half/{name}/half_error_factor_vs_whole_run", k_whole, None, src,
              "sqrt(2) x whole-run slope error (from lambda_interior) / half slope error")
        quote(f"split_half/{name}/z_scaled_by_whole_run_factor", sh["z"] / k_whole, None, src)
        if lz in inputs[m]["band"]:
            for kk, lab in ((2.0, "x2"), (k_whole, "x_whole_run_factor")):
                for i, h in enumerate(("first", "second")):
                    z = (lam[i][0] - c) / math.hypot(kk * lam[i][1], sd)
                    print(f"    {h} half vs Brokaw cell with half error x {kk:.2f}: z {z:+.2f}")
                    quote(f"split_half/{name}/lambda_{h}_half_z_vs_Brokaw_cell_err_{lab}", z, None,
                          f"{src} + {inputs[m]['src']}", f"half error scaled by {kk:.2f}")


def split_half_calibration(observed: dict) -> None:
    """Distribution of the split-half z on stationary synthetic runs (the
    slow-fluctuation generator of tools/test_hex.py, 120 blocks like the
    Lz = 960 run) for two correlation times of the fluctuation: overall and
    among the seeds that reach the fallback, how often |z| >= the observed
    |z| of each rerun."""
    import tempfile
    import hex as hexmod
    import test_hex
    print("\nSplit-half z on stationary synthetic runs (tools/test_hex.py generator, 120 blocks):")
    src = "tools/test_hex.py write_run (amp_sd 0.15, relax False, 120 blocks), seeds 1000-" + str(999 + CALIB_SEEDS)
    with tempfile.TemporaryDirectory() as tmp:
        for phi in CALIB_PHI:
            zs, fb, ti = [], [], []
            for seed in range(1000, 1000 + CALIB_SEEDS):
                d = Path(tmp) / f"p{phi}_{seed}"
                test_hex.write_run(d, seed, nblocks=120, amp_sd=0.15, amp_phi=phi, relax=False)
                r = hexmod.analyse(d)
                zs.append(r["split_half"]["z"])
                fb.append(r["skip_reason"].startswith("split-half"))
                ti.append(r["tau_int_slope_blocks"])
            sdz = float(np.std(zs, ddof=1))
            zs, fb = np.abs(np.array(zs)), np.array(fb)
            print(f"  phi {phi}: median tau_int(slope) {np.median(ti):.1f} blocks, sd of z {sdz:.2f}; "
                  f"P(|z| >= 3) {np.mean(zs >= 3):.3f}; "
                  f"reach fallback {fb.sum()} of {len(zs)}")
            tag = f"split_half_calibration/phi{phi}"
            quote(f"{tag}/median_tau_int_slope_blocks", float(np.median(ti)), None, src)
            quote(f"{tag}/sd_z", sdz, None, src, "1 for a unit normal")
            quote(f"{tag}/fraction_abs_z_ge_3", float(np.mean(zs >= 3)), None, src)
            quote(f"{tag}/n_fallback", int(fb.sum()), None, src, f"of {len(zs)} seeds")
            for name, zobs in observed.items():
                a = float(np.mean(zs >= abs(zobs)))
                b = int((fb & (zs >= abs(zobs))).sum())
                print(f"    |z| >= {abs(zobs):.2f} ({name}): {a:.3f} of all seeds, {b} of {fb.sum()} "
                      f"fallback seeds ({b / max(1, fb.sum()):.2f})")
                quote(f"{tag}/{name}/fraction_all", a, None, src, f"|z| >= {abs(zobs):.2f}")
                quote(f"{tag}/{name}/fraction_of_fallback", b / max(1, fb.sum()), None, src,
                      f"{b} of {fb.sum()} seeds that reach the fallback")


def composition_vs_brokaw(comb: dict, inputs: dict) -> None:
    """Slab composition difference x_cold - x_hot against the Brokaw cell
    (which has no Soret term) for every reactive cell, and the member minus
    B20 in the same box (for Lz = 960, without a B20 run, minus the B20
    weighted mean over 120-480, which is compatible with a constant)."""
    b20w = wmean([comb[(g, "B20")]["x_cold_minus_hot"][:2] for g in B20_BOXES])
    print("\n### Table 4.9 slab composition difference x_cold - x_hot against the Brokaw cell\n")
    print("| Lz | member | HEX x_cold - x_hot | B20 reference | HEX - B20 | Brokaw cell | z (HEX - B20 vs cell) | z (HEX vs cell, no B20 subtracted) |")
    print("|---|---|---|---|---|---|---|---|")
    for g, lz in GROUPS.items():
        for m in MEMBERS[:-1]:
            if (g, m) not in comb:
                continue
            mu, e = comb[(g, m)]["x_cold_minus_hot"][:2]
            if (g, "B20") in comb:
                bv, be = comb[(g, "B20")]["x_cold_minus_hot"][:2]
                blab = f"{bv:.4f} ± {be:.4f}"
            else:
                bv, be = b20w[:2]
                blab = f"{bv:.4f} ± {be:.4f} (weighted mean 120-480)"
            c, _, _, sd = inputs[m]["band"][lz]["x_cold_minus_hot"]
            d, de = mu - bv, math.hypot(e, be)
            z1 = (d - c) / math.hypot(de, sd)
            z2 = (mu - c) / math.hypot(e, sd)
            print(f"| {lz} | {m} | {mu:.4f} ± {e:.4f} | {blab} | {d:+.4f} ± {de:.4f} | {c:.4f} ± {sd:.4f} | {z1:+.1f} | {z2:+.1f} |")
            src = f"results/christmas2026/hex/{g}/{m}_r*.json + {inputs[m]['src']}"
            quote(f"composition_vs_brokaw/{m}/Lz{lz}/pred_x_cold_minus_hot", c, sd, inputs[m]["src"],
                  "brokaw.hex_view slab means, x_D difference times 2/(1+x_D)^2")
            quote(f"composition_vs_brokaw/{m}/Lz{lz}/hex_minus_B20", d, de, src,
                  "" if (g, "B20") in comb else "B20 weighted mean over 120-480 (no B20 at this Lz)")
            quote(f"composition_vs_brokaw/{m}/Lz{lz}/z_minus_B20_vs_cell", z1, None, src)
            quote(f"composition_vs_brokaw/{m}/Lz{lz}/z_hex_vs_cell", z2, None, src, "no B20 subtracted")


COMPOSITION_TXT = RES / "composition" / "B_emd.txt"
COMMITTED_W = 20.0


def committed_fraction(path: Path, w: float) -> dict[str, tuple[float, int]]:
    """{member: (f_long(w), dissociations)} from the text output of
    tools/composition_relaxation.py (blocks '== member: ... N dissociations'
    followed by a table whose first column is w and second f_long)."""
    out: dict[str, tuple[float, int]] = {}
    member, n_diss = None, 0
    for line in path.read_text().splitlines():
        if line.startswith("== "):
            member = line[3:].split(":")[0].strip()
            n_diss = int(line.split(" dissociations")[0].rsplit(",", 1)[1])
            continue
        parts = line.split()
        if member and len(parts) >= 2 and parts[0].replace(".", "", 1).isdigit():
            if float(parts[0]) == w:
                out[member] = (float(parts[1]), n_diss)
    return out


def committed_rate_comparison(inputs: dict, geos: dict) -> None:
    """Brokaw predictions with the committed dissociation rate
    k_d,eff = f_long k_d: about 80 % of the counted bonds live less than a
    few time units (median 0.5) and do not change the composition on the
    scale of the HEX boxes (tools/composition_relaxation.py on the B_emd
    runs, results/christmas2026/composition/B_emd.txt). f_long is the
    fraction of dissociations whose bond lived at least COMMITTED_W
    (binomial error, propagated by redrawing f_long with the other inputs
    held at their central values). Compared with the measured increments
    over B20 and the B20-subtracted composition difference (Tables 4.4 and
    4.9, quoted earlier in this script)."""
    frac = committed_fraction(COMPOSITION_TXT, COMMITTED_W)
    qv = {q["name"]: q for q in QUOTED}
    rng = np.random.default_rng(SEED + 11)
    print(f"\n### Table 4.11 Brokaw cell with the counted k_d and with the committed k_d,eff = f_long k_d "
          f"(bonds living at least {COMMITTED_W:g})\n")
    print("| member | f_long | Lz | ell counted / committed | interior increment: HEX | pred. counted | z | pred. committed | z | "
          "x_cold - x_hot minus B20: HEX | pred. counted | z | pred. committed | z |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in ("B6.5", "B7", "B10"):
        f, n = frac[m]
        fe = math.sqrt(f * (1 - f) / n)
        quote(f"committed/{m}/f_long_w{COMMITTED_W:g}", f, fe, rel(COMPOSITION_TXT), "binomial error")
        v = central(inputs[m])
        for lz in (120, 240, 480, 960):
            name_i = f"increment/{m}/Lz{lz}/lambda_interior/hex"
            name_c = f"composition_vs_brokaw/{m}/Lz{lz}/hex_minus_B20"
            if name_i not in qv:
                continue
            p0 = predict(v, lz, geos[lz])
            p1 = predict(dict(v, k_d=v["k_d"] * f), lz, geos[lz])
            draws = [predict(dict(v, k_d=v["k_d"] * rng.normal(f, fe)), lz, geos[lz]) for _ in range(40)]
            inc0 = p0["lambda_interior"] - v["lambda_0"]
            inc1 = p1["lambda_interior"] - v["lambda_0"]
            inc0_sd = inputs[m]["band"][lz]["lambda_interior"][3]
            inc1_sd = math.hypot(inc0_sd, float(np.std([d["lambda_interior"] for d in draws], ddof=1)))
            x0, x0_sd = p0["x_cold_minus_hot"], inputs[m]["band"][lz]["x_cold_minus_hot"][3]
            x1 = p1["x_cold_minus_hot"]
            x1_sd = math.hypot(x0_sd, float(np.std([d["x_cold_minus_hot"] for d in draws], ddof=1)))
            hi, hie = qv[name_i]["value"], qv[name_i]["error"]
            hc, hce = qv[name_c]["value"], qv[name_c]["error"]
            zi0, zi1 = (hi - inc0) / math.hypot(hie, inc0_sd), (hi - inc1) / math.hypot(hie, inc1_sd)
            zc0, zc1 = (hc - x0) / math.hypot(hce, x0_sd), (hc - x1) / math.hypot(hce, x1_sd)
            print(f"| {m} | {f:.3f} ± {fe:.3f} | {lz} | {p0['ell']:.0f} / {p1['ell']:.0f} | {hi:+.3f} ± {hie:.3f} | "
                  f"{inc0:+.3f} | {zi0:+.1f} | {inc1:+.3f} ± {inc1_sd:.3f} | {zi1:+.1f} | {hc:+.4f} ± {hce:.4f} | "
                  f"{x0:.4f} | {zc0:+.1f} | {x1:.4f} ± {x1_sd:.4f} | {zc1:+.1f} |")
            src = f"{rel(COMPOSITION_TXT)} + {inputs[m]['src']}"
            for k, val, err in (("ell_committed", p1["ell"], None), ("pred_increment_committed", inc1, inc1_sd),
                                ("z_increment_committed", zi1, None), ("pred_x_cold_minus_hot_committed", x1, x1_sd),
                                ("z_composition_committed", zc1, None)):
                quote(f"committed/{m}/Lz{lz}/{k}", val, err, src, f"k_d,eff = f_long(w = {COMMITTED_W:g}) k_d")


FOLLOWUP = ROOT / "results" / "hexconfirm2027" / "hex"
EXTENDED = RES / "hex" / "C_hex960" / "ext68000" / "B7_r0_skip12000.json"
FOLLOWUP_CELLS = (("B7", 480), ("B6.5", 480), ("B7", 960), ("B6.5", 960))


def committed_prediction(inp: dict, member: str, lz: float, geo: tuple, f: float, fe: float,
                         rng: np.random.Generator) -> dict:
    """Interior increment over lambda_0 and x_cold - x_hot of the Brokaw cell
    with the counted k_d (error: the input band) and with k_d,eff = f k_d
    (error: the band plus the binomial error of f, 40 draws)."""
    v = central(inp)
    p0, p1 = predict(v, lz, geo), predict(dict(v, k_d=v["k_d"] * f), lz, geo)
    draws = [predict(dict(v, k_d=v["k_d"] * rng.normal(f, fe)), lz, geo) for _ in range(40)]
    b = inp["band"][lz]
    i_sd, x_sd = b["lambda_interior"][3], b["x_cold_minus_hot"][3]
    return {"inc0": (p0["lambda_interior"] - v["lambda_0"], i_sd),
            "inc1": (p1["lambda_interior"] - v["lambda_0"],
                     math.hypot(i_sd, float(np.std([d["lambda_interior"] for d in draws], ddof=1)))),
            "x0": (p0["x_cold_minus_hot"], x_sd),
            "x1": (p1["x_cold_minus_hot"],
                   math.hypot(x_sd, float(np.std([d["x_cold_minus_hot"] for d in draws], ddof=1))))}


def followup_2027(runs: dict, comb: dict, inputs: dict, geos: dict) -> None:
    """Follow-up HEX runs of January 2027 (campaigns/hexconfirm2027.json,
    results/hexconfirm2027/) together with the christmas2026 runs of the same
    member and box. C_hex960/B7_r0 enters with its extension to 68000 and the
    first 12000 skipped (section 4.6b). Increments and composition
    differences are taken against the B20 weighted means over 120-480
    (B20 does not depend on Lz). Pooled values: plain mean over replicas;
    error = the larger of the propagated error and the replica standard
    error; chi2_rep (about the weighted mean) tests whether the replicas
    agree within their errors."""
    b20 = wmean([comb[(g, "B20")]["lambda_interior"][:2] for g in B20_BOXES])
    b20x = wmean([comb[(g, "B20")]["x_cold_minus_hot"][:2] for g in B20_BOXES])
    frac = committed_fraction(COMPOSITION_TXT, COMMITTED_W)
    rng = np.random.default_rng(SEED + 13)
    reps: dict = {cell: [] for cell in FOLLOWUP_CELLS}
    for (m, lz) in FOLLOWUP_CELLS:
        g = f"C_hex{lz}"
        for r in replicas(runs, g, m):
            if (g, m) == ("C_hex960", "B7"):
                continue
            reps[(m, lz)].append((f"{g}/{m}_r{r['rep']}", r))
        if (m, lz) == ("B7", 960):
            reps[(m, lz)].append(("C_hex960/B7_r0 (68000, skip 12000)", load_json(EXTENDED)[0]))
        for js in sorted((FOLLOWUP / f"D_hex{lz}").glob(f"{m}_r*.json")):
            reps[(m, lz)].append((f"D_hex{lz}/{js.stem}", load_json(js)[0]))
    print(f"\n### Table 4.12 follow-up HEX runs (January 2027) and earlier runs of the same box\n")
    print(f"B20 reference (weighted mean 120-480): lambda_interior {b20[0]:.3f} ± {b20[1]:.3f}, "
          f"x_cold - x_hot {b20x[0]:.4f} ± {b20x[1]:.4f}\n")
    print("| member | Lz | run | split-half z | lambda_interior | increment over B20 | x_cold - x_hot minus B20 |")
    print("|---|---|---|---|---|---|---|")
    pooled = {}
    for (m, lz), lst in reps.items():
        incs, xs = [], []
        for name, r in lst:
            li, lie = r["lambda_interior"]
            dx = r["x_bound_cold"][0] - r["x_bound_hot"][0]
            dxe = math.hypot(r["x_bound_cold"][1], r["x_bound_hot"][1])
            incs.append((li - b20[0], lie)); xs.append((dx - b20x[0], dxe))
            z = r.get("split_half", {}).get("z")
            print(f"| {m} | {lz} | {name} | {'' if z is None else f'{z:+.2f}'} | {li:.3f} ± {lie:.3f} | "
                  f"{li - b20[0]:+.3f} ± {lie:.3f} | {dx - b20x[0]:+.4f} ± {dxe:.4f} |")
            quote(f"followup/{m}/Lz{lz}/{name}/lambda_interior", li, lie,
                  str(r.get("run", name)), "hex.py --skip auto unless stated")
        pooled[(m, lz)] = (incs, xs)
    print("\n### Table 4.13 pooled increments and composition against the Brokaw cell (counted and committed k_d)\n")
    print("| member | Lz | runs | increment (pooled) | chi2_rep / dof | pred. counted | z | pred. committed | z | "
          "composition (pooled) | chi2_rep / dof | pred. counted | z | pred. committed | z |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (m, lz), (incs, xs) in pooled.items():
        f, n = frac[m]
        pr = committed_prediction(inputs[m], m, lz, geos[lz], f, math.sqrt(f * (1 - f) / n), rng)
        row = []
        for vals, ref_err, k0, k1 in ((incs, b20[1], "inc0", "inc1"), (xs, b20x[1], "x0", "x1")):
            v = np.array([a for a, _ in vals]); s = np.array([b for _, b in vals])
            mean = float(v.mean())
            prop = float(math.sqrt((s ** 2).sum()) / len(v))
            scat = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
            err = math.hypot(max(prop, scat), ref_err)
            chi2 = wmean(vals)[2] if len(v) > 1 else 0.0   # about the weighted mean
            z0 = (mean - pr[k0][0]) / math.hypot(err, pr[k0][1])
            z1 = (mean - pr[k1][0]) / math.hypot(err, pr[k1][1])
            row.append((mean, err, chi2, len(v) - 1, pr[k0], z0, pr[k1], z1))
            tag = "increment" if k0 == "inc0" else "composition"
            src = f"{rel(FOLLOWUP)} + {rel(RES / 'hex')}"
            quote(f"followup/{m}/Lz{lz}/{tag}/pooled", mean, err, src,
                  f"{len(v)} runs; error max(propagated, replica SE) with the B20 reference error")
            quote(f"followup/{m}/Lz{lz}/{tag}/chi2_rep", chi2, None, src, f"{len(v) - 1} dof")
            quote(f"followup/{m}/Lz{lz}/{tag}/z_counted", z0, None, src)
            quote(f"followup/{m}/Lz{lz}/{tag}/z_committed", z1, None, src)
            quote(f"followup/{m}/Lz{lz}/{tag}/pred_committed", pr[k1][0], pr[k1][1], inputs[m]["src"])
        cells = []
        for (mean, err, chi2, dof, p0, z0, p1, z1), fmt in zip(row, ("{:+.3f}", "{:+.4f}")):
            cells += [f"{fmt.format(mean)} ± {fmt.format(err).lstrip('+')}", f"{chi2:.1f} / {dof}",
                      fmt.format(p0[0]), f"{z0:+.1f}", f"{fmt.format(p1[0])} ± {fmt.format(p1[1]).lstrip('+')}", f"{z1:+.1f}"]
        print(f"| {m} | {lz} | {len(incs)} | " + " | ".join(cells) + " |")


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def logx(ax, ticks) -> None:
    """Logarithmic Lz axis labelled only at `ticks`."""
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(x) for x in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def fig_lambda(comb: dict, runs: dict, inputs: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey="row")
    lzs = np.array(THEORY_LZ, float)
    for j, m in enumerate(MEMBERS):
        inp = inputs[m]
        for i, q in enumerate(("lambda_interior", "lambda_e2e_edge")):
            ax = axes[i, j]
            seen_single = seen_mean = False
            c = np.array([inp["band"][lz][q][0] for lz in THEORY_LZ])
            lo = np.array([inp["band"][lz][q][1] for lz in THEORY_LZ])
            hi = np.array([inp["band"][lz][q][2] for lz in THEORY_LZ])
            ax.fill_between(lzs, lo, hi, color=COLORS[m], alpha=0.2, lw=0)
            ax.plot(lzs, c, "-", color=COLORS[m], label="Brokaw cell (same estimator)")
            ls = np.array([inp["band"][lz]["lambda_star"][0] for lz in THEORY_LZ])
            ax.plot(lzs, ls, ":", color=COLORS[m], label="Brokaw two-plate lambda*(Lz/4)")
            refs = [(inp["lambda_0"], "lambda_0 (GK)", "--")]
            if inp["k_d"][0] > 0:      # a frozen gas (k_d = 0) never reaches lambda_eq
                refs.append((inp["lambda_eq"], "lambda_eq (GK)", "-."))
            for val, lab, sty in refs:
                ax.axhline(val[0], color="k", ls=sty, lw=0.8, label=lab)
                ax.axhspan(val[0] - val[1], val[0] + val[1], color="k", alpha=0.07, lw=0)
            for k, (g, lz) in enumerate(GROUPS.items()):
                for r in replicas(runs, g, m):
                    ax.errorbar(lz * (0.94 + 0.12 * r["rep"]), r[q][0], yerr=r[q][1], fmt="o", ms=3,
                                color=COLORS[m], alpha=0.35, capsize=2)
                if (g, m) in comb:
                    mu, e, _, n = comb[(g, m)][q]
                    single = n == 1
                    lab = None
                    if single and not seen_single:
                        lab, seen_single = "HEX, one replica only", True
                    elif not single and not seen_mean:
                        lab, seen_mean = "HEX mean of 2 replicas", True
                    ax.errorbar(lz, mu, yerr=e, fmt="D" if single else "s", ms=6, color=COLORS[m],
                                mfc="white" if single else COLORS[m], mec="k", capsize=3, label=lab)
                    if comb[(g, m)]["last_third"]:
                        ax.annotate("last third", (lz, mu), textcoords="offset points", xytext=(5, 5), fontsize=7)
                    for zb in comb[(g, m)]["borderline"]:
                        ax.annotate(f"borderline stationary\n(split-half z = {zb:+.1f})", (lz, mu),
                                    textcoords="offset points", xytext=(18, -48), fontsize=7,
                                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
                    if q == "lambda_interior":
                        # conductivity implied by each half of a borderline run
                        for r in replicas(runs, g, m):
                            if not borderline(r):
                                continue
                            fl = r["flux_measured"]
                            for h, mk in (("first", "^"), ("second", "v")):
                                sl, se = r["split_half"][h]
                                ax.errorbar(lz * 1.10, fl / abs(sl), yerr=fl * se / sl**2, fmt=mk, ms=5,
                                            color=COLORS[m], mfc="white", capsize=2, lw=0.8,
                                            label=f"{h} half of a borderline run")
            logx(ax, THEORY_LZ)
            ax.set_ylim(0.25, 1.25)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"{m}" + (" (frozen control)" if m == "B20" else ""))
            if i == 1:
                ax.set_xlabel("box length Lz (reduced units)")
            if j == 0:
                ax.set_ylabel(("interior fit lambda_interior" if q == "lambda_interior" else
                               "edge-to-edge lambda_e2e_edge") + "\n(reduced units)")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    h, lab = axes[0, 0].get_legend_handles_labels()
    for ax in axes[0, 1:]:       # the one-replica marker appears only in some columns
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    axes[0, 0].legend(h, lab, fontsize=7, loc="lower right")
    fig.suptitle("HEX thermal conductivity vs box length; faint circles: single replicas, squares: "
                 "mean of 2 replicas, open diamonds: one replica only; band: 16-84 % of input sampling",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "hex_lambda_vs_Lz.png", dpi=150)
    plt.close(fig)


def fig_composition(comb: dict, runs: dict, inputs: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    for m in MEMBERS:
        pts = [(lz, comb[(g, m)]["dx_bound_dzeta"]) for g, lz in GROUPS.items() if (g, m) in comb]
        off = 1 + 0.03 * (MEMBERS.index(m) - 1.5)
        ax.errorbar([p[0] * off for p in pts], [p[1][0] * 1e5 for p in pts],
                    yerr=[p[1][1] * 1e5 for p in pts], fmt="s", color=COLORS[m], capsize=3, label=f"{m} HEX")
        lz = np.array(THEORY_LZ, float)      # theory at the true Lz; only the data are offset
        ax.plot(lz, [inputs[m]["band"][L]["dx_bound_dzeta"][0] * 1e5 for L in THEORY_LZ],
                "-" if m != "B20" else "--", color=COLORS[m], lw=1.2 if m != "B20" else 2.0, zorder=3,
                label=f"{m} Brokaw cell" + (" (= 0, frozen)" if m == "B20" else ""))
        ax.fill_between(lz, [inputs[m]["band"][L]["dx_bound_dzeta"][1] * 1e5 for L in THEORY_LZ],
                        [inputs[m]["band"][L]["dx_bound_dzeta"][2] * 1e5 for L in THEORY_LZ],
                        color=COLORS[m], alpha=0.15, lw=0)
    ax.axhline(0, color="0.6", lw=0.5, zorder=1)
    logx(ax, THEORY_LZ)
    ax.set_xlabel("box length Lz (reduced units)")
    ax.set_ylabel("interior slope d x_bound / d zeta (1e-5 per reduced length)")
    ax.set_title("composition gradient (lines: Brokaw cell, F Lz = 0.12;\ndata offset by +-4.5 % in Lz for clarity)",
                 fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[1]
    b20w = wmean([comb[(g, "B20")]["x_cold_minus_hot"][:2] for g in B20_BOXES])
    ax.axhspan(b20w[0] - b20w[1], b20w[0] + b20w[1], color=COLORS["B20"], alpha=0.15, lw=0,
               label="B20 weighted mean 120-480 (± 1 se)")
    lz4 = np.array(THEORY_LZ[:4], float)
    for m in MEMBERS:
        pts = [(lz, comb[(g, m)]["x_cold_minus_hot"]) for g, lz in GROUPS.items() if (g, m) in comb]
        off = 1 + 0.03 * (MEMBERS.index(m) - 1.5)
        ax.errorbar([p[0] * off for p in pts], [p[1][0] for p in pts], yerr=[p[1][1] for p in pts],
                    fmt="o", color=COLORS[m], capsize=3, label=f"{m} HEX")
        if m != "B20":
            ax.plot(lz4, [inputs[m]["band"][L]["x_cold_minus_hot"][0] for L in THEORY_LZ[:4]], "-",
                    color=COLORS[m], lw=1.0, label=f"{m} Brokaw cell")
    ax.axhline(0, color="k", lw=0.7)
    logx(ax, THEORY_LZ[:4])
    ax.set_xlabel("box length Lz (reduced units)")
    ax.set_ylabel("x_bound(cold slab) - x_bound(hot slab)")
    ax.set_title("bound fraction: cold minus hot slab\n(lines: Brokaw cell, no Soret term; B20 cell = 0)", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[2]
    g = "C_hex480"
    for m in MEMBERS:
        for r in replicas(runs, g, m):
            ax.plot(r["zeta"], r["profile_x_bound"], "-" if r["rep"] == 0 else "--", color=COLORS[m],
                    lw=1, label=f"{m} r{r['rep']}")
    w = 480 / 20 / 2
    for e in (w, 240 - w):
        ax.axvline(e, color="k", lw=0.6, ls=":")
    ax.set_xlabel("distance from hot-slab centre zeta (reduced units)")
    ax.set_ylabel("bound fraction x_bound (folded profile)")
    ax.set_title("Lz = 480 profiles (single replicas, no per-bin errors)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "hex_composition.png", dpi=150)
    plt.close(fig)


def fig_linear_response(comb: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, m in zip(axes, ("B7", "B20")):
        for k, q in enumerate(ESTIMATORS):
            for dx, g, lab, mk in ((-0.12, "C_hex240", "F = 5e-4", "o"), (0.12, FLUX2, "F = 1e-3", "s")):
                mu, e = comb[(g, m)][q][:2]
                ax.errorbar(k + dx, mu, yerr=e, fmt=mk, color="C0" if g == "C_hex240" else "C3", capsize=4,
                            label=lab if k == 0 else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["interior", "edge-to-edge", "slab-mean"])
        ax.set_ylabel("conductivity (reduced units)")
        ax.set_title(f"{m}, Lz = 240: single vs double flux")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "hex_linear_response.png", dpi=150)
    plt.close(fig)


def fig_temperature(runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    rows = sorted([r for r in runs.values() if "T_measured" in r],
                  key=lambda r: (r["group"], MEMBERS.index(r["member"]), r["rep"]))
    for i, r in enumerate(rows):
        t, s, flag = r["T_measured"]
        ax.errorbar(i, t, yerr=s, fmt="o", color=COLORS[r["member"]], mfc="none" if "failed" in r else None,
                    capsize=2)
        if flag:
            ax.plot(i, t, "o", ms=12, mfc="none", mec="orange", mew=1.5)
        if "T_mean" in r:
            ax.plot(i, r["T_mean"], "x", color=COLORS[r["member"]])
    ax.axhline(1.0, color="k", lw=0.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[m], label=m) for m in MEMBERS]
    if any("failed" in r for r in rows):
        handles.append(Line2D([], [], marker="o", ls="", mfc="none", color="k", label="hex.py failed"))
    handles += [Line2D([], [], marker="o", ls="", ms=12, mfc="none", mec="orange", mew=1.5,
                       label="analyse.py FLAG tau_int > T/40"),
                Line2D([], [], marker="x", ls="", color="k", label="hex.py folded-profile <T>")]
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{r['group'].replace('C_hex', '')} {r['member']}_r{r['rep']}" for r in rows],
                       rotation=90, fontsize=7)
    ax.set_ylabel("mean temperature (reduced units)")
    ax.set_title("HEX runs: T_measured (circles, analyse.py, tau_int error"
                 + ("; open = hex.py failed" if any("failed" in r for r in rows) else "")
                 + ") and folded-profile <T> (crosses)", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "hex_temperature.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------

def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for r in runs.values():
        if "failed" not in r:
            r["margin"] = r["margin_length"]
    comb = combined_table(runs)
    for (g, m), row in comb.items():
        rep = replicas(runs, g, m)[0]
        row["bins"], row["margin"] = rep["bins"], rep["margin_length"]
    geos = {lz: theory_geometry(lz, comb) for lz in THEORY_LZ}
    rng = np.random.default_rng(SEED)
    inputs = {}
    for m in MEMBERS:
        inputs[m] = brokaw_inputs(m)
        inputs[m]["band"] = prediction_band(inputs[m], geos, rng)

    table_runs(runs)
    calib = table_combined(comb)
    table_temperature(runs)
    table_inputs(inputs)
    table_prediction(inputs, comb)
    table_enhancement(inputs, comb)
    b20_flatness(comb, inputs)
    linear_response(comb)
    frozen_like_members(comb, inputs)
    composition_controls(comb)
    lambda_r_bb(inputs, geos)
    temperature_sensitivity(inputs, comb, geos)
    geminate_sensitivity(inputs, geos)
    composition_vs_brokaw(comb, inputs)
    committed_rate_comparison(inputs, geos)
    followup_2027(runs, comb, inputs, geos)
    split_half_report(runs, comb, inputs)
    split_half_calibration({f"{g}/{m}_r{rep}": r["split_half"]["z"] for (g, m, rep), r in sorted(runs.items())
                            if str(r.get("skip_reason", "")).startswith("split-half")})
    jc = next(r for r in runs.values() if "failed" not in r)["jump_fraction_conduction"]
    quote("jump_fraction_conduction", jc, None, "results/christmas2026/hex/*/*.json", "pure conduction, uniform slab sources")
    print(f"\njump fraction of pure conduction: {jc:.4f}")
    print("theory geometries (bins, margin, flux):", {lz: (b, round(mg, 3), fl) for lz, (b, mg, fl) in geos.items()})

    fig_lambda(comb, runs, inputs)
    fig_composition(comb, runs, inputs)
    fig_linear_response(comb)
    fig_temperature(runs)
    OUT.write_text(json.dumps({"section": "04_hex", "generator": "tools/report/hex_finite_rate.py",
                               "n_samples": N_SAMPLES, "seed": SEED, "quantities": QUOTED}, indent=1))
    print(f"\nwrote {rel(OUT)} ({len(QUOTED)} numbers) and figures hex_*.png in {rel(FIG)}")


if __name__ == "__main__":
    main()
