#!/usr/bin/env python3
"""Self-tests of tools/analyse.py and tools/aggregate.py on synthetic data.

    python3 -I tools/test_analyse.py

Builds run output directories in a temporary directory, in the exact
layout rfmd writes (series.bin/.json, correlators.json,
correlators_segments.bin/.json, msd.json, input.used.json, events.csv),
from fluxes that are sums of Ornstein-Uhlenbeck processes with known
correlation times (6 and 10) and hence known Green-Kubo integrals, and
checks that the estimators recover them, while the estimators analyse.py
used before (fixed-window mean, single-lag Einstein-Helfand) do not.
Plain asserts; exits non-zero on the first failure.

Recovery is checked within 2 SE or 3 % (the run is long, 5e5 time units,
so that 3 % is about 2.5 SE: with some twenty checks at 2 SE alone a
random realisation would often fail one). That the new estimators are
unbiased and their errors honest is checked over many seeds by

    python3 -I tools/test_analyse.py --seeds 14

(runs half as long, about 4 s each): per quantity the mean deviation
must be within 3 standard errors of zero and the spread of deviation / SE
between 0.6 and 1.6 (not asserted for zeta_short_GK, a cross-check whose
segment jackknife error is not reliable: see analyse.gk_coefficients).

The bulk viscosity is checked on a run whose pressure has a slow
"chemical" part (tau 300, following N_D) on a mean 29 times its standard
deviation, as at production sizes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name: str):
    """Compile tools/<name>.py from source (never a cached .pyc, which can
    be stale after an edit within the same second)."""
    path = HERE / f"{name}.py"
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod   # dataclasses look the module up by name
    exec(compile(path.read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102 (our own file)
    return mod


AGG = _load("aggregate")
A = sys.modules["analyse"]   # loaded by aggregate.py: one module, one GKData class

CHECKS = 0


def check(cond: bool, what: str) -> None:
    global CHECKS
    assert cond, what
    CHECKS += 1
    print(f"  ok  {what}")


# ----------------------------------------------------------------------
# Synthetic signals
# ----------------------------------------------------------------------

H = 0.25                 # correlator sample interval (ObserveStride)
SERIES_EVERY = 2         # series stride 0.5
N_SAMPLES = 2_000_000    # run time 5e5
N_MOL, VOLUME = 1000, 1000.0
T_TRUE = 1.1             # measured kinetic temperature (nominal input: 1.0)
TAU1, TAU2, TAU_STRESS, TAU_ANTI = 6.0, 10.0, 6.0, 2.0
VAR1, VAR2, VAR3, VARG = 100.0, 100.0, 60.0, 20.0
C_D = 0.8                # J_D = C_D X2 + X3: shares X2 with J = X1 + X2
VAR_D = 50.0             # variance of each diagonal stress fluctuation
P0 = 30.0                # mean of tr(PV)/3
SEGMENTS = 10
MAX_LAG = 2000           # correlator lags kept (samples): 500 time units
TAU_CHEM, VAR_ND = 300.0, 9.0   # slow composition mode of the slow-pressure run
ALPHA_P = math.sqrt(0.5 / VAR_ND)  # its pressure: alpha (N_D - <N_D>), variance 0.5
P0_SLOW = 120.0          # mean of tr(PV)/3 there (29 x its standard deviation)


def ou(n: int, tau: float, var: float, rng) -> np.ndarray:
    """Stationary OU process sampled every H: x_k = sum_j phi^j e_{k-j}
    (kernel cut at phi^j < 1e-13) via FFT convolution."""
    phi = math.exp(-H / tau)
    m = math.floor(math.log(1e-13) / math.log(phi)) + 1
    e = rng.normal(0.0, math.sqrt(var * (1 - phi * phi)), n + m)
    size = 1 << math.ceil(math.log2(n + 2 * m))
    x = np.fft.irfft(np.fft.rfft(e, size) * np.fft.rfft(phi ** np.arange(m), size), size)
    return x[m:m + n]


def integral(tau: float, var: float) -> float:
    """Exact int_0^inf of var exp(-t/tau) sampled every H, as both the
    trapezoidal GK sum and the EH slope of the sampled sums see it."""
    phi = math.exp(-H / tau)
    return H * var * (1 + phi) / (2 * (1 - phi))


def lag_grid(max_lag: int = MAX_LAG, p: int = 16, m: int = 2) -> np.ndarray:
    """The multi-tau lag grid (samples) up to max_lag."""
    lags = list(range(p))
    level = 1
    while True:
        new = [k * m**level for k in range(p // m, p)]
        if new[0] > max_lag:
            break
        lags += [x for x in new if x <= max_lag]
        level += 1
    return np.array(lags)


def segment_sums(x: np.ndarray, lags: np.ndarray, bounds: list[int]) -> np.ndarray:
    """sum_{t in [a, b)} x(t) x(t - k) for every segment [a, b) and lag k
    (products are assigned to the segment of their later time)."""
    out = np.zeros((len(bounds) - 1, len(lags)))
    kmax = int(lags.max())
    for j, (a, b) in enumerate(itertools.pairwise(bounds)):
        lo = max(0, a - kmax)
        y = x[lo:b]
        z = np.zeros_like(y)
        z[a - lo:] = x[a:b]
        size = 1 << math.ceil(math.log2(len(y) + kmax + 1))
        c = np.fft.irfft(np.fft.rfft(z, size) * np.conj(np.fft.rfft(y, size)), size)
        out[j] = c[lags]
    return out


def make_run(root: Path, potential: dict, segments: bool = True, ramp: bool = True,
             seed: int = 7, n: int = N_SAMPLES, slow: bool = False) -> tuple[Path, dict]:
    """Write a synthetic NVE run of n samples; return its out dir and the
    exact values. With `slow`, N_D relaxes on TAU_CHEM, the pressure has a
    part ALPHA_P (N_D - 100) (isotropic: no shear) on a mean P0_SLOW, and
    the correlators reach lag T_run/10."""
    rng = np.random.default_rng(seed)
    p0 = P0_SLOW if slow else P0
    max_lag = n // 10 if slow else MAX_LAG
    x1 = [ou(n, TAU1, VAR1, rng) for _ in range(3)]
    x2 = [ou(n, TAU2, VAR2, rng) for _ in range(3)]
    x3 = [ou(n, TAU1, VAR3, rng) for _ in range(3)]
    xg = [ou(n, TAU1, VARG, rng) for _ in range(3)]
    jflux = [x1[a] + x2[a] for a in range(3)]
    dflux = [C_D * x2[a] + x3[a] for a in range(3)]
    gflux = [dflux[a] + xg[a] for a in range(3)]
    del x1, x3, xg
    dia = [ou(n, TAU_STRESS, VAR_D, rng) for _ in range(3)]            # P_aa - P0
    sym = [ou(n, TAU_STRESS, VAR_D / 2, rng) for _ in range(3)]        # xy, xz, yz
    anti = [ou(n, TAU_ANTI, 30.0, rng) for _ in range(3)]              # antisymmetric part
    nd_fine = ou(n, TAU_CHEM, VAR_ND, rng) if slow else ou(n, 20.0, 9.0, rng)
    p_chem = ALPHA_P * nd_fine if slow else 0.0
    pv = {"xx": p0 + dia[0] + p_chem, "yy": p0 + dia[1] + p_chem, "zz": p0 + dia[2] + p_chem,
          "xy": sym[0] + anti[0], "yx": sym[0] - anti[0],
          "xz": sym[1] + anti[1], "zx": sym[1] - anti[1],
          "yz": sym[2] + anti[2], "zy": sym[2] - anti[2]}
    chan = {"Jx": jflux[0], "Jy": jflux[1], "Jz": jflux[2],
            "Pxy": sym[0], "Pxz": sym[1], "Pyz": sym[2],
            "Nxy": (dia[0] - dia[1]) / 2, "Nyz": (dia[1] - dia[2]) / 2, "Nzx": (dia[2] - dia[0]) / 2,
            "Ptr": p0 + (dia[0] + dia[1] + dia[2]) / 3 + p_chem,
            "JDx": dflux[0], "JDy": dflux[1], "JDz": dflux[2],
            "JpJDx": jflux[0] + dflux[0], "JpJDy": jflux[1] + dflux[1], "JpJDz": jflux[2] + dflux[2],
            "Axy": anti[0], "Axz": anti[1], "Ayz": anti[2]}
    names = list(chan)
    t_all = (np.arange(n) + 1) * H
    t_run = n * H

    # exact values
    i1, i2, i3, ig = (integral(TAU1, VAR1), integral(TAU2, VAR2), integral(TAU1, VAR3),
                      integral(TAU1, VARG))
    exact = {"L_EE": (i1 + i2) / VOLUME, "L_DD": (C_D**2 * i2 + i3) / VOLUME,
             "L_ED": C_D * i2 / VOLUME, "L_DD_geom": (C_D**2 * i2 + i3 + ig) / VOLUME,
             "eta": integral(TAU_STRESS, VAR_D / 2) / (VOLUME * T_TRUE),
             "zeta": integral(TAU_STRESS, VAR_D / 3) / (VOLUME * T_TRUE)}
    exact["zeta_full"] = exact["zeta"] + (integral(TAU_CHEM, ALPHA_P**2 * VAR_ND) / (VOLUME * T_TRUE)
                                          if slow else 0.0)
    exact["lambda_eq"] = exact["L_EE"] / T_TRUE**2
    exact["lambda_0"] = (exact["L_EE"] - exact["L_ED"] ** 2 / exact["L_DD"]) / T_TRUE**2

    out = root / "out"
    out.mkdir(parents=True)
    # correlators (direct products on the multi-tau grid), per segment
    lags = lag_grid(max_lag)
    bounds = [round(j * n / SEGMENTS) for j in range(SEGMENTS + 1)]
    seg_sums = np.stack([segment_sums(chan[c], lags, bounds) for c in names], axis=2)
    seg_counts = np.array([[max(0, b - max(a, k)) for k in lags] for a, b in itertools.pairwise(bounds)],
                          dtype=float)
    seg_chsum = np.array([[chan[c][a:b].sum() for c in names] for a, b in itertools.pairwise(bounds)])
    tot_sums, tot_counts = seg_sums.sum(0), seg_counts.sum(0)
    (out / "correlators.json").write_text(json.dumps({
        "channels": names, "lags_and_values": [[float(k * H), list(tot_sums[i] / tot_counts[i])]
                                               for i, k in enumerate(lags)],
        "means": list(seg_chsum.sum(0) / n), "samples": n, "volume": VOLUME, "temperature": 1.0}))

    # flux integrals: rectangle sums of the sampled fluxes (as rfmd does)
    def cum(x: np.ndarray) -> np.ndarray:
        return np.cumsum(x) * H

    integ = {"IJx": cum(jflux[0]), "IJy": cum(jflux[1]), "IJz": cum(jflux[2])}
    integ.update({f"IP{ab}": cum(pv[ab]) for ab in ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")})
    integ.update({"IJDx": cum(dflux[0]), "IJDy": cum(dflux[1]), "IJDz": cum(dflux[2]),
                  "IJGx": cum(gflux[0]), "IJGy": cum(gflux[1]), "IJGz": cum(gflux[2])})
    if segments:
        cols = 3 + 18 + len(names) + len(lags) * (1 + len(names))
        rows = []
        int_names = ["IJx", "IJy", "IJz", "IPxx", "IPxy", "IPxz", "IPyx", "IPyy", "IPyz", "IPzx", "IPzy",
                     "IPzz", "IJDx", "IJDy", "IJDz", "IJGx", "IJGy", "IJGz"]
        for j in range(SEGMENTS):
            b = bounds[j + 1]
            row = [b * 10.0, b * H, float(b)] + [float(integ[c][b - 1]) for c in int_names]
            row += list(seg_chsum[: j + 1].sum(0))
            cs, cc = seg_sums[: j + 1].sum(0), seg_counts[: j + 1].sum(0)
            for i in range(len(lags)):
                row += [cc[i]] + list(cs[i])
            assert len(row) == cols
            rows.append(row)
        np.array(rows, dtype="<f8").tofile(out / "correlators_segments.bin")
        (out / "correlators_segments.json").write_text(json.dumps({
            "dtype": "<f8", "columns": cols, "layout": "synthetic", "channels": names,
            "lags": [float(k * H) for k in lags], "segment_time": t_run / SEGMENTS,
            "volume": VOLUME, "temperature": 1.0}))

    # series every SERIES_EVERY samples
    sel = np.arange(SERIES_EVERY - 1, n, SERIES_EVERY)
    ts = t_all[sel]
    nd = 100.0 + nd_fine[sel]
    if ramp:   # a composition transient in the first 10 % of the run
        nd = nd - np.where(ts < 0.1 * t_run, 40.0 * (1 - ts / (0.1 * t_run)), 0.0)
    ktr = 1.5 * (N_MOL - 1) * T_TRUE + rng.normal(0, 5.0, len(sel))
    krot = N_MOL * T_TRUE + rng.normal(0, 5.0, len(sel))
    series = {"t": ts, "U": -900.0 + rng.normal(0, 3.0, len(sel)), "Ktr": ktr, "Krot": krot,
              "ND_geom": nd, "ND_bound": nd}
    series.update({f"P{ab}": pv[ab][sel] for ab in ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")})
    series.update({k: v[sel] for k, v in integ.items()})
    columns = ["t", "U", "Ktr", "Krot", "ND_geom", "ND_bound", "Pxx", "Pxy", "Pxz", "Pyx", "Pyy", "Pyz",
               "Pzx", "Pzy", "Pzz", "IJx", "IJy", "IJz", "IPxx", "IPxy", "IPxz", "IPyx", "IPyy", "IPyz",
               "IPzx", "IPzy", "IPzz", "IJDx", "IJDy", "IJDz", "IJGx", "IJGy", "IJGz"]
    np.stack([series[c] for c in columns], axis=1).astype("<f8").tofile(out / "series.bin")
    (out / "series.json").write_text(json.dumps({"columns": columns, "dtype": "<f8",
                                                 "stride": SERIES_EVERY * H, "volume": VOLUME, "n": N_MOL}))
    # MSD: ballistic then diffusive with D = 0.5 (crossover time 1)
    lag_msd = [[float(t), 6 * 0.5 * (t - (1 - math.exp(-t)))] for t in
               np.concatenate([np.arange(1, 10) * 0.1, np.arange(1, 10), np.arange(1, 10) * 10.0,
                               np.arange(1, 10) * 100.0, np.arange(1, 5) * 1000.0])]
    (out / "msd.json").write_text(json.dumps({"lag_msd": lag_msd}))
    # events: Poisson association/dissociation, 2000 of each
    ev_t = np.sort(rng.uniform(0, t_run, 4000))
    with (out / "events.csv").open("w") as f:
        f.write("t,kind,i,j,energy,lifetime\n")
        for k, t in enumerate(ev_t):
            f.write(f"{t},{1 if k % 2 == 0 else -1},1,2,-1.0,{0 if k % 2 == 0 else 50.0}\n")
    inp = {"Label": f"B_emd {potential['name']}_r0 (dW x)", "Potential": potential["params"],
           "Integrator": "Rattle", "N": N_MOL, "Temperature": 1.0, "Dt": 0.00025,
           "Production": {"Time": t_run, "Ensemble": "Nve"}}
    (out / "input.used.json").write_text(json.dumps(inp))
    return out, exact


# ----------------------------------------------------------------------
# The estimators analyse.py used before (copied from 2f326f5)
# ----------------------------------------------------------------------

def old_plateau(lags: np.ndarray, run: np.ndarray, window=(5.0, 20.0)) -> float:
    m = (lags >= window[0]) & (lags <= window[1])
    return float(run[m].mean())


def old_eh(s: dict, cols: list[str], stride: float, t_end: float = 20.0) -> float:
    lag = max(1, round(t_end / stride))
    vals = [np.mean((s[c][lag:] - s[c][:-lag]) ** 2) for c in cols]
    return float(np.mean(vals)) / (2.0 * lag * stride)


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------

def family_rows() -> dict[str, dict]:
    fam = json.loads((HERE.parent / "data" / "family_geometry.json").read_text())
    return {r["name"]: r for r in fam["rows"]}


def test_identities() -> None:
    print("identities")
    rng = np.random.default_rng(1)
    # Polarisation identity against a direct cross-correlation.
    x = ou(20000, 6.0, 1.0, rng)
    y = 0.5 * x + ou(20000, 3.0, 1.0, rng)
    lags = np.arange(0, 200)

    def corr(a, b):   # <a(t) b(t - k)> over t
        return np.array([np.mean(a[k:] * b[:len(b) - k]) for k in lags])

    sym = 0.5 * (corr(x, y) + corr(y, x))
    pol = A.cross_from_sum(corr(x + y, x + y), corr(x, x), corr(y, y))
    err = float(np.max(np.abs(pol - sym)) / np.max(np.abs(sym)))
    check(err < 1e-12, f"polarisation identity L_ED = (C_J+JD - C_JJ - C_DD)/2 exact (rel {err:.1e})")
    # Butler-Brokaw: lambda_R_BB == (dH/2)^2 L_DD / T^2 and D_12 definition.
    for l_ee, l_ed, l_dd, temp, nd, dh in [(2.0, 0.3, 0.7, 1.05, 70.0, -9.678), (1.1, -0.2, 0.05, 0.9, 3.0, -9.867)]:
        d = A.derived(l_ee, l_ed, l_dd, temp, 34000.0, 1024, nd, dh)
        bb = (dh / 2) ** 2 * l_dd / temp**2
        check(abs(d["lambda_R_BB"] / bb - 1) < 1e-12, f"lambda_R_BB == (dH/2)^2 L_DD/T^2 ({d['lambda_R_BB']:.6g})")
        x_d = nd / (1024 - nd)
        d12 = (1 + x_d) ** 2 * 34000.0 * l_dd / (4 * (1024 - nd) * (1 - x_d) * x_d)
        check(abs(d["D_12"] / d12 - 1) < 1e-12, "D_12 = (1+x_D)^2 V L_DD / (4 N_s x_M x_D)")
        check(abs(d["lambda_eq"] - d["lambda_0"] - d["lambda_R"]) < 1e-12 * d["lambda_eq"],
              "lambda_eq = lambda_0 + lambda_R")
        check(d["lambda_EE"] == d["lambda_eq"], "lambda_EE alias equals lambda_eq")


def test_tau_corrected_se() -> None:
    print("tau-corrected SE of an AR(1) series with tau_int = T/10")
    rng = np.random.default_rng(3)
    n, reps = 4000, 60
    tau_s = n / 10.0
    phi = (2 * tau_s - 1) / (2 * tau_s + 1)          # tau_int = (1+phi)/(2(1-phi)) samples
    exact = math.sqrt(1 / n * ((1 + phi) / (1 - phi) - 2 * phi * (1 - phi**n) / (n * (1 - phi) ** 2)))
    x = np.empty((reps, n))
    x[:, 0] = rng.normal(size=reps)
    e = rng.normal(0, math.sqrt(1 - phi * phi), (reps, n))
    for i in range(1, n):
        x[:, i] = phi * x[:, i - 1] + e[:, i]
    new = np.mean([A.mean_se(xi, 1.0)["se"] for xi in x]) / exact
    blocks = np.mean([xi.reshape(20, -1).mean(1).std(ddof=1) / math.sqrt(20) for xi in x]) / exact
    print(f"      mean SE / analytic: new {new:.3f}, old 20 blocks {blocks:.3f} ({reps} realisations)")
    check(abs(new - 1) < 0.3, f"tau-corrected SE within 30% of analytic ({new:.3f})")
    flagged = np.mean([A.mean_se(xi, 1.0)["flag"] for xi in x])
    taus = np.array([A.mean_se(xi, 1.0)["tau"] for xi in x]) / tau_s
    print(f"      estimated tau_int / true: median {np.median(taus):.2f}, flagged {100 * flagged:.0f}%")
    check(flagged >= 0.8, f"tau_int > T/40 is flagged in most realisations ({100 * flagged:.0f}% of realisations)")


def test_dh_auto() -> None:
    print("--dH auto")
    rows = family_rows()
    for name in ("B7", "B20"):
        m = A.family_member(dict(rows[name]["params"]))
        check(m is not None and m["name"] == name and m["dH"] == rows[name]["dH_vH_T1"],
              f"--dH auto picks {name} (dH {m['dH'] if m else None})")
    check(A.family_member({"eps_b": 1.0, "u_h": 0.0}) is None, "no member for a foreign potential")


def rel(a: float, b: float) -> float:
    return a / b - 1.0


def test_synthetic(root: Path) -> dict:
    print("synthetic NVE run (OU fluxes, tau 6 and 10, T_meas 1.1, run time 5e5)")
    t0 = time.time()
    rows = family_rows()
    pot = {"name": "B20", "params": rows["B20"]["params"]}
    out, exact = make_run(root / "B_emd" / "B20_r0", pot)
    print(f"      built in {time.time() - t0:.1f} s")
    skip = 0.1 * N_SAMPLES * H

    # --- statics and --skip
    r0 = A.analyse(out, skip=0.0)
    r = A.analyse(out, skip=skip)
    nd0, nd1 = r0["statics"]["ND_bound"], r["statics"]["ND_bound"]
    print(f"      ND_bound: no skip {nd0['value']:.3f} +- {nd0['se']:.3f}, skip {nd1['value']:.3f} +- {nd1['se']:.3f}"
          " (true 100)")
    check(abs(nd0["value"] - 98.0) < 0.3, "without --skip the ramp biases <N_D> by its mean, -2")
    check(any("drifts" in w for w in r0["warnings"]), "drift warning without --skip")
    check(abs(nd1["value"] - 100) < 3 * nd1["se"], "--skip removes the ramp (|<N_D> - 100| < 3 SE)")
    check(not any("drifts" in w for w in r["warnings"]), "no drift warning with --skip")
    tm = r["T_measured"]["value"]
    check(abs(tm / T_TRUE - 1) < 1e-3, f"measured T {tm:.5f} (nominal 1.0, true {T_TRUE})")
    check(r["member"] == "B20" and r["dH"] == rows["B20"]["dH_vH_T1"], "member B20 and its dH in the result")
    k = r["kinetics"]
    check(k["duration"] == N_SAMPLES * H - skip and 1700 < k["dissociations"] < 1900,
          f"kinetics counts events after --skip ({k['dissociations']} dissociations)")

    # --- transport, with segments
    tr = r["transport"]
    print(f"      window {tr['window']}, tau_c {', '.join(f'{a} {b:.2f}' for a, b in tr['tau_c'].items())}, "
          f"GK from {tr['gk_source']}, EH lags {tr['eh_lags']}")
    check("segments" in tr["gk_source"] and math.isclose(tr["gk_interval"][0], skip), "GK rebuilt from segments after --skip")
    # integral-weighted decay time of a C_D^2 VAR2 e^(-t/10) + VAR3 e^(-t/6)
    tau_d = (C_D**2 * VAR2 * TAU2**2 + VAR3 * TAU1**2) / (C_D**2 * VAR2 * TAU2 + VAR3 * TAU1)
    check(abs(tr["tau_c"]["J_D"] / tau_d - 1) < 0.1,
          f"tau_c(J_D) {tr['tau_c']['J_D']:.2f} ~ int t C / int C = {tau_d:.2f}")
    # As in the measured heat-flux and stress correlations: C drops to 20 %
    # within 0.01 (collisions), the integral sits in a slow tail. int C/C(0)
    # would give ~1.6; the integral-weighted time sees the tail.
    fine = np.concatenate([np.arange(16) * 0.01] + [np.arange(8, 16) * 0.01 * 2**l for l in range(1, 16)])
    spike = np.where(fine < 0.005, 4.0, 0.0) + np.exp(-fine / 8.0)
    tau_s = A.decay_time(fine, spike)
    check(abs(tau_s / 8.0 - 1) < 0.05, f"tau_c of a collision spike + exp(-t/8) is {tau_s:.2f} (~8)")
    results = {}
    for key, kind, e in recovered(tr):
        dev = e["value"] - exact[key]
        ok = abs(dev) <= 2 * e["se"] or abs(dev) <= 0.03 * abs(exact[key])
        print(f"      {kind} {key:10s} {e['value']:.5g} +- {e['se']:.2g} exact {exact[key]:.5g} "
              f"({dev / e['se']:+.2f} SE, {100 * rel(e['value'], exact[key]):+.2f}%)  [{e['src']}]")
        check(ok, f"{kind} recovers {key} within 2 SE or 3%")
        results[f"{kind}_{key}"] = e
    e = tr["L_DD_geom_EH"]
    check(abs(e["value"] - exact["L_DD_geom"]) <= max(2 * e["se"], 0.03 * exact["L_DD_geom"]),
          "EH recovers the geometric-flux L_DD")
    check(abs(tr["D_self_MSD"] / 0.5 - 1) < 0.02, f"D_self from the MSD ({tr['D_self_MSD']:.4f}, window "
          f"{tr['D_self_window']})")
    check("whole run" in tr.get("D_self_note", "") and any("msd.json" in w for w in r["warnings"]),
          "D_self notes and warns that the MSD ignores --skip (segments present)")
    e = tr["zeta_full"]
    print(f"      zeta_full {e['value']:.5g} +- {e['se']:.2g} exact {exact['zeta_full']:.5g}, lags "
          f"{tr['zeta_full_lags']}  [{e['src']}]")
    check(abs(e["value"] - exact["zeta_full"]) <= 3 * e["se"], "zeta_full (no slow part) = zeta within 3 SE")
    # strict JSON from the CLI
    jpath = root / "r.json"
    p = subprocess.run([sys.executable, "-I", str(HERE / "analyse.py"), str(out), "--skip", str(skip),
                        "--json", str(jpath)], capture_output=True, text=True, check=False)

    def no_constants(name: str):
        raise ValueError(f"non-standard JSON constant {name}")

    ok = p.returncode == 0
    if ok:
        try:
            json.loads(jpath.read_text(), parse_constant=no_constants)
        except ValueError:
            ok = False
    check(ok, "analyse.py --json writes strict JSON (no NaN tokens)")

    # --- the old estimators on the same data
    print("      old estimators (window mean over (5, 20), single-lag EH at 20, non-symmetric IP):")
    gk = A.load_correlators(out)
    lags, c, _ = gk.correlation()
    jj = np.mean([c[n] for n in ("Jx", "Jy", "Jz")], axis=0)
    dd = np.mean([c[n] for n in ("JDx", "JDy", "JDz")], axis=0)
    old = {"L_EE": old_plateau(lags, A.running_integral(lags, jj) / VOLUME),
           "L_DD": old_plateau(lags, A.running_integral(lags, dd) / VOLUME)}
    s, meta = A.load_series(out)
    old["L_EE_EH"] = old_eh(s, ["IJx", "IJy", "IJz"], meta["stride"]) / VOLUME
    old["L_DD_EH"] = old_eh(s, ["IJDx", "IJDy", "IJDz"], meta["stride"]) / VOLUME
    old["eta_EH"] = old_eh(s, ["IPxy", "IPxz", "IPyz", "IPyx", "IPzx", "IPzy"], meta["stride"]) / (VOLUME * T_TRUE)
    bias = {}
    for k, val in old.items():
        name = k.replace("_EH", "")
        bias[k] = rel(val, exact[name])
        new = tr[k] if k in tr else tr[name]
        print(f"      {k:8s} old {100 * bias[k]:+6.1f}%   new {100 * rel(new['value'], exact[name]):+6.2f}%")
        check(abs(bias[k]) > 0.05, f"old estimator of {k} is off by > 5%")
    return r


def recovered(tr: dict) -> list[tuple[str, str, dict]]:
    """(exact key, kind, estimate) of the quantities checked for recovery."""
    out = []
    for key in ("L_EE", "L_DD", "L_ED", "lambda_0", "lambda_eq", "eta"):
        out += [(key, "GK", tr[key]), (key, "EH", tr[f"{key}_EH"])]
    out += [("zeta", "GK", tr["zeta_short_GK"]), ("zeta", "EH", tr["zeta"])]
    return out


def old_zeta_full(out: Path, t_run: float, temp: float) -> float:
    """The former zeta_full: the GK running integral of the raw trace
    correlation minus the squared global mean, up to the last lag <= T/10."""
    gk = A.load_correlators(out)
    lags, c, mean = gk.correlation()
    run = A.running_integral(lags, c["Ptr"] - mean["Ptr"] ** 2) / (VOLUME * temp)
    return float(run[np.searchsorted(lags, 0.1 * t_run, side="right") - 1])


def test_no_segments(root: Path) -> None:
    print("run without correlators_segments (errors from EH blocks), slow chemical pressure, "
          f"<PV> {P0_SLOW:g}")
    t0 = time.time()
    rows = family_rows()
    out, exact = make_run(root / "B_emd" / "B7_r1", {"name": "B7", "params": rows["B7"]["params"]},
                          segments=False, ramp=False, seed=11, slow=True)
    print(f"      built in {time.time() - t0:.1f} s")
    r = A.analyse(out, skip=1000.0)
    tr = r["transport"]
    check(tr["gk_source"].startswith("correlators.json"), "falls back to correlators.json")
    check(any("whole run" in w for w in r["warnings"]), "warns that GK includes the whole run")
    check(tr["L_EE"]["src"].startswith("borrowed") and "EH jackknife" in tr["L_EE"]["src"]
          and tr["L_EE"]["se"] > 0, f"GK errors borrowed from EH blocks, and labelled so ({tr['L_EE']['src']})")
    check(r["member"] == "B7" and r["dH"] == rows["B7"]["dH_vH_T1"], "--dH auto picks B7 in analyse")
    for key in ("L_EE", "L_DD", "L_ED", "lambda_0"):
        e = tr[key]
        print(f"      GK {key:10s} {e['value']:.5g} +- {e['se']:.2g} exact {exact[key]:.5g} "
              f"({(e['value'] - exact[key]) / e['se']:+.2f} SE)  EH {tr[key + '_EH']['value']:.5g}")
        check(abs(e["value"] - exact[key]) <= max(2 * e["se"], 0.03 * abs(exact[key])),
              f"GK {key} within 2 SE or 3% ({100 * rel(e['value'], exact[key]):+.2f}%)")
    # bulk viscosity with a slow chemical part on a large mean pressure
    zs, zf = tr["zeta"], tr["zeta_full"]
    t_run = N_SAMPLES * H - 1000.0
    old = old_zeta_full(out, N_SAMPLES * H, r["T_measured"]["value"])
    print(f"      tau_int(N_D) {tr['tau_ND_bound']:.1f} (true {TAU_CHEM:g}), zeta_full lags {tr['zeta_full_lags']}")
    print(f"      zeta_short {zs['value']:.5g} +- {zs['se']:.2g} (fast part {exact['zeta']:.5g})")
    print(f"      zeta_full  {zf['value']:.5g} +- {zf['se']:.2g} exact {exact['zeta_full']:.5g} "
          f"({(zf['value'] - exact['zeta_full']) / zf['se']:+.2f} SE)  [{zf['src']}]")
    print(f"      old zeta_full (GK to T/10 = {0.1 * t_run:.0f}) {old:.5g}: {100 * rel(old, exact['zeta_full']):+.0f}%")
    check(abs(zf["value"] - exact["zeta_full"]) <= 3 * zf["se"], "zeta_full recovers the chemical part within 3 SE")
    check(zf["value"] - zs["value"] > 3 * math.hypot(zf["se"], zs["se"]), "zeta_full - zeta_short shows the chemical part")
    check(abs(rel(old, exact["zeta_full"])) > 0.05, "the old GK zeta_full (to T/10, raw mean) is off by > 5%")


def test_aggregate(root: Path, r: dict) -> None:
    print("aggregate.py")
    # two replicas: a copy of the synthetic result with the L's changed
    r2 = json.loads(json.dumps(r))
    r2["run"] = str(root / "B_emd" / "B20_r1" / "out")
    r2["label"] = "B_emd B20_r1 (dW 20)"
    for seg in r2["transport"]["segments"]:
        seg["L_EE"] *= 1.2
        seg["L_DD"] *= 0.9
    r2["transport"]["zeta"]["value"] *= 1.1
    f1, f2 = root / "a1.json", root / "a2.json"
    f1.write_text(json.dumps([r]))
    f2.write_text(json.dumps([r2]))
    runs = AGG.load([f1, f2], 0.0, "auto")
    check(AGG.group_key(runs[0]) == ("B_emd", "B20", "") == AGG.group_key(runs[1]), "group key from the label")
    check(AGG.group_key({"label": "", "run": "/x/C_hex240/B7_Density0.03_r4/out"}) == ("C_hex240", "B7", "Density0.03"),
          "group key from the path")
    agg = AGG.aggregate_group(runs)["quantities"]
    segs1, segs2 = r["transport"]["segments"], r2["transport"]["segments"]
    w = np.array([s["weight"] for s in segs1 + segs2])
    l_ee = np.dot(w, [s["L_EE"] for s in segs1 + segs2]) / w.sum()
    l_dd = np.dot(w, [s["L_DD"] for s in segs1 + segs2]) / w.sum()
    l_ed = np.dot(w, [s["L_ED"] for s in segs1 + segs2]) / w.sum()
    temp = r["statics"]["T_meas"]["value"]
    lam0 = (l_ee - l_ed**2 / l_dd) / temp**2
    check(abs(agg["L_EE"]["value"] / l_ee - 1) < 1e-12 and abs(agg["L_DD"]["value"] / l_dd - 1) < 1e-12,
          "pooled L_EE, L_DD are the weighted segment means")
    check(abs(agg["lambda_0"]["value"] / lam0 - 1) < 1e-12, "lambda_0 formed from the pooled L's")
    bb = (r["dH"] / 2) ** 2 * l_dd / temp**2
    check(abs(agg["lambda_R_BB"]["value"] / bb - 1) < 1e-12, "pooled lambda_R_BB")
    check(agg["lambda_0"]["se"] > 0 and "segments of 2 replicas" in agg["lambda_0"]["src"],
          f"jackknife over replicas x segments ({agg['lambda_0']['src']})")
    check(abs(agg["K_bound"]["value"] - r["statics"]["K_bound"]["value"]) < 1e-12 * agg["K_bound"]["value"],
          "pooled K of identical statics equals the single-run K")
    z = 0.5 * (r["transport"]["zeta"]["value"] + r2["transport"]["zeta"]["value"])
    check(abs(agg["zeta"]["value"] / z - 1) < 1e-12 and "2 replicas" in agg["zeta"]["src"]
          and "segments" not in agg["zeta"]["src"], f"zeta pooled per replica, not per segment ({agg['zeta']['src']})")
    # the CLI end to end
    outdir = root / "agg"
    p = subprocess.run([sys.executable, "-I", str(HERE / "aggregate.py"), str(f1), str(f2), "--outdir", str(outdir)],
                       capture_output=True, text=True, check=False)
    check(p.returncode == 0 and (outdir / "B_emd__B20.csv").exists() and (outdir / "B_emd__B20.json").exists(),
          "aggregate.py CLI writes one CSV and one JSON per group")


def seed_study(root: Path, seeds: int) -> None:
    """Bias and error honesty over many seeds (runs half as long)."""
    print(f"seed study: {seeds} seeds, run time {N_SAMPLES * H / 2:g}, with segments")
    rows = family_rows()
    dev: dict[str, list[float]] = {}
    z: dict[str, list[float]] = {}
    for k in range(seeds):
        t0 = time.time()
        out, exact = make_run(root / "S" / f"B7_r{k}", {"name": "B7", "params": rows["B7"]["params"]},
                              ramp=False, seed=100 + k, n=N_SAMPLES // 2)
        tr = A.analyse(out)["transport"]
        for key, kind, e in recovered(tr) + [("zeta_full", "EH", tr["zeta_full"])]:
            name = f"{kind} {key}"
            dev.setdefault(name, []).append(rel(e["value"], exact[key]))
            z.setdefault(name, []).append((e["value"] - exact[key]) / e["se"])
        for part in out.iterdir():
            part.unlink()
        print(f"      seed {k}: {time.time() - t0:.1f} s")
    print(f"      {'quantity':16s} {'mean dev %':>11s} {'+- sem':>7s} {'mean z':>7s} {'sd z':>6s}")
    for name in dev:
        d, zz = np.array(dev[name]), np.array(z[name])
        sem = d.std(ddof=1) / math.sqrt(len(d))
        print(f"      {name:16s} {100 * d.mean():+11.3f} {100 * sem:7.3f} {zz.mean():+7.2f} {zz.std(ddof=1):6.2f}")
        check(abs(d.mean()) <= 3 * sem, f"{name}: mean deviation within 3 sem of 0")
        if name == "GK zeta":   # zeta_short_GK is a cross-check only (raw-mean trace correlation)
            continue
        check(0.6 <= zz.std(ddof=1) <= 1.6, f"{name}: spread of deviation/SE {zz.std(ddof=1):.2f} in [0.6, 1.6]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=0,
                    help="run only the seed study (bias and error honesty) with this many seeds")
    args = ap.parse_args()
    t0 = time.time()
    if args.seeds:
        with tempfile.TemporaryDirectory() as tmp:
            seed_study(Path(tmp), args.seeds)
        print(f"{CHECKS} checks passed in {time.time() - t0:.0f} s")
        return
    test_identities()
    test_tau_corrected_se()
    test_dh_auto()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        r = test_synthetic(root)
        test_no_segments(root)
        test_aggregate(root, r)
    print(f"{CHECKS} checks passed in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
