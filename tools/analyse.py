#!/usr/bin/env python3
"""Analyse one or more rfmd output directories.

    python3 -I tools/analyse.py RUN_OUT [RUN_OUT ...] [--skip T] [--dH auto|X]
                                [--window T1 T2] [--json result.json]

For each directory (the `Output` of a run) it prints and returns:

* **Statics** over the analysed interval `t >= skip`: means of the dimer
  counts (geometric r < 0.8 and committed "bound"), potential energy,
  measured temperatures and pressure, and the equilibrium constant
  K = <N_D> V / <N_M>^2 (number-density units, ratio of means). Each
  error is max(20-block SE, sqrt(2 tau_int var / T_run)) and says which
  of the two it is; a flag marks tau_int > T_run / 40. A warning is
  printed when the first and last quarters of N_D(bound) differ by more
  than 3 standard errors (the run is not equilibrated).
* **Structure**: S(k) of the centres of mass at the smallest wave vectors
  (analysed interval, first half, second half), a homogeneity check.
* **Kinetics** (from `events.csv`, events with t > skip): association and
  dissociation rate constants of the committed state, the detailed-balance
  ratio k_a / k_d against K.
* **Transport** (NVE production only), with the measured temperature:
  Green-Kubo running integrals read off as a plateau over an objective
  window [t1, t2] (t1 = 5 tau_c of the slowest flux, t2 = 3 t1; `--window`
  overrides), and Einstein-Helfand from the slope of the mean squared flux
  integrals between the same t1 and t2. Shear viscosity; bulk viscosity
  from the drift-corrected Einstein-Helfand trace (zeta_short over the
  main window, zeta_full over a window of a few tau_int(N_D) that holds
  the slow chemical part),
  Onsager coefficients L_EE, L_ED, L_DD, the conductivities lambda_eq (local
  chemical equilibrium), lambda_0 (frozen), lambda_R = lambda_eq - lambda_0,
  the mutual diffusion coefficient D_12, the Butler-Brokaw prediction of
  lambda_R with the member's reaction enthalpy (`--dH auto`), and the
  self-diffusion coefficient from the MSD. Errors come from segments of the
  correlators (`correlators_segments.*`) when the run wrote them, else
  from time blocks of the flux integrals (jackknife either way).

`--json` writes strict JSON: a value that is not finite (NaN, inf) is
written as null.

The estimators and their biases are described in docs/DERIVATIONS.md §5.
Formulas (reduced units, k_B = 1, molecule mass 1, T = measured kinetic
temperature of the analysed interval):

    eta    = 1/(V T)   int <(PV)_ab(0) (PV)_ab(t)> dt    (averaged over the
             three symmetric off-diagonal and three normal-difference components)
    zeta   = 1/(V T)   int <d(PV)(0) d(PV)(t)> dt,   PV = tr(PV)/3
             (Einstein-Helfand: half the slope of <[dI - <PV> l]^2>, I = int PV dt,
             divided by the bridge factor 1 - l/T_run of the subtracted mean)
    L_XY   = 1/(3 V)   int <X(0) . Y(t)> dt          (X, Y = J, J_D)

The integral from 0 to t of a multi-tau correlation is evaluated with the
trapezoidal rule on its (non-uniform) lag grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------------
# Tunable constants of the estimators (documented in DERIVATIONS.md §5)
# ----------------------------------------------------------------------

#: Blocks of the plain block-average standard error of a static mean.
STATIC_BLOCKS = 20
#: Flag a static mean whose tau_int exceeds T_run / TAU_FLAG_RUNS.
TAU_FLAG_RUNS = 40.0
#: Self-consistent window of the integrated times: stop at lag >= c tau.
SOKAL_C = 5.0
#: The self-consistent cutoff of the decay times is not tested below this
#: lag (time units): the fast collisional part of the flux correlations.
TAU_FLOOR = 1.0
#: Plateau window: t1 = PLATEAU_START tau_c, t2 = PLATEAU_SPAN t1.
PLATEAU_START = 5.0
PLATEAU_SPAN = 3.0
#: Time blocks for the jackknife of the Einstein-Helfand estimates, and
#: the least number of t2 per block for them to be used.
EH_BLOCKS = 10
EH_MIN_T2_PER_BLOCK = 2.0
#: Lags at which the running integrals are printed.
PRINT_LAGS = (25.0, 50.0, 100.0, 200.0)
#: zeta_full: Einstein-Helfand slope of the trace between l1 = ZETA_FULL_START
#: tau_int(N_D) (at least t2) and l2 = ZETA_FULL_SPAN l1, with l2 capped at
#: FULL_LAG_FRACTION T_run (beyond it fewer than ten independent origins).
ZETA_FULL_START = 3.0
ZETA_FULL_SPAN = 3.0
FULL_LAG_FRACTION = 0.1
#: The correlator channels the objective window is taken from. Ptr is
#: excluded: its slow chemical part is reported separately (zeta_full).
WINDOW_CHANNELS = {"J": ["Jx", "Jy", "Jz"], "J_D": ["JDx", "JDy", "JDz"],
                   "shear": ["Pxy", "Pxz", "Pyz", "Nxy", "Nyz", "Nzx"]}
SHEAR = WINDOW_CHANNELS["shear"]


def est(value: float, se: float = float("nan"), src: str = "") -> dict:
    """A value with its standard error and where the error comes from."""
    return {"value": float(value), "se": float(se), "src": src}


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_series(out: Path) -> tuple[dict[str, np.ndarray], dict]:
    """`series.bin` as a dict of columns (a partly written last row is cut)."""
    meta = json.loads((out / "series.json").read_text())
    raw = np.fromfile(out / "series.bin", dtype=meta["dtype"])
    ncol = len(meta["columns"])
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    return {c: raw[:, k] for k, c in enumerate(meta["columns"])}, meta


@dataclass
class GKData:
    """Accumulated multi-tau correlations: per lag slot the sum of the
    products and their number, per channel the sum of the samples. Sums
    of disjoint stretches of a run add, so a part of the run is the
    difference of two cumulative snapshots."""

    lags: np.ndarray      # (nlag,) time
    sums: np.ndarray      # (nlag, nch)
    counts: np.ndarray    # (nlag,)
    chsum: np.ndarray     # (nch,)
    samples: float
    channels: list[str]

    def __sub__(self, other: GKData) -> GKData:
        return GKData(self.lags, self.sums - other.sums, self.counts - other.counts,
                      self.chsum - other.chsum, self.samples - other.samples, self.channels)

    def correlation(self) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
        """Lags with data, correlation and mean of every channel."""
        ok = self.counts > 0
        c = self.sums[ok] / self.counts[ok, None]
        mean = self.chsum / max(self.samples, 1.0)
        return (self.lags[ok], {n: c[:, k] for k, n in enumerate(self.channels)},
                {n: float(mean[k]) for k, n in enumerate(self.channels)})


def load_correlators(out: Path) -> GKData:
    """`correlators.json` (the correlation means of the whole run)."""
    cj = json.loads((out / "correlators.json").read_text())
    lags = np.array([row[0] for row in cj["lags_and_values"]], dtype=float)
    vals = np.array([row[1] for row in cj["lags_and_values"]], dtype=float)
    return GKData(lags, vals, np.ones(len(lags)), np.array(cj["means"], dtype=float), 1.0,
                  list(cj["channels"]))


@dataclass
class Segments:
    """Cumulative snapshots of `correlators_segments.bin`."""

    t: np.ndarray
    snapshots: list[GKData]
    integrals: np.ndarray   # (nrow, 18) flux integrals at the snapshots
    segment_time: float


def load_segments(out: Path) -> Segments | None:
    """Read `correlators_segments.{json,bin}`; None when absent or empty.
    Row layout (from the .json): step, t, samples; 18 flux integrals;
    channel sums; then per lag: count, sums per channel."""
    jpath, bpath = out / "correlators_segments.json", out / "correlators_segments.bin"
    if not (jpath.exists() and bpath.exists()):
        return None
    info = json.loads(jpath.read_text())
    ncol, chans = int(info["columns"]), list(info["channels"])
    lags, c = np.array(info["lags"], dtype=float), len(chans)
    if ncol != 3 + 18 + c + len(lags) * (1 + c):
        print(f"warning: {jpath}: unexpected layout, segments ignored", file=sys.stderr)
        return None
    raw = np.fromfile(bpath, dtype=info.get("dtype", "<f8"))
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    if len(raw) == 0:
        return None
    snaps = []
    for row in raw:
        slots = row[21 + c:].reshape(len(lags), 1 + c)
        snaps.append(GKData(lags, slots[:, 1:].copy(), slots[:, 0].copy(), row[21:21 + c].copy(),
                            float(row[2]), chans))
    return Segments(raw[:, 1].copy(), snaps, raw[:, 3:21].copy(), float(info.get("segment_time", 0.0)))


def load_input(out: Path) -> dict:
    used = out / "input.used.json"
    return json.loads((used if used.exists() else out.parent / "input.json").read_text())


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def jackknife_se(loo: np.ndarray) -> float:
    """Jackknife standard error from the leave-one-out estimates."""
    loo = np.asarray(loo, dtype=float)
    n = len(loo)
    if n < 2 or not np.all(np.isfinite(loo)):
        return float("nan")
    return float(math.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def _sokal(rho: np.ndarray) -> float:
    """Integrated time 1/2 + sum rho(k) (in samples), summed until k >= c tau."""
    tau = 0.5
    for m in range(1, len(rho)):
        tau += rho[m]
        if m >= SOKAL_C * tau:
            break
    return tau


def integrated_time(x: np.ndarray, dt: float) -> tuple[float, float]:
    """Integrated autocorrelation time tau_int (time units) and the variance
    of `x`, both corrected for the mean being estimated from the data.

    The sample autocovariance about the sample mean is low by about the
    variance of the mean, 2 tau var / n, at every lag; with only ~10 tau of
    data this halves a plain Sokal estimate. We add it back
    self-consistently (rho -> (rho + b) / (1 + b), b = 2 tau / n, capped at
    b = 1/2), then use Sokal's window. Var(mean) = 2 tau_int var / T."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    if n < 10:
        return float("nan"), float(x.var()) if n else float("nan")
    if x.var() == 0.0:          # a constant (e.g. N_D of a member that never reacts)
        return 0.0, 0.0
    f = np.fft.rfft(x, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    rho_hat = acov / acov[0]
    tau = _sokal(rho_hat)
    for _ in range(100):
        b = min(2.0 * tau / n, 0.5)
        new = _sokal((rho_hat + b) / (1.0 + b))
        if abs(new - tau) <= 1e-9 * tau:
            break
        tau = new
    b = min(2.0 * tau / n, 0.5)
    return float(tau * dt), float(acov[0] / (1.0 - b))


def mean_se(x: np.ndarray, dt: float) -> dict:
    """Mean with SE = max(block SE, sqrt(2 tau_int var / T_run)).

    `src` names the larger of the two; `tau` is tau_int; `flag` is set
    when tau_int > T_run / 40 (fewer than ~20 independent blocks: the
    error itself is uncertain by tens of percent)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return {**est(float("nan")), "tau": float("nan"), "flag": True}
    m = float(x.mean())
    nb = n // STATIC_BLOCKS * STATIC_BLOCKS
    se_b = (float(x[:nb].reshape(STATIC_BLOCKS, -1).mean(1).std(ddof=1) / math.sqrt(STATIC_BLOCKS))
            if nb >= 2 * STATIC_BLOCKS else float("nan"))
    tau, var = integrated_time(x, dt)
    t_run = n * dt
    se_t = math.sqrt(2.0 * tau * var / t_run) if np.isfinite(tau) else float("nan")
    if np.isnan(se_b) or (np.isfinite(se_t) and se_t > se_b):
        se, src = se_t, "tau_int"
    else:
        se, src = se_b, f"{STATIC_BLOCKS} blocks"
    flag = bool(not np.isfinite(tau) or tau > t_run / TAU_FLAG_RUNS)
    return {**est(m, se, src), "tau": tau, "flag": flag}


def quarter_drift(x: np.ndarray, dt: float) -> tuple[float, float]:
    """Last-quarter mean minus first-quarter mean and its standard error
    under the null hypothesis of a stationary series with the variance and
    tau_int of the second half (a transient in the first quarter would
    inflate errors estimated from the quarter itself and hide itself)."""
    q = len(x) // 4
    if q < 10:
        return float("nan"), float("nan")
    tau, var = integrated_time(x[len(x) // 2:], dt)
    se_q = math.sqrt(max(2.0 * tau, dt) * var / (q * dt))
    return float(x[-q:].mean() - x[:q].mean()), math.sqrt(2.0) * se_q


# ----------------------------------------------------------------------
# Statics and kinetics
# ----------------------------------------------------------------------

def temperatures(s: dict[str, np.ndarray], n_mol: int) -> dict[str, np.ndarray]:
    """Instantaneous kinetic temperatures: total with 5N - 3 degrees of
    freedom (3N translational minus 3 for the conserved momentum, 2N
    rotational of linear molecules), as in `summary.json`."""
    return {"T_meas": 2.0 * (s["Ktr"] + s["Krot"]) / (5 * n_mol - 3),
            "T_trans": 2.0 * s["Ktr"] / (3 * n_mol - 3),
            "T_rot": s["Krot"] / n_mol}


def statics(s: dict[str, np.ndarray], meta: dict, n_mol: int, warnings: list[str]) -> dict:
    v, dt = meta["volume"], meta["stride"]
    res = {}
    for name in ("ND_geom", "ND_bound"):
        res[name] = mean_se(s[name], dt)
    res["U_per_N"] = mean_se(s["U"] / n_mol, dt)
    for name, x in temperatures(s, n_mol).items():
        res[name] = mean_se(x, dt)
    res["P"] = mean_se((s["Pxx"] + s["Pyy"] + s["Pzz"]) / (3.0 * v), dt)
    for name in ("geom", "bound"):
        nd = s[f"ND_{name}"]
        nm = n_mol - 2.0 * nd
        k = float(nd.mean() * v / nm.mean() ** 2)
        # Error of the ratio of means: blocks of the same ratio, or the
        # tau-corrected error of <N_D> propagated (dK/dN_D = K (1/N_D + 4/N_M)).
        nb = len(nd) // STATIC_BLOCKS * STATIC_BLOCKS
        se_b = float("nan")
        if nb >= 2 * STATIC_BLOCKS:
            kb = (nd[:nb].reshape(STATIC_BLOCKS, -1).mean(1) * v
                  / nm[:nb].reshape(STATIC_BLOCKS, -1).mean(1) ** 2)
            se_b = float(kb.std(ddof=1) / math.sqrt(STATIC_BLOCKS))
        snd = res[f"ND_{name}"]
        se_p = (k * (1.0 / snd["value"] + 4.0 / nm.mean()) * snd["se"]
                if snd["value"] > 0 else float("nan"))
        if np.isfinite(se_p) and not se_p <= se_b:
            res[f"K_{name}"] = {**est(k, se_p, f"N_D error ({snd['src']}) propagated"),
                                "flag": snd["flag"]}
        else:
            res[f"K_{name}"] = {**est(k, se_b, f"{STATIC_BLOCKS} blocks of the ratio"),
                                "flag": snd["flag"]}
    d, sd = quarter_drift(s["ND_bound"], dt)
    res["ND_bound_drift"] = est(d, sd, "last - first quarter")
    if np.isfinite(sd) and abs(d) > 3.0 * sd:
        warnings.append(f"ND_bound drifts: last - first quarter = {d:.3g} +- {sd:.2g} (> 3 SE); "
                        "not equilibrated, raise --skip")
    for name, x in res.items():
        if isinstance(x, dict) and x.get("flag") and name != "ND_bound_drift":
            warnings.append(f"{name}: tau_int > T_run/{TAU_FLAG_RUNS:.0f}, its error is uncertain")
    return res


def kinetics(out: Path, s: dict[str, np.ndarray], meta: dict, n_mol: int, t_a: float) -> dict:
    """Rate constants of the committed ("bound") state from the events in
    (t_a, t_end]: k_d = dissociations / (duration <N_D>) (per dimer and
    time), k_a = associations V / (duration <N_M>^2). Relative errors are
    Poisson, 1/sqrt(events)."""
    path = out / "events.csv"
    if not path.exists() or len(s["t"]) == 0:
        return {}
    t_end = float(s["t"][-1])
    assoc = dissoc = 0
    lifetimes = []
    with path.open() as f:
        for row in csv.DictReader(f):
            if row.get("lifetime") in (None, ""):   # a line still being written
                continue
            t = float(row["t"])
            if not t_a < t <= t_end:
                continue
            if int(float(row["kind"])) > 0:
                assoc += 1
            else:
                dissoc += 1
                lifetimes.append(float(row["lifetime"]))
    duration = t_end - t_a
    v = meta["volume"]
    nd = float(s["ND_bound"].mean())
    nm = n_mol - 2.0 * nd
    res: dict = {"associations": assoc, "dissociations": dissoc, "duration": duration}
    if duration > 0 and nd > 0 and dissoc > 0 and assoc > 0:
        k_d = dissoc / (duration * nd)
        k_a = assoc * v / (duration * nm * nm)
        res.update(k_d=est(k_d, k_d / math.sqrt(dissoc), "Poisson"),
                   k_a=est(k_a, k_a / math.sqrt(assoc), "Poisson"),
                   K_kinetic=est(k_a / k_d, k_a / k_d * math.sqrt(1 / assoc + 1 / dissoc), "Poisson"),
                   mean_lifetime=float(np.mean(lifetimes)))
    return res


# ----------------------------------------------------------------------
# Transport: Green-Kubo
# ----------------------------------------------------------------------

def running_integral(lags: np.ndarray, c: np.ndarray) -> np.ndarray:
    """int_0^t c dt' on the lag grid (trapezoidal rule)."""
    out = np.zeros_like(c, dtype=float)
    out[1:] = np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(lags))
    return out


def cross_from_sum(c_sum: np.ndarray, c_xx: np.ndarray, c_yy: np.ndarray) -> np.ndarray:
    """Polarisation identity: the symmetrised cross-correlation
    [<X(0)Y(t)> + <Y(0)X(t)>]/2 from the autocorrelations of X + Y, X and Y."""
    return 0.5 * (c_sum - c_xx - c_yy)


def decay_time(lags: np.ndarray, c: np.ndarray) -> float:
    """Decay time of a correlation function: the integral-weighted time
    tau_c(t) = int_0^t s C(s) ds / int_0^t C(s) ds, read at the first lag
    t >= TAU_FLOOR with t >= 5 tau_c(t) (self-consistent cutoff).

    For C ~ exp(-t/tau) this is tau (0.97 tau at the cutoff), the same as
    int C/C(0). Unlike int C/C(0) it measures how long the *integral* takes
    to settle when C has a large, fast initial part: the heat-flux and
    stress correlations of the patchy gas drop to ~20 % of C(0) within
    0.01 (collisions) and then carry most of their integral in a kinetic
    tail decaying over ~10; int C/C(0) is then ~0.01 and useless for a
    window. The floor keeps the cutoff from firing inside that initial
    drop; no slow process of this model lives below it."""
    if len(c) < 2 or not c[0] > 0:
        return float("nan")
    r = c / c[0]
    i0 = running_integral(lags, r)
    i1 = running_integral(lags, lags * r)
    for k in range(1, len(r)):
        if lags[k] >= TAU_FLOOR and i0[k] > 0 and lags[k] >= SOKAL_C * i1[k] / i0[k]:
            return float(i1[k] / i0[k])
    return float(i1[-1] / i0[-1]) if i0[-1] > 0 else float("nan")


def plateau(lags: np.ndarray, run: np.ndarray, t1: float, t2: float) -> float:
    """Time average of the running integral over [t1, t2]."""
    if not lags[0] <= t1 < t2 <= lags[-1]:
        return float("nan")
    inside = lags[(lags > t1) & (lags < t2)]
    pts = np.concatenate([[t1], inside, [t2]])
    vals = np.interp(pts, lags, run)
    return float(np.sum(0.5 * (vals[1:] + vals[:-1]) * np.diff(pts)) / (t2 - t1))


def channel_acfs(gk: GKData) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The correlation functions behind the transport coefficients
    (averaged over equivalent components; Ptr minus its squared mean)."""
    lags, c, mean = gk.correlation()

    def avg(names: list[str]) -> np.ndarray:
        return np.mean([c[n] for n in names], axis=0)

    jj, dd = avg(["Jx", "Jy", "Jz"]), avg(["JDx", "JDy", "JDz"])
    ss = avg(["JpJDx", "JpJDy", "JpJDz"])
    return lags, {"JJ": jj, "DD": dd, "ED": cross_from_sum(ss, jj, dd),
                  "shear": avg(SHEAR), "Ptr": c["Ptr"] - mean["Ptr"] ** 2}


def objective_window(gk: GKData) -> tuple[float, float, dict[str, float]]:
    """t1 = 5 max(tau_c) over the J, J_D and shear correlations, t2 = 3 t1."""
    lags, c, mean = gk.correlation()
    taus = {}
    for name, chans in WINDOW_CHANNELS.items():
        taus[name] = decay_time(lags, np.mean([c[n] for n in chans], axis=0))
    taus["Ptr"] = decay_time(lags, c["Ptr"] - mean["Ptr"] ** 2)
    tau = max(taus[k] for k in WINDOW_CHANNELS)
    t1 = PLATEAU_START * tau
    return t1, PLATEAU_SPAN * t1, taus


def gk_coefficients(gk: GKData, t1: float, t2: float, v: float, temp: float) -> tuple[dict, dict]:
    """Green-Kubo L_EE, L_DD, L_ED, eta (plateaus over [t1, t2]), the
    running integrals, and zeta_short_GK = the trace running integral at t2.

    zeta_short_GK is a cross-check only. rfmd correlates the raw tr(PV)/3,
    and the squared global mean is subtracted here. That biases C(t) by
    -Var(mean) = -2 tau_P var / T_run at every lag, and the products at lag
    t average over a subset of origins whose mean differs from the global
    one by O(sqrt(tau t var) / T_run); that difference enters multiplied by
    2 <PV>, and <PV> is ~8 times the standard deviation of PV (pilot B7,
    rho = 0.03). The reported zeta comes from the Einstein-Helfand trace,
    which removes the mean exactly (docs/DERIVATIONS.md §5)."""
    lags, a = channel_acfs(gk)
    runs = {"L_EE": running_integral(lags, a["JJ"]) / v,
            "L_DD": running_integral(lags, a["DD"]) / v,
            "L_ED": running_integral(lags, a["ED"]) / v,
            "eta": running_integral(lags, a["shear"]) / (v * temp),
            "zeta_GK": running_integral(lags, a["Ptr"]) / (v * temp)}
    res = {k: plateau(lags, runs[k], t1, t2) for k in ("L_EE", "L_DD", "L_ED", "eta")}
    res["zeta_short_GK"] = (float(np.interp(t2, lags, runs["zeta_GK"])) if t2 <= lags[-1]
                            else float("nan"))
    return res, {"lags": lags, **runs}


def derived(l_ee: float, l_ed: float, l_dd: float, temp: float, v: float, n_mol: int,
            nd: float, dh: float | None) -> dict:
    """Conductivities and mutual diffusion from the Onsager coefficients
    (docs/DERIVATIONS.md §5). `nd` is the mean number of bound dimers."""
    t2 = temp * temp
    res = {"lambda_eq": l_ee / t2}
    res["lambda_EE"] = res["lambda_eq"]   # alias: the name used before 2026-12
    if l_dd > 0:
        res["lambda_0"] = (l_ee - l_ed**2 / l_dd) / t2
        res["lambda_R"] = l_ed**2 / (l_dd * t2)
        res["h_ED"] = l_ed / l_dd
    else:
        res.update(lambda_0=float("nan"), lambda_R=float("nan"), h_ED=float("nan"))
    # Mutual diffusion. With species D (dimers, mass 2) and M (mass 1),
    # N_s = N_M + N_D species particles, x_D = N_D / N_s and zero momentum,
    # the Maxwell-Stefan interdiffusion current is J_c = J_D (1 + x_D) / 2,
    # so D_12 = (1 + x_D)^2 V L_DD / (4 N_s x_M x_D) (ideal mixture: the
    # thermodynamic factor is 1; its finite-density correction is not applied).
    n_s = n_mol - nd
    x_d = nd / n_s
    x_m = 1.0 - x_d
    res["x_D"] = x_d
    if x_d > 0:
        res["D_12"] = (1 + x_d) ** 2 * v * l_dd / (4 * n_s * x_m * x_d)
        # Butler-Brokaw with Delta H per dimer (k_B = 1):
        #   lambda_R = n_s D_12 dH^2 x_M x_D / (T^2 (1 + x_D)^2)  =  (dH/2)^2 L_DD / T^2
        if dh is not None:
            res["lambda_R_BB"] = n_s / v * res["D_12"] * dh**2 * x_m * x_d / (t2 * (1 + x_d) ** 2)
            res["h_ED_over_dH_half"] = res["h_ED"] / (0.5 * dh)
    return res


# ----------------------------------------------------------------------
# Transport: Einstein-Helfand
# ----------------------------------------------------------------------

def eh_integrals(s: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Flux integrals (rows x components) of the Einstein-Helfand channels,
    built to match the Green-Kubo channels: symmetric off-diagonal and
    normal-difference stress for eta, the trace for zeta."""
    def col(*names: str) -> np.ndarray:
        return np.stack([s[n] for n in names], axis=1)

    p = {a + b: s[f"IP{a}{b}"] for a in "xyz" for b in "xyz"}
    shear = np.stack([(p["xy"] + p["yx"]) / 2, (p["xz"] + p["zx"]) / 2, (p["yz"] + p["zy"]) / 2,
                      (p["xx"] - p["yy"]) / 2, (p["yy"] - p["zz"]) / 2, (p["zz"] - p["xx"]) / 2],
                     axis=1)
    tr = ((p["xx"] + p["yy"] + p["zz"]) / 3.0)[:, None]
    res = {"J": col("IJx", "IJy", "IJz"), "D": col("IJDx", "IJDy", "IJDz"),
           "shear": shear, "tr": tr}
    if "IJGx" in s:
        res["G"] = col("IJGx", "IJGy", "IJGz")
    return res


#: Einstein-Helfand products: name -> (integral A, integral B).
EH_PAIRS = {"JJ": ("J", "J"), "DD": ("D", "D"), "ED": ("J", "D"),
            "GG": ("G", "G"), "EG": ("J", "G"), "shear": ("shear", "shear"), "tr": ("tr", "tr")}


def eh_slopes(ints: dict[str, np.ndarray], t: np.ndarray, ds: float, t1: float, t2: float,
              blocks: int, pairs: dict[str, tuple[str, str]] | None = None
              ) -> tuple[dict[str, float], list[dict[str, float]], tuple[float, float]]:
    """Half the slope of G(l) = <dA(l) . dB(l)> / components between the
    lags t1 and t2, with dA(l) = A(t + l) - A(t) over all time origins.
    Returns the full estimates, the leave-one-block-out estimates (origins
    split into `blocks` contiguous blocks) and the lags used.

    The trace is the one flux with a non-zero mean (the pressure). Its
    increments are taken about the mean of the analysed interval,
    dA - <PV> l, which removes the mean exactly, and G(l) is divided by
    1 - l/T: for a flux integral that diffuses, the increments about the
    sample mean have <[dA - <PV> l]^2> = 2 D l (1 - l/T) (a Brownian
    bridge), so the uncorrected slope would be low by ~2 l/T."""
    pairs = EH_PAIRS if pairs is None else pairs
    l1, l2 = max(1, round(t1 / ds)), max(2, round(t2 / ds))
    if l2 <= l1:
        l2 = l1 + 1
    n = len(t)
    full: dict[str, float] = {}
    loo: list[dict[str, float]] = [{} for _ in range(blocks)]
    if n <= l2 + 1:
        return full, [], (l1 * ds, l2 * ds)
    span = float(t[-1] - t[0])
    if "tr" in ints:   # the trace about its mean over the interval
        p_mean = (ints["tr"][-1, 0] - ints["tr"][0, 0]) / span
        ints = {**ints, "tr": ints["tr"] - p_mean * (t - t[0])[:, None]}
    for name, (a, b) in pairs.items():
        if a not in ints or b not in ints:
            continue
        g_sum = np.zeros((blocks, 2))
        g_cnt = np.zeros((blocks, 2))
        for j, lag in enumerate((l1, l2)):
            da = ints[a][lag:] - ints[a][:-lag]
            db = da if a == b else ints[b][lag:] - ints[b][:-lag]
            q = np.mean(da * db, axis=1)
            if name == "tr":
                q = q / (1.0 - lag * ds / span)
            blk = np.arange(len(q)) * blocks // n     # origin -> block
            g_sum[:, j] = np.bincount(blk, weights=q, minlength=blocks)
            g_cnt[:, j] = np.bincount(blk, minlength=blocks)
        def slope(gs: np.ndarray, gc: np.ndarray) -> float:
            return float((gs[1] / gc[1] - gs[0] / gc[0]) / (2.0 * (l2 - l1) * ds))

        full[name] = slope(g_sum.sum(0), g_cnt.sum(0))
        for k in range(blocks):
            loo[k][name] = slope(g_sum.sum(0) - g_sum[k], g_cnt.sum(0) - g_cnt[k])
    return full, loo, (l1 * ds, l2 * ds)


def eh_coefficients(g: dict[str, float], v: float, temp: float, n_mol: int, nd: float,
                    nd_geom: float, dh: float | None) -> dict:
    """Transport coefficients from the Einstein-Helfand slopes."""
    res = {"L_EE": g["JJ"] / v, "L_DD": g["DD"] / v, "L_ED": g["ED"] / v,
           "eta": g["shear"] / (v * temp), "zeta": g["tr"] / (v * temp)}
    d = derived(res["L_EE"], res["L_ED"], res["L_DD"], temp, v, n_mol, nd, dh)
    res.update({k: d[k] for k in ("lambda_eq", "lambda_0", "lambda_R", "h_ED", "D_12") if k in d})
    if "lambda_R_BB" in d:
        res["lambda_R_BB"] = d["lambda_R_BB"]
    if "GG" in g:   # geometric dimer flux (r < 0.8) in place of the bound one
        res["L_DD_geom"], res["L_ED_geom"] = g["GG"] / v, g["EG"] / v
        dg = derived(res["L_EE"], res["L_ED_geom"], res["L_DD_geom"], temp, v, n_mol, nd_geom, dh)
        res.update(lambda_0_geom=dg["lambda_0"], lambda_R_geom=dg["lambda_R"],
                   D_12_geom=dg.get("D_12", float("nan")))
    return res


# ----------------------------------------------------------------------
# Transport: assembly
# ----------------------------------------------------------------------

def gk_set(gk: GKData, t1: float, t2: float, v: float, temp: float,
           n_mol: int, nd: float, dh: float | None) -> tuple[dict, dict]:
    """All Green-Kubo quantities of one accumulated correlator."""
    base, runs = gk_coefficients(gk, t1, t2, v, temp)
    base.update(derived(base["L_EE"], base["L_ED"], base["L_DD"], temp, v, n_mol, nd, dh))
    return base, runs


def zeta_full_window(t2: float, tau_chem: float, t_run: float) -> tuple[float, float, float]:
    """Lags [l1, l2] of zeta_full and the fraction of a chemical part
    exp(-t/tau_chem) that the slope over them misses (-(1/(l2 - l1))
    int_{l1}^{l2} tau e^{-l/tau} dl / tau): l1 = max(t2, 3 tau_chem),
    l2 = 3 l1, capped at T_run/10 (then l1 = l2/3)."""
    tau = tau_chem if np.isfinite(tau_chem) else 0.0
    l1 = max(t2, ZETA_FULL_START * tau)
    l2 = ZETA_FULL_SPAN * l1
    cap = FULL_LAG_FRACTION * t_run
    if l2 > cap:
        l2 = cap
        l1 = l2 / ZETA_FULL_SPAN
    miss = (tau / (l2 - l1) * (math.exp(-l1 / tau) - math.exp(-l2 / tau))
            if tau > 0 and l2 > l1 else 0.0)
    return l1, l2, miss


def self_diffusion(out: Path, tau_v: float, t_run: float) -> dict:
    """D_self = slope / 6 of the MSD, fitted over [5 tau_v, min(10 x that,
    T_run/10)] (at least three points), clear of the ballistic regime."""
    path = out / "msd.json"
    if not path.exists() or not np.isfinite(tau_v):
        return {}
    m = np.array(json.loads(path.read_text())["lag_msd"], dtype=float)
    if len(m) < 3:
        return {}
    ta = PLATEAU_START * tau_v
    tb = max(min(10.0 * ta, FULL_LAG_FRACTION * t_run), ta)
    sel = (m[:, 0] >= ta) & (m[:, 0] <= tb)
    if sel.sum() < 3:
        idx = np.where(m[:, 0] >= ta)[0][:3]
        if len(idx) < 3:
            return {"D_self_window": [ta, tb], "D_self_note": "MSD too short"}
        sel = np.zeros(len(m), bool)
        sel[idx] = True
    slope = np.polyfit(m[sel, 0], m[sel, 1], 1)[0]
    return {"D_self_MSD": float(slope / 6.0),
            "D_self_window": [float(m[sel, 0].min()), float(m[sel, 0].max())],
            "D_self_points": int(sel.sum())}


def transport(out: Path, s: dict[str, np.ndarray], meta: dict, n_mol: int, temp: float,
              nd: float, nd_geom: float, dh: float | None, window: tuple[float, float] | None,
              segs: Segments | None, skip: float, tau_nd: float, warnings: list[str]) -> dict:
    """Green-Kubo and Einstein-Helfand transport over the analysed interval."""
    v, ds = meta["volume"], meta["stride"]
    t = s["t"]
    t_run = float(t[-1] - t[0]) + ds if len(t) else 0.0
    res: dict = {"T_used": temp, "V": v, "N": n_mol, "ND_bound": nd}

    # --- the Green-Kubo data of the analysed interval
    seg_parts: list[GKData] = []
    if segs is not None:
        i0 = int(np.searchsorted(segs.t, skip - 1e-9)) if skip > 0 else -1
        if i0 >= len(segs.t) - 1:
            warnings.append("no complete correlator segment after --skip; using correlators.json")
            segs = None
        else:
            snaps = segs.snapshots
            base = snaps[i0] if i0 >= 0 else snaps[0] - snaps[0]
            gk = snaps[-1] - base
            prev = base
            for snap in snaps[i0 + 1:]:
                seg_parts.append(snap - prev)
                prev = snap
            res["gk_interval"] = [float(segs.t[i0]) if i0 >= 0 else 0.0, float(segs.t[-1])]
            res["gk_source"] = f"correlators_segments ({len(seg_parts)} segments)"
    if segs is None:
        gk = load_correlators(out)
        res["gk_source"] = "correlators.json (whole run)"
        if skip > 0:
            warnings.append("no correlators_segments: Green-Kubo and the MSD include the whole run; "
                            "--skip applies to statics, kinetics and Einstein-Helfand only")
    t_gk = (res["gk_interval"][1] - res["gk_interval"][0]) if "gk_interval" in res else t_run

    # --- window
    t1, t2, taus = objective_window(gk)
    res["tau_c"] = taus
    res["window_source"] = "objective: t1 = 5 tau_c(max of J, J_D, shear), t2 = 3 t1"
    if window is not None:
        t1, t2 = window
        res["window_source"] = "--window"
    res["window"] = [t1, t2]
    res["tau_ND_bound"] = tau_nd
    if not np.isfinite(t2) or t2 > gk.lags[gk.counts > 0][-1]:
        warnings.append(f"plateau window [{t1:.3g}, {t2:.3g}] beyond the correlator lags")

    # --- Green-Kubo values (errors filled in below)
    gk_val, runs = gk_set(gk, t1, t2, v, temp, n_mol, nd, dh)
    res["running"] = {k: {f"{lag:g}": float(np.interp(lag, runs["lags"], runs[k]))
                          for lag in PRINT_LAGS if lag <= runs["lags"][-1]}
                      for k in ("L_EE", "L_DD", "L_ED", "eta", "zeta_GK")}

    # --- Einstein-Helfand over the analysed series
    n_blocks = min(EH_BLOCKS, int(t_run / (EH_MIN_T2_PER_BLOCK * t2))) if t2 > 0 else 0
    n_blocks = max(n_blocks, 1)
    ints = eh_integrals(s)
    g_full, g_loo, (e1, e2) = eh_slopes(ints, t, ds, t1, t2, n_blocks)
    eh: dict = {}
    eh_loo: list[dict] = []
    if g_full:
        eh = eh_coefficients(g_full, v, temp, n_mol, nd, nd_geom, dh)
        eh_loo = [eh_coefficients(g, v, temp, n_mol, nd, nd_geom, dh) for g in g_loo] if n_blocks >= 2 else []
        res["eh_lags"] = [e1, e2]
        res["eh_blocks"] = n_blocks if eh_loo else 0
    src_eh = f"EH jackknife, {n_blocks} blocks"
    eh_se = {k: jackknife_se([r[k] for r in eh_loo]) if eh_loo else float("nan") for k in eh}
    for k, val in eh.items():
        res[f"{k}_EH"] = est(val, eh_se[k], src_eh if eh_loo else "none")

    # --- bulk viscosity: Einstein-Helfand trace only (see gk_coefficients)
    if "zeta_EH" in res:
        res["zeta_short"] = res.pop("zeta_EH")
        res["zeta"] = res["zeta_short"]   # alias read by tools/aggregate.py
        l1f, l2f, miss = zeta_full_window(t2, tau_nd, t_run)
        nbf = max(min(EH_BLOCKS, int(t_run / (EH_MIN_T2_PER_BLOCK * l2f))), 1)
        gf, gf_loo, (f1, f2) = eh_slopes(ints, t, ds, l1f, l2f, nbf, {"tr": ("tr", "tr")})
        res["zeta_full_lags"] = [f1, f2]
        res["zeta_full_chem_missed"] = miss
        if gf:
            zf = [g["tr"] / (v * temp) for g in gf_loo] if nbf >= 2 else []
            res["zeta_full"] = est(gf["tr"] / (v * temp), jackknife_se(zf) if zf else float("nan"),
                                   f"EH jackknife, {nbf} blocks" if zf else "none (run < 4 l2)")
        if miss > 0.05:
            warnings.append(f"zeta_full: lags capped at T_run/{1 / FULL_LAG_FRACTION:.0f}; it misses "
                            f"~{100 * miss:.0f}% of a chemical part with tau_int(N_D) = {tau_nd:.3g}")

    # --- errors of the Green-Kubo values
    if len(seg_parts) >= 2:
        loo = [gk_set(gk - part, t1, t2, v, temp, n_mol, nd, dh)[0] for part in seg_parts]
        src = f"GK segments jackknife ({len(seg_parts)})"
        gk_se = {k: jackknife_se([r[k] for r in loo]) for k in gk_val}
        # per-segment estimates for tools/aggregate.py (pooling across replicas)
        res["segments"] = []
        for part in seg_parts:
            sv = gk_coefficients(part, t1, t2, v, temp)[0]
            # zeta is pooled per replica (aggregate.py): a segment's own
            # mean would bias its trace correlation by -2 tau_P var / T_seg.
            del sv["zeta_short_GK"]
            sv["weight"] = float(part.samples)
            res["segments"].append(sv)
    else:
        # No segments: borrow the relative error of the matching EH estimate.
        src = (f"borrowed: GK value x relative EH jackknife error ({n_blocks} blocks)"
               if eh_loo else "none")
        name_eh = {"zeta_short_GK": "zeta", "lambda_EE": "lambda_eq",
                   "h_ED_over_dH_half": "h_ED"}
        gk_se = {}
        for k, val in gk_val.items():
            e = name_eh.get(k, k)
            rel = eh_se.get(e, float("nan")) / abs(eh[e]) if eh.get(e) else float("nan")
            gk_se[k] = abs(val) * rel
    for k, val in gk_val.items():
        res[k] = est(val, gk_se.get(k, float("nan")), src)
    if dh is not None:
        res["dH"] = dh

    # --- self-diffusion
    vacf = [c for c in ("Vx", "Vy", "Vz") if c in gk.channels]
    if vacf:
        lags, c, _ = gk.correlation()
        tau_v, src_v = decay_time(lags, np.mean([c[n] for n in vacf], axis=0)), "VACF"
    else:
        tau_v = max(taus[k] for k in WINDOW_CHANNELS)
        src_v = "max tau_c of the window channels (no VACF channel)"
    res.update(self_diffusion(out, tau_v, t_gk))
    res["D_self_tau_source"] = src_v
    if skip > 0 and "D_self_MSD" in res:
        # msd.json is cumulative from the start of the sampling, with or
        # without correlator segments: --skip never applies to it.
        res["D_self_note"] = "MSD of the whole run (cumulative from the start of sampling)"
        if segs is not None:
            warnings.append("D_self: msd.json covers the whole run; --skip does not apply to it")
    return res


# ----------------------------------------------------------------------
# Structure, reaction enthalpy, driver
# ----------------------------------------------------------------------

def structure(out: Path, n_mol: int, skip: float) -> dict:
    """S(k) = <|rho_k|^2> / N of the centres of mass at the sampled wave
    vectors (averaged over the three axes for each |k|), over the analysed
    interval and its first and second half separately: S(k_min) >> 1, or
    growing in time, flags clustering or phase separation."""
    meta = json.loads((out / "modes.json").read_text())
    qs = np.array(meta["wave_vectors"])
    ncol = 1 + 8 * len(qs)
    raw = np.fromfile(out / "modes.bin", dtype=meta["dtype"])
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    raw = raw[raw[:, 0] >= skip]
    if len(raw) < 4:
        return {}
    res = {}
    # Group the wave vectors by |k| rounded to 6 decimals. (Comparing |k| with
    # the rounded value by np.isclose missed small |k| in long HEX boxes, where
    # rounding moves |k| by more than isclose's relative tolerance.)
    kround = np.round(np.linalg.norm(qs, axis=1), 6)
    for k in sorted(set(kround)):
        idx = np.where(kround == k)[0]
        sk = np.mean([raw[:, 1 + 8 * i] ** 2 + raw[:, 2 + 8 * i] ** 2 for i in idx], axis=0) / n_mol
        h = len(sk) // 2
        res[f"S({k:.4f})"] = (float(sk.mean()), float(sk[:h].mean()), float(sk[h:].mean()))
    return res


def family_member(potential: dict, families: list[Path] | None = None) -> dict | None:
    """The row of a family file whose eps_b and u_h equal the run's
    Potential (to rounding), with the file it came from."""
    files = families if families is not None else sorted((REPO / "data").glob("family_*.json"))
    for path in files:
        try:
            fam = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        for row in fam.get("rows", []):
            p = row.get("params", {})
            if all(k in p and k in potential
                   and math.isclose(p[k], potential[k], rel_tol=1e-12, abs_tol=1e-14)
                   for k in ("eps_b", "u_h")) and "dH_vH_T1" in row:
                return {"name": row["name"], "dH": float(row["dH_vH_T1"]), "family": str(path)}
    return None


def analyse(out: Path, window: tuple[float, float] | None = None, dh: str | float | None = "auto",
            skip: float = 0.0, families: list[Path] | None = None) -> dict:
    """Analyse one output directory; see the module docstring."""
    # Partial runs (before their first checkpoint) have no summary yet.
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    inp = load_input(out)
    n_mol = int(inp["N"])
    s_all, meta = load_series(out)
    keep = s_all["t"] >= skip
    s = {k: x[keep] for k, x in s_all.items()}
    warnings: list[str] = []
    res: dict = {"run": str(out), "label": summary.get("label", inp.get("Label", "")),
                 "integrator": inp.get("Integrator"), "dt": inp["Dt"],
                 "ensemble": inp["Production"]["Ensemble"], "T_nominal": inp.get("Temperature"),
                 "skip": skip, "N": n_mol, "V": meta["volume"], "warnings": warnings}
    for key in ("production_wall_seconds", "max_abs_momentum", "equilibration_time", "finished"):
        if key in summary:
            res[key] = summary[key]
    if len(s["t"]) < 2 * STATIC_BLOCKS:
        warnings.append(f"only {len(s['t'])} series rows after --skip {skip:g}")
        res["time"] = 0.0
        return res
    t_a = max(skip, 0.0)
    res["interval"] = [t_a, float(s["t"][-1])]
    res["time"] = float(s["t"][-1]) - t_a

    # reaction enthalpy
    member = family_member(inp.get("Potential", {}), families)
    if member:
        res["member"] = member["name"]
    if dh == "auto" or dh is None:
        dh_val = member["dH"] if member else None
        res["dH_source"] = (f"auto: {member['name']} dH_vH_T1 in {Path(member['family']).name}"
                            if member else "auto: no family member matches; Butler-Brokaw skipped")
        if member is None:
            warnings.append("--dH auto: the Potential matches no family row; give --dH")
    else:
        dh_val = float(dh)
        res["dH_source"] = "--dH"
    res["dH"] = dh_val

    res["statics"] = statics(s, meta, n_mol, warnings)
    res["T_measured"] = res["statics"]["T_meas"]
    res["kinetics"] = kinetics(out, s, meta, n_mol, t_a)
    res["structure"] = structure(out, n_mol, skip) if (out / "modes.json").exists() else {}
    if inp["Production"]["Ensemble"] == "Nve" and (out / "correlators.json").exists():
        st = res["statics"]
        res["transport"] = transport(out, s, meta, n_mol, st["T_meas"]["value"],
                                     st["ND_bound"]["value"], st["ND_geom"]["value"], dh_val,
                                     window, load_segments(out), skip, st["ND_bound"]["tau"],
                                     warnings)
    return res


def jsonable(x):
    """`x` with every non-finite float replaced by None (strict JSON)."""
    if isinstance(x, dict):
        return {k: jsonable(val) for k, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(val) for val in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def fmt(x) -> str:
    if isinstance(x, dict) and "value" in x:
        txt = f"{x['value']:.5g} +- {x['se']:.2g}"
        extra = [x["src"]] if x.get("src") else []
        if "tau" in x and np.isfinite(x["tau"]):
            extra.append(f"tau_int {x['tau']:.3g}")
        if x.get("flag"):
            extra.append("FLAG tau_int > T/40")
        return txt + (f"  [{', '.join(extra)}]" if extra else "")
    if isinstance(x, tuple) and len(x) == 2:
        return f"{x[0]:.5g} +- {x[1]:.2g}"
    if isinstance(x, float):
        return f"{x:.5g}"
    if isinstance(x, list) and x and all(isinstance(e, float) for e in x):
        return "[" + ", ".join(f"{e:.4g}" for e in x) + "]"
    if isinstance(x, dict):
        return ", ".join(f"{k}: {fmt(val)}" for k, val in x.items())
    return str(x)


def report(r: dict) -> None:
    """Print one result."""
    print(f"== {r['run']}  [{r['label']}]  {r['integrator']} dt {r['dt']}  "
          f"time {r['time']:.0f} after skip {r['skip']:g}")
    tm = r.get("T_measured")
    print(f"   T nominal {r['T_nominal']}   T measured {fmt(tm) if tm else 'n/a'}")
    print(f"   member {r.get('member', '?')}   dH {r.get('dH')}   ({r.get('dH_source', '')})")
    for key in ("production_wall_seconds", "max_abs_momentum"):
        if key in r:
            print(f"   {key} {fmt(r[key])}")
    for section in ("statics", "kinetics", "structure", "transport"):
        for k, val in r.get(section, {}).items():
            if k == "segments":
                print(f"   {section:9s} {k:18s} {len(val)} segment estimates (in --json)")
                continue
            print(f"   {section:9s} {k:18s} {fmt(val)}")
    for w in r["warnings"]:
        print(f"   WARNING: {w}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring and docs/DERIVATIONS.md §5.")
    ap.add_argument("runs", nargs="+", type=Path, help="run output directories")
    ap.add_argument("--skip", type=float, default=0.0,
                    help="discard t < SKIP (time units of the output clock, which starts at 0 "
                         "with the sampling) from statics, kinetics, EH and, with segments, GK")
    ap.add_argument("--window", nargs=2, type=float, default=None, metavar=("T1", "T2"),
                    help="override the objective plateau window (time units)")
    ap.add_argument("--dH", default="auto",
                    help="reaction enthalpy per dimer for Butler-Brokaw: 'auto' (default) takes "
                         "dH_vH_T1 of the family member matching the run's Potential, or a number")
    ap.add_argument("--family", type=Path, action="append",
                    help="family file(s) for --dH auto (default: data/family_*.json)")
    ap.add_argument("--json", type=Path, help="write all results to this file")
    args = ap.parse_args()
    dh = args.dH if args.dH == "auto" else float(args.dH)
    results = []
    for out in args.runs:
        r = analyse(out, tuple(args.window) if args.window else None, dh, args.skip, args.family)
        results.append(r)
        report(r)
    if args.json:
        args.json.write_text(json.dumps(jsonable(results), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
