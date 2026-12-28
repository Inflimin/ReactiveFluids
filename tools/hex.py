#!/usr/bin/env python3
"""Thermal conductivity from a HEX (heat-exchange NEMD) run's profiles.

    python3 tools/hex.py RUN/out [RUN/out ...] [--skip auto|T]
                         [--margin-length L] [--json [FILE]]
    python3 tools/hex.py RUN/out [...] --stationarity [--segments N]

Input: `profiles.json` and `profiles.bin` written by `rfmd` (src/nemd.rs,
src/run.rs). One row per block: `t_end`, the energy added to the hot slab
since the start of sampling (cumulative), then per bin the columns
`bin_columns` (n, T_trans, T_rot, x_bound, x_geom, phi).

What it does (docs/DERIVATIONS.md §6 has the derivations):

1. **Measured flux.** `nemd::exchange` skips an exchange (and adds nothing)
   when a slab holds fewer than two molecules or too little kinetic energy.
   The flux of each block is therefore taken from the exchanged energy,
   `J = d(exchanged) / (2 A dt_block)` (`A = Lx Ly`; two faces per slab),
   not from the nominal `Flux` of the input. A warning is printed when the
   two differ by more than 1e-3 (relative). Every conductivity below uses
   the measured flux.
2. **Folding.** The two halves of the periodic box are folded onto one
   hot-to-cold coordinate `zeta` in [0, Lz/2] (0 = centre of the hot slab,
   Lz/2 = centre of the cold slab).
3. **Stationarity (`--skip auto`, the default).** The per-block interior
   slope is fitted to `a + b exp(-t/tau1)` (block averages of the
   exponential); blocks that start before `3 tau1` are dropped. A warning
   is printed when the fit finds no significant transient (nothing is
   skipped) or when less than 1/3 of the run is left. `--skip T` (a
   number) drops the blocks starting before `T` instead.

   *Fallback when the transient is as long as the run.* If `3 tau1` would
   leave less than `MIN_KEEP_FRACTION` (1/3) of the run, or `tau1` sits at
   the upper end of the search range, the fit cannot tell a relaxation
   from a slow fluctuation: in a stationary run the interior slope is
   correlated over the slowest thermal (and chemical) mode, which in long
   boxes is not short against the run, and fitting `tau1` over a grid then
   finds "significant" transients by chance (the residual autocorrelation
   that normalises the significance is underestimated after a slow
   component has been fitted away). Before this fallback such runs either
   aborted ("only N blocks start after skip") or lost two thirds of the
   data. Now a split-half test decides: the mean interior slope of the
   first and second half of the run (by blocks) differ by `z` combined
   standard errors (errors from the variance and `tau_int` of the whole
   series after removing a constant, a step between the halves and a
   linear trend, i.e. under the hypothesis of stationarity plus whatever
   change the test looks for). If `|z| < DRIFT_Z` (5) the halves agree, the fitted
   transient is treated as a fluctuation and nothing is skipped
   (warning). Otherwise the run is flagged NOT STATIONARY
   (`"stationary": false` in the JSON) and only the last third is used,
   as before. The skip decision is recorded in `skip_reason` and the
   split-half numbers in `split_half`.
   *Calibration.* With only 5-10 correlation times per run the
   `tau_int` error underestimates the true error of the half means, so
   `z` is wider than a unit normal: on the stationary generator of
   `tools/test_hex.py` (`SLOW`, `tau_int` about 10 of 100 blocks; 300
   seeds) its standard deviation is 1.9 and |z| > 3 in 11 % of the seeds.
   The threshold is therefore 5, not 3. Of those 300 stationary seeds 38
   have a fit significance >= 9, 20 reach the fallback and 2 of these
   20 (0.7 % of all seeds) are flagged NOT STATIONARY; with 3 it would be
   16 of 20. A linear drift of the profile amplitude by 40 % over the run
   is flagged in 16 of 20 seeds, by 60 % or more in 20 of 20. (The
   earlier version of this test, with each half's mean removed and
   threshold 3, flagged 8 of the 20 stationary fallback runs.) A flagged
   run loses two thirds of its data but stays unbiased; an undetected
   drift biases it. The `--stationarity` output should always be
   looked at for runs that reach the fallback.
   `--stationarity [--segments N]` prints diagnostics of the temperature
   profile in N consecutive segments of the run (default 4) without
   applying any skip, so it works for runs that the analysis rejects.
4. **Errors.** Every block-level quantity is a correlated series; its
   standard error is `sqrt(2 tau_int var / n)` with Sokal's integrated
   autocorrelation time `tau_int` (automatic window, c = 5), in units of
   blocks. The conductivities are ratios of the measured flux and a mean
   temperature difference; their errors are propagated from the error of
   that difference.

Conductivities reported (`F` = measured flux, `w` = slab width):

* `lambda_interior`: `F / |dT/dzeta|`, straight-line fit to the folded T
  over the interior, leaving out `--margin-length` (sigma) next to each slab
  (Knudsen layers). The default margin is one mean free path
  `1 / (sqrt(2) pi n)` (sigma = 1) at the measured density. The fit is also
  printed for margins of 5, 10 and 20 sigma (where at least 4 bins remain).
* `lambda_e2e_edge` (edge-to-edge): `F (Lz/2 - w) / (T_edge,hot - T_edge,cold)`.
  `T_edge` is the interior profile extrapolated to the slab edge with a
  straight line through the `EDGE_BINS` bins just outside the slab. This is
  the conductance of the whole region between the slabs, including the
  Knudsen layers and any curvature near the slabs (finite-rate chemistry),
  but excluding the inside of the slabs. (Extrapolating the interior *fit*
  line instead would reproduce `lambda_interior` identically.)
* `lambda_e2e_slab` (slab-centre / slab-mean): `F (Lz/2) / (Tbar_hot - Tbar_cold)`
  with the slab-mean temperatures and the slab-centre distance. Inside a
  slab the uniform source makes the profile parabolic, so even for pure
  conduction this is biased high by `(Lz/2) / (Lz/2 - 2w/3)` (15/14 for 20
  slabs); it is kept for comparison with older analyses.
* `jump_fraction`: slab mean minus the interior fit line at the slab edge,
  hot plus cold, as a fraction of `Tbar_hot - Tbar_cold`. Pure conduction
  with uniform slab sources gives `(w/3) / (Lz/2 - 2w/3)`, also printed;
  the excess is the Knudsen jump plus any chemistry.

Composition: the fraction of molecules in bound dimers at the hot and cold
slab and its interior slope. T is the kinetic temperature with 5 degrees of
freedom per molecule (3 translational, 2 rotational).

The functions `fold`, `Geometry` and `estimators` are imported by
`tools/brokaw.py` so the continuum theory is analysed on exactly the same
definitions.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Bins just outside a slab used to extrapolate the profile to the slab edge.
EDGE_BINS = 2
#: Margins (sigma) for the printed sensitivity of `lambda_interior`.
MARGIN_SCAN = (5.0, 10.0, 20.0)
#: Relative deviation of measured from nominal flux that triggers a warning.
FLUX_TOLERANCE = 1e-3
#: Significance of the relaxation fit above which a transient is considered.
SIGNIFICANCE_MIN = 9.0
#: Smallest fraction of the run that `--skip auto` keeps without the split-half test.
MIN_KEEP_FRACTION = 1.0 / 3.0
#: |z| of the split-half test above which a run counts as drifting. Not 3:
#: the split-half z is not a unit normal when the correlation time is not
#: short against the run (see `split_half` and the module docstring,
#: item 3, for the calibration).
DRIFT_Z = 5.0


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------

def load(out: Path) -> tuple[dict, np.ndarray]:
    """`profiles.json` and the complete rows of `profiles.bin`."""
    meta = json.loads((out / "profiles.json").read_text())
    ncol = 2 + meta["bins"] * len(meta["bin_columns"])
    raw = np.fromfile(out / "profiles.bin", dtype=meta["dtype"])
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    return meta, raw


def per_bin(meta: dict, raw: np.ndarray, name: str) -> np.ndarray:
    """Column `name` of every bin: shape (rows, bins)."""
    k = meta["bin_columns"].index(name)
    ncols = len(meta["bin_columns"])
    return raw[:, 2 + k :: ncols]


def cross_section(meta: dict, out: Path) -> float:
    """`A = Lx Ly` from profiles.json; older outputs without `area` get it
    from the volume (series.json) divided by `lz`."""
    if "area" in meta:
        return float(meta["area"])
    series = out / "series.json"
    if series.exists():
        vol = json.loads(series.read_text()).get("volume")
        if vol:
            return float(vol) / meta["lz"]
    raise SystemExit(f"{out}: profiles.json has no 'area' and series.json no 'volume'")


# ----------------------------------------------------------------------
# Geometry and estimators (shared with tools/brokaw.py)
# ----------------------------------------------------------------------

def fold(x: np.ndarray, bins: int, slabs: int) -> np.ndarray:
    """Average the two halves of the box onto `zeta` = distance from the
    centre of the hot slab (slab `slabs/2`, i.e. z in [L/2, L/2 + L/slabs)).
    Index k of the result is the bin centred at zeta = (k + 1/2) L/bins;
    the last index is next to the centre of the cold slab (slab 0)."""
    bpp = bins // slabs
    if bins % slabs or bpp % 2:
        raise SystemExit("hex.py needs bins = (even number) x slabs")
    c = bins // 2 + bpp // 2                      # first bin above the hot-slab centre
    y = np.roll(x, -c, axis=-1)                   # y[k] = x[k + c]
    half = bins // 2
    return 0.5 * (y[..., :half] + y[..., ::-1][..., :half])


def mean_free_path(n: float) -> float:
    """Hard-sphere estimate `1 / (sqrt(2) pi n sigma^2)`, sigma = 1."""
    return 1.0 / (math.sqrt(2.0) * math.pi * n)


@dataclass(frozen=True)
class Geometry:
    """The folded HEX cell: `bins` bins and `slabs` slabs on [0, lz)."""

    lz: float
    bins: int
    slabs: int

    @property
    def half(self) -> int:            # folded bins
        return self.bins // 2

    @property
    def bin_width(self) -> float:
        return self.lz / self.bins

    @property
    def slab_width(self) -> float:
        return self.lz / self.slabs

    @property
    def slab_bins(self) -> int:       # folded bins inside each half slab
        return self.bins // self.slabs // 2

    @property
    def zeta(self) -> np.ndarray:     # folded bin centres
        return (np.arange(self.half) + 0.5) * self.bin_width

    @property
    def edges(self) -> tuple[float, float]:
        """zeta of the hot and the cold slab edge."""
        return 0.5 * self.slab_width, 0.5 * self.lz - 0.5 * self.slab_width

    def margin_bins(self, length: float) -> int:
        """Whole bins needed to leave out `length` next to a slab."""
        return int(math.ceil(length / self.bin_width - 1e-9))

    def interior(self, margin_bins: int) -> slice:
        return slice(self.slab_bins + margin_bins, self.half - self.slab_bins - margin_bins)

    def interior_size(self, margin_bins: int) -> int:
        return max(0, self.half - 2 * self.slab_bins - 2 * margin_bins)

    def conduction_jump_fraction(self) -> float:
        """`jump_fraction` of pure conduction with uniform slab sources."""
        w = self.slab_width
        return (w / 3.0) / (0.5 * self.lz - 2.0 * w / 3.0)


def _line(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares line through (z, y[..., k]): slope, intercept (vectorised
    over the leading axes of y)."""
    zc = z - z.mean()
    slope = (y * zc).sum(-1) / (zc * zc).sum()
    return slope, y.mean(-1) - slope * z.mean()


def differences(tf: np.ndarray, xf: np.ndarray, g: Geometry, margin_bins: int) -> dict[str, np.ndarray]:
    """The block-level (linear) quantities behind every estimator, for one
    folded profile or a stack of them (last axis = folded bins):

    * `slope`: dT/dzeta of the interior fit (negative);
    * `dT_edge`: T_edge,hot - T_edge,cold (edge-to-edge);
    * `dT_slab`: Tbar_hot - Tbar_cold (slab means);
    * `jump`: slab means minus the fit line at the slab edges, summed;
    * `x_hot`, `x_cold`, `x_slope`: the same for the composition column.
    """
    z = g.zeta
    inner = g.interior(margin_bins)
    if g.interior_size(margin_bins) < 2:
        raise ValueError("no interior bins left for this margin")
    slope, icpt = _line(z[inner], tf[..., inner])
    sb = g.slab_bins
    hot, cold = slice(0, sb), slice(g.half - sb, g.half)
    e_hot, e_cold = g.edges
    near_hot = slice(sb, sb + EDGE_BINS)
    near_cold = slice(g.half - sb - EDGE_BINS, g.half - sb)
    a_h, b_h = _line(z[near_hot], tf[..., near_hot])
    a_c, b_c = _line(z[near_cold], tf[..., near_cold])
    t_hot, t_cold = tf[..., hot].mean(-1), tf[..., cold].mean(-1)
    return {
        "slope": slope,
        "dT_edge": (a_h * e_hot + b_h) - (a_c * e_cold + b_c),
        "dT_slab": t_hot - t_cold,
        "jump": (t_hot - (slope * e_hot + icpt)) + ((slope * e_cold + icpt) - t_cold),
        "x_hot": xf[..., hot].mean(-1),
        "x_cold": xf[..., cold].mean(-1),
        "x_slope": _line(z[inner], xf[..., inner])[0],
    }


def estimators(tf: np.ndarray, xf: np.ndarray, g: Geometry, flux: float, margin_bins: int) -> dict[str, float]:
    """All conductivities of one (mean) folded profile, as defined in the
    module docstring. Used for the MD profile and by tools/brokaw.py for
    the continuum solution."""
    d = differences(tf, xf, g, margin_bins)
    return {
        "lambda_interior": float(-flux / d["slope"]),
        "lambda_e2e_edge": float(flux * (0.5 * g.lz - g.slab_width) / d["dT_edge"]),
        "lambda_e2e_slab": float(flux * 0.5 * g.lz / d["dT_slab"]),
        "jump_fraction": float(d["jump"] / d["dT_slab"]),
        "x_bound_hot": float(d["x_hot"]),
        "x_bound_cold": float(d["x_cold"]),
        "dx_bound_dzeta": float(d["x_slope"]),
    }


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def tau_int(x: np.ndarray, c: float = 5.0) -> float:
    """Sokal's integrated autocorrelation time (in samples) with the
    automatic window: the smallest M with M >= c tau(M). At least 1/2."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 4:
        return 0.5
    d = x - x.mean()
    var = d @ d / n
    if var == 0.0:
        return 0.5
    f = np.fft.rfft(d, 2 * n)
    rho = np.fft.irfft(f * np.conj(f))[:n] / (n * var)
    tau = 0.5
    for m in range(1, n):
        tau += rho[m]
        if m >= c * tau:
            break
    return max(0.5, float(tau))


def mean_se(x: np.ndarray) -> tuple[float, float, float]:
    """Mean, standard error `sqrt(2 tau_int var / n)` and `tau_int`."""
    x = np.asarray(x, float)
    t = tau_int(x)
    n = len(x)
    se = math.sqrt(2.0 * t * x.var(ddof=1) / n) if n > 1 else float("nan")
    return float(x.mean()), se, t


def segment_mean_se(x: np.ndarray, tau: float) -> tuple[float, float, float]:
    """Mean and standard error of a segment with a given `tau_int` (from
    the whole series; `stationarity`)."""
    x = np.asarray(x, float)
    n = len(x)
    se = math.sqrt(2.0 * tau * x.var(ddof=1) / n) if n > 1 else float("nan")
    return float(x.mean()), se, float(tau)


def ratio(num: float, den: tuple[float, float, float]) -> tuple[float, float]:
    """`num / den` with the error of the denominator propagated."""
    v = num / den[0]
    return v, abs(v) * den[1] / abs(den[0])


def relaxation_fit(t0: np.ndarray, t1: np.ndarray, y: np.ndarray) -> dict:
    """Fit block averages of `a + b exp(-t/tau)` over blocks [t0, t1].

    `tau` is scanned on a logarithmic grid (from a quarter block to three
    run lengths) with `a`, `b` from linear least squares at each `tau`.
    `significance` is the drop of the residual sum of squares against a
    constant, in units of the residual variance per point corrected for
    the autocorrelation of the residuals (roughly a chi^2 with 1-2
    degrees of freedom); `edge` is true when the best `tau` is at the end
    of the grid."""
    dt = t1 - t0
    grid = np.geomspace(0.25 * dt.min(), 3.0 * t1.max(), 400)
    best = None
    for tau in grid:
        basis = tau / dt * (np.exp(-t0 / tau) - np.exp(-t1 / tau))
        a = np.vstack([np.ones_like(y), basis]).T
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        rss = float(((a @ coef - y) ** 2).sum())
        if best is None or rss < best[0]:
            best = (rss, tau, coef, a @ coef)
    rss, tau, coef, model = best
    rss0 = float(((y - y.mean()) ** 2).sum())
    n = len(y)
    resid_var = rss / max(n - 3, 1) * 2.0 * tau_int(y - model)
    return {
        "tau1": float(tau), "a": float(coef[0]), "b": float(coef[1]),
        "significance": (rss0 - rss) / resid_var if resid_var > 0 else float("inf"),
        "edge": bool(tau in (grid[0], grid[-1])),
    }


def split_half(y: np.ndarray) -> dict:
    """Means of the first and the second half of a block series and their
    difference in combined standard errors, `z = (second - first) /
    sqrt(se1^2 + se2^2)`. The errors use one variance and one `tau_int`
    for both halves, from the residuals of the whole series after a fit
    of a constant, a step between the halves and a linear trend: `tau_int`
    of a half alone is biased low when the correlation time is not short
    against the half, the raw whole series would count a drift as noise
    (on 100 blocks its `z` never exceeds 3, however large the drift), and
    removing only the two half means leaves a linear drift inside each
    half in the residuals, which caps `z` near 5. Even so `tau_int` is
    biased low when the correlation time is not short against the run, so
    `z` is wider than a unit normal; see `DRIFT_Z`."""
    y = np.asarray(y, float)
    n = len(y)
    h = n // 2
    m1, m2 = float(y[:h].mean()), float(y[h:].mean())
    if n < 6:
        return {"first": [m1, float("nan")], "second": [m2, float("nan")], "z": 0.0,
                "tau_int_blocks": float("nan")}
    t = np.arange(n) - 0.5 * (n - 1)
    a = np.vstack([np.ones(n), (np.arange(n) >= h).astype(float), t]).T
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    r = y - a @ coef
    ti = tau_int(r)
    var = float(r @ r) / (n - 3)
    s1, s2 = math.sqrt(2.0 * ti * var / h), math.sqrt(2.0 * ti * var / (n - h))
    comb = math.hypot(s1, s2)
    z = (m2 - m1) / comb if comb > 0 else (0.0 if m2 == m1 else math.inf)
    return {"first": [m1, s1], "second": [m2, s2], "z": float(z), "tau_int_blocks": float(ti)}


def choose_skip(t0: np.ndarray, t1: np.ndarray, slopes: np.ndarray, fit: dict,
                block: float) -> tuple[float, str, bool, dict, str | None]:
    """The `--skip auto` decision (module docstring, item 3).

    Returns `(skip_t, reason, stationary, split, warning)`; `split` is the
    split-half test of the whole series (always computed)."""
    run_time = t1[-1] - t0[0]
    split = split_half(slopes)
    if fit["significance"] < SIGNIFICANCE_MIN:
        return 0.0, "no significant transient", True, split, (
            f"no significant transient in the interior slope (significance "
            f"{fit['significance']:.3g}); nothing skipped")
    at_edge = fit["edge"] and fit["tau1"] > block
    limit = t0[0] + (1.0 - MIN_KEEP_FRACTION) * run_time
    if not at_edge and 3.0 * fit["tau1"] <= limit:
        return 3.0 * fit["tau1"], "3 tau1", True, split, None
    what = (f"relaxation time {fit['tau1']:.3g} at the upper end of the search range" if at_edge
            else f"3 tau1 = {3.0 * fit['tau1']:.6g} would leave less than "
                 f"{MIN_KEEP_FRACTION:.2g} of the run {run_time:.6g}")
    if abs(split["z"]) < DRIFT_Z:
        return 0.0, "split-half test: halves agree", True, split, (
            f"{what} (significance {fit['significance']:.3g}), but the mean interior slopes of the "
            f"two halves agree (z = {split['z']:+.2f}, |z| < {DRIFT_Z:g}): treated as a slow "
            f"fluctuation, nothing skipped")
    return limit, "split-half test: drift, last third", False, split, (
        f"NOT STATIONARY: {what} and the two halves differ (z = {split['z']:+.2f}); only the "
        f"last third is used")


# ----------------------------------------------------------------------
# Analysis of one run
# ----------------------------------------------------------------------

@dataclass
class Blocks:
    """The block series of one run, folded, before any skip."""

    meta: dict
    g: Geometry
    area: float
    block: float
    nominal: float
    t0: np.ndarray            # block start times
    t1: np.ndarray            # block end times
    energy: np.ndarray        # energy exchanged in each block
    tf: np.ndarray            # folded temperature (blocks x folded bins)
    xf: np.ndarray            # folded x_bound
    density: np.ndarray       # number density per block
    margin_length: float
    mb: int                   # interior margin in bins
    warnings: list


def prepare(out: Path, margin_length: float | None = None) -> Blocks:
    """Read a run and fold its block profiles (shared by `analyse` and
    `stationarity`)."""
    meta, raw = load(out)
    if len(raw) < 4:
        raise SystemExit(f"{out}: only {len(raw)} profile blocks")
    g = Geometry(meta["lz"], meta["bins"], meta["slabs"])
    area = cross_section(meta, out)
    block = float(meta["block_time"])
    warnings: list[str] = []

    # Block boundaries and the energy exchanged in every block (the first
    # block starts at t_end - block_time; `exchanged` starts at 0).
    t1 = raw[:, 0]
    t0 = np.concatenate([[t1[0] - block], t1[:-1]])
    energy = np.diff(raw[:, 1], prepend=0.0)

    temp = (3.0 * per_bin(meta, raw, "T_trans") + 2.0 * per_bin(meta, raw, "T_rot")) / 5.0
    tf = fold(temp, g.bins, g.slabs)
    xf = fold(per_bin(meta, raw, "x_bound"), g.bins, g.slabs)
    density = per_bin(meta, raw, "n").sum(1) / (area * g.lz)

    if margin_length is None:
        margin_length = mean_free_path(float(density.mean()))
    mb = g.margin_bins(margin_length)
    if g.interior_size(mb) < 4:
        mb = max(0, (g.half - 2 * g.slab_bins - 4) // 2)
        warnings.append(f"margin {margin_length:.3g} leaves < 4 interior bins; using {mb} bins")
        margin_length = mb * g.bin_width
    return Blocks(meta, g, area, block, float(meta["flux"]), t0, t1, energy, tf, xf, density,
                  margin_length, mb, warnings)


def analyse(out: Path, skip: str | float = "auto", margin_length: float | None = None) -> dict:
    b = prepare(out, margin_length)
    g, area, block, nominal = b.g, b.area, b.block, b.nominal
    t0, t1, energy, tf, xf, density = b.t0, b.t1, b.energy, b.tf, b.xf, b.density
    margin_length, mb, warnings = b.margin_length, b.mb, list(b.warnings)
    flux_block = energy / (2.0 * area * (t1 - t0))
    slopes_all = differences(tf, xf, g, mb)["slope"]

    # Stationarity.
    fit = relaxation_fit(t0, t1, slopes_all)
    run_time = t1[-1] - t0[0]
    skip_t, skip_reason, stationary, split, warn = choose_skip(t0, t1, slopes_all, fit, block)
    if skip != "auto":
        skip_t, skip_reason, stationary, warn = float(skip), "given", True, None
    if warn:
        warnings.append(warn)
    keep = t0 >= skip_t - 1e-9 * block
    if keep.sum() < 4:
        raise SystemExit(f"{out}: only {int(keep.sum())} blocks start after skip {skip_t:.6g}")
    n_keep = int(keep.sum())
    if (t1[-1] - t0[keep][0]) < run_time / 3.0:
        warnings.append(f"steady part {t1[-1] - t0[keep][0]:.6g} is less than 1/3 of the run {run_time:.6g}")

    # Measured flux over the kept blocks.
    flux = float(energy[keep].sum() / (2.0 * area * (t1[keep] - t0[keep]).sum()))
    deviates = abs(flux / nominal - 1.0) > FLUX_TOLERANCE if nominal != 0.0 else flux != 0.0
    if deviates:
        rel = f" by {flux / nominal - 1.0:+.3g}" if nominal != 0.0 else ""
        warnings.append(f"measured flux {flux:.6g} differs from nominal {nominal:.6g}{rel} (skipped exchanges)")

    tk, xk = tf[keep], xf[keep]
    d = {k: mean_se(v) for k, v in differences(tk, xk, g, mb).items()}
    lam_int = ratio(-flux, d["slope"])
    res = {
        "run": str(out), "blocks": n_keep, "blocks_total": int(len(t1)), "block_time": block,
        "skip": skip_t, "skip_reason": skip_reason, "stationary": stationary,
        "split_half": split, "relaxation": fit,
        "lz": g.lz, "bins": g.bins, "slabs": g.slabs, "area": area,
        "flux_nominal": nominal, "flux_measured": flux,
        "flux_block_min_max": [float(flux_block[keep].min()), float(flux_block[keep].max())],
        "density": float(density[keep].mean()), "mean_free_path": mean_free_path(float(density[keep].mean())),
        "margin_length": margin_length, "margin_bins": mb,
        "T_mean": float(tk.mean()),
        "dTdzeta": d["slope"][:2], "tau_int_slope_blocks": d["slope"][2],
        "lambda_interior": lam_int,
        "lambda_e2e_edge": ratio(flux * (0.5 * g.lz - g.slab_width), d["dT_edge"]),
        "lambda_e2e_slab": ratio(flux * 0.5 * g.lz, d["dT_slab"]),
        "jump_fraction": (d["jump"][0] / d["dT_slab"][0], d["jump"][1] / abs(d["dT_slab"][0])),
        "jump_fraction_conduction": g.conduction_jump_fraction(),
        "x_bound_hot": d["x_hot"][:2], "x_bound_cold": d["x_cold"][:2],
        "dx_bound_dzeta": d["x_slope"][:2],
        "lambda_interior_by_margin": {},
        "profile_T": tk.mean(0).tolist(), "profile_x_bound": xk.mean(0).tolist(),
        "zeta": g.zeta.tolist(), "warnings": warnings,
    }
    for m in MARGIN_SCAN:
        mbs = g.margin_bins(m)
        if g.interior_size(mbs) >= 4:
            s = mean_se(differences(tk, xk, g, mbs)["slope"])
            res["lambda_interior_by_margin"][f"{m:g}"] = ratio(-flux, s)
    return res


def fmt(v) -> str:
    if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(a, float) for a in v):
        return f"{v[0]:.5g} +- {v[1]:.2g}"
    if isinstance(v, float):
        return f"{v:.5g}"
    return str(v)


def report(r: dict) -> None:
    f = r["relaxation"]
    print(f"== {r['run']}: Lz {r['lz']:.4g}, {r['bins']} bins, {r['slabs']} slabs, <T> {r['T_mean']:.4f}, "
          f"n {r['density']:.4g}, mean free path {r['mean_free_path']:.3g}")
    print(f"   flux nominal {r['flux_nominal']:.6g}  measured {r['flux_measured']:.6g}")
    print(f"   relaxation tau1 {f['tau1']:.4g} (significance {f['significance']:.3g}); "
          f"skip {r['skip']:.6g} -> {r['blocks']} of {r['blocks_total']} blocks of {r['block_time']:g}")
    sh = r["split_half"]
    print(f"   skip reason: {r['skip_reason']}; stationary {r['stationary']}; split-half slopes "
          f"{sh['first'][0]:.4g} +- {sh['first'][1]:.2g} / {sh['second'][0]:.4g} +- {sh['second'][1]:.2g}"
          f" (z = {sh['z']:+.2f})")
    print(f"   interior margin {r['margin_length']:.3g} sigma = {r['margin_bins']} bins; "
          f"tau_int(slope) {r['tau_int_slope_blocks']:.3g} blocks")
    for k in ("lambda_interior", "lambda_e2e_edge", "lambda_e2e_slab", "jump_fraction",
              "jump_fraction_conduction", "x_bound_hot", "x_bound_cold", "dx_bound_dzeta"):
        print(f"   {k:26s} {fmt(r[k])}")
    for m, v in r["lambda_interior_by_margin"].items():
        print(f"   {'lambda_interior margin ' + m:26s} {fmt(v)}")
    for w in r["warnings"]:
        print(f"   WARNING {w}")


def stationarity(out: Path, segments: int = 4, margin_length: float | None = None) -> dict:
    """Diagnostics of the temperature profile over the run, without any
    skip: the relaxation fit, the split-half test and, in `segments`
    consecutive parts of the run, the mean interior slope, the conductivity
    `lambda_interior` (measured flux of the segment), the slab-mean
    temperatures and the mean temperature. The error of a segment mean is
    `sqrt(2 tau_int var / n)` with `tau_int` of the *whole* series of that
    quantity and the variance within the segment: a segment has only
    10-30 blocks, on which Sokal's `tau_int` alone is biased low and
    erratic. The segment errors are rough (factor ~1.5) in any case."""
    b = prepare(out, margin_length)
    d = differences(b.tf, b.xf, b.g, b.mb)
    fit = relaxation_fit(b.t0, b.t1, d["slope"])
    skip_t, reason, stationary, split, warn = choose_skip(b.t0, b.t1, d["slope"], fit, b.block)
    sb = b.g.slab_bins
    t_hot, t_cold = b.tf[:, :sb].mean(1), b.tf[:, b.g.half - sb:].mean(1)
    series = {"slope": d["slope"], "T_hot": t_hot, "T_cold": t_cold, "T_mean": b.tf.mean(1),
              "x_cold_minus_hot": d["x_cold"] - d["x_hot"]}
    taus = {k: tau_int(v) for k, v in series.items()}
    rows = []
    for idx in np.array_split(np.arange(len(b.t1)), segments):
        flux = float(b.energy[idx].sum() / (2.0 * b.area * (b.t1[idx] - b.t0[idx]).sum()))
        row = {k: segment_mean_se(v[idx], taus[k]) for k, v in series.items()}
        row.update(t0=float(b.t0[idx[0]]), t1=float(b.t1[idx[-1]]), blocks=int(len(idx)),
                   lambda_interior=ratio(-flux, row["slope"]))
        rows.append(row)
    return {"run": str(out), "lz": b.g.lz, "block_time": b.block, "blocks": int(len(b.t1)),
            "run_time": float(b.t1[-1] - b.t0[0]), "relaxation": fit,
            "tau_int_slope_blocks": tau_int(d["slope"]), "split_half": split,
            "auto_skip": skip_t, "auto_skip_reason": reason, "stationary": stationary,
            "auto_warning": warn, "segments": rows}


def report_stationarity(s: dict) -> None:
    f = s["relaxation"]
    print(f"== stationarity {s['run']}: Lz {s['lz']:.4g}, {s['blocks']} blocks of {s['block_time']:g}"
          f" (run {s['run_time']:.6g})")
    print(f"   relaxation fit of the interior slope: tau1 {f['tau1']:.4g}, significance "
          f"{f['significance']:.3g}, edge {f['edge']}, a {f['a']:.4g}, b {f['b']:.4g}")
    print(f"   tau_int(slope) {s['tau_int_slope_blocks']:.3g} blocks "
          f"= {s['tau_int_slope_blocks'] * s['block_time']:.4g} time units")
    sh = s["split_half"]
    print(f"   split-half slope {sh['first'][0]:.4g} +- {sh['first'][1]:.2g} / "
          f"{sh['second'][0]:.4g} +- {sh['second'][1]:.2g}, z = {sh['z']:+.2f}")
    print(f"   --skip auto: skip {s['auto_skip']:.6g} ({s['auto_skip_reason']}); stationary {s['stationary']}")
    if s["auto_warning"]:
        print(f"   WARNING {s['auto_warning']}")
    print(f"   {'t0':>8s} {'t1':>8s} {'dT/dzeta':>22s} {'lambda_interior':>18s} {'T_hot':>17s}"
          f" {'T_cold':>17s} {'<T>':>17s} {'x_cold - x_hot':>20s}")
    for r in s["segments"]:
        print(f"   {r['t0']:8.6g} {r['t1']:8.6g} {r['slope'][0]:11.4e} +- {r['slope'][1]:7.1e}"
              f" {fmt(r['lambda_interior']):>18s} {r['T_hot'][0]:8.5f} +- {r['T_hot'][1]:5.1e}"
              f" {r['T_cold'][0]:8.5f} +- {r['T_cold'][1]:5.1e} {r['T_mean'][0]:8.5f} +- {r['T_mean'][1]:5.1e}"
              f" {r['x_cold_minus_hot'][0]:+9.2e} +- {r['x_cold_minus_hot'][1]:7.1e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog="See the module docstring and docs/DERIVATIONS.md §6.")
    ap.add_argument("runs", nargs="+", type=Path, help="run output directories (RUN/out)")
    ap.add_argument("--skip", default="auto",
                    help="'auto' (default: 3 tau1 of the fitted relaxation) or a time: "
                         "blocks starting before it are dropped")
    ap.add_argument("--margin-length", type=float, default=None,
                    help="length (sigma) next to each slab left out of the interior fit "
                         "(default: one mean free path at the measured density)")
    ap.add_argument("--json", nargs="?", const="-", default=None, metavar="FILE",
                    help="write the results as JSON to FILE, or to stdout without FILE")
    ap.add_argument("--stationarity", action="store_true",
                    help="only print stationarity diagnostics of the temperature profile in "
                         "--segments consecutive parts of the run; no skip, works for rejected runs")
    ap.add_argument("--segments", type=int, default=4, help="segments for --stationarity (default 4)")
    args = ap.parse_args()
    if args.stationarity:
        st = [stationarity(out, args.segments, args.margin_length) for out in args.runs]
        if args.json == "-":
            print(json.dumps(st, indent=1))
            return
        for s in st:
            report_stationarity(s)
        if args.json:
            Path(args.json).write_text(json.dumps(st, indent=1))
        return
    if args.skip != "auto":
        try:
            args.skip = float(args.skip)
        except ValueError:
            ap.error("--skip takes 'auto' or a number")
    res = [analyse(out, args.skip, args.margin_length) for out in args.runs]
    if args.json == "-":
        print(json.dumps(res, indent=1))
        return
    for r in res:
        report(r)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
