#!/usr/bin/env python3
"""Thermal conductivity from a HEX (heat-exchange NEMD) run's profiles.

    python3 tools/hex.py RUN/out [RUN/out ...] [--skip auto|T]
                         [--margin-length L] [--json [FILE]]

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
   is printed when the fit finds no significant transient, when `tau1`
   hits the edge of the search range, or when less than 1/3 of the run is
   left. `--skip T` (a number) drops the blocks starting before `T` instead.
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


# ----------------------------------------------------------------------
# Analysis of one run
# ----------------------------------------------------------------------

def analyse(out: Path, skip: str | float = "auto", margin_length: float | None = None) -> dict:
    meta, raw = load(out)
    if len(raw) < 4:
        raise SystemExit(f"{out}: only {len(raw)} profile blocks")
    g = Geometry(meta["lz"], meta["bins"], meta["slabs"])
    area = cross_section(meta, out)
    block = float(meta["block_time"])
    nominal = float(meta["flux"])
    warnings: list[str] = []

    # Block boundaries and the measured flux of every block (the first
    # block starts at t_end - block_time; `exchanged` starts at 0).
    t1 = raw[:, 0]
    t0 = np.concatenate([[t1[0] - block], t1[:-1]])
    energy = np.diff(raw[:, 1], prepend=0.0)
    flux_block = energy / (2.0 * area * (t1 - t0))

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
    slopes_all = differences(tf, xf, g, mb)["slope"]

    # Stationarity.
    fit = relaxation_fit(t0, t1, slopes_all)
    run_time = t1[-1] - t0[0]
    if skip != "auto":
        skip_t = float(skip)
    elif fit["significance"] < 9.0:
        skip_t = 0.0
        warnings.append(f"no significant transient in the interior slope (significance "
                        f"{fit['significance']:.3g}); nothing skipped")
    elif fit["edge"] and fit["tau1"] > block:
        skip_t = t0[0] + 2.0 * run_time / 3.0
        warnings.append(f"not stationary: relaxation time {fit['tau1']:.3g} at the upper end of the "
                        f"search range; only the last third is used")
    else:
        skip_t = 3.0 * fit["tau1"]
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
        "run": str(out), "blocks": n_keep, "blocks_total": int(len(raw)), "block_time": block,
        "skip": skip_t, "relaxation": fit,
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
    print(f"   interior margin {r['margin_length']:.3g} sigma = {r['margin_bins']} bins; "
          f"tau_int(slope) {r['tau_int_slope_blocks']:.3g} blocks")
    for k in ("lambda_interior", "lambda_e2e_edge", "lambda_e2e_slab", "jump_fraction",
              "jump_fraction_conduction", "x_bound_hot", "x_bound_cold", "dx_bound_dzeta"):
        print(f"   {k:26s} {fmt(r[k])}")
    for m, v in r["lambda_interior_by_margin"].items():
        print(f"   {'lambda_interior margin ' + m:26s} {fmt(v)}")
    for w in r["warnings"]:
        print(f"   WARNING {w}")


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
    args = ap.parse_args()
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
