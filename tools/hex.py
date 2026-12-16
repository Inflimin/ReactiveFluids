#!/usr/bin/env python3
"""Thermal conductivity from a HEX run's profiles.

    python3 tools/hex.py RUN_OUT [--skip T] [--margin BINS] [--json out.json]

The two halves of the periodic box are folded onto one hot-to-cold
coordinate `zeta` in [0, L/2] (0 = centre of the hot slab). Blocks before
`--skip` (time units) are discarded as warm-up; the remaining blocks give
means and standard errors (blocks treated as independent; check with
`--skip` and the per-block slope printout that the profile is stationary).

Reported, each with its block error:

* `lambda_interior`: flux / |dT/dzeta| from a straight-line fit to T over
  the interior bins (excluding the exchange slabs and `--margin` bins next
  to them);
* `lambda_end_to_end`: flux * (distance between the slab centres) /
  (T_hot - T_cold), the slab temperatures averaged over the slab bins;
* the boundary jumps: the extrapolated interior line at the slab edges minus
  the slab temperature, as a fraction of T_hot - T_cold;
* composition: the fraction of molecules in bound dimers at the hot and
  cold ends and its interior slope.

T is the kinetic temperature (5 degrees of freedom: 3 translational,
2 rotational) of each bin.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(out: Path) -> tuple[dict, np.ndarray]:
    meta = json.loads((out / "profiles.json").read_text())
    ncol = 2 + meta["bins"] * len(meta["bin_columns"])
    raw = np.fromfile(out / "profiles.bin", dtype=meta["dtype"])
    raw = raw[: len(raw) // ncol * ncol].reshape(-1, ncol)
    return meta, raw


def per_bin(meta: dict, raw: np.ndarray, name: str) -> np.ndarray:
    k = meta["bin_columns"].index(name)
    ncols = len(meta["bin_columns"])
    return raw[:, 2 + k :: ncols]


def fold(x: np.ndarray, bins: int, slabs: int) -> np.ndarray:
    """Average the two halves of the box onto `zeta` = distance from the
    centre of the hot slab (slab `slabs/2`, i.e. z in [L/2, L/2 + L/slabs)).
    Index k of the result is the bin centred at zeta = (k + 1/2) L/bins."""
    bpp = bins // slabs
    if bpp % 2:
        raise SystemExit("hex.py needs an even number of bins per slab")
    c = bins // 2 + bpp // 2                      # first bin above the hot-slab centre
    y = np.roll(x, -c, axis=-1)                   # y[k] = x[k + c]
    half = bins // 2
    return 0.5 * (y[..., :half] + y[..., ::-1][..., :half])


def analyse(out: Path, skip: float, margin: int) -> dict:
    meta, raw = load(out)
    bins, slabs, lz, flux = meta["bins"], meta["slabs"], meta["lz"], meta["flux"]
    keep = raw[:, 0] > skip
    raw = raw[keep]
    if len(raw) < 4:
        raise SystemExit(f"{out}: only {len(raw)} blocks after {skip}")
    t_tr = per_bin(meta, raw, "T_trans")
    t_rot = per_bin(meta, raw, "T_rot")
    temp = (3.0 * t_tr + 2.0 * t_rot) / 5.0
    xb = per_bin(meta, raw, "x_bound")
    tf = fold(temp, bins, slabs)
    xf = fold(xb, bins, slabs)
    half = bins // 2
    w = lz / bins
    zeta = (np.arange(half) + 0.5) * w
    # The hot slab covers zeta < L/(2 slabs), the cold slab the last
    # L/(2 slabs) before zeta = L/2.
    slab_bins = bins // slabs // 2
    hot = slice(0, slab_bins)
    cold = slice(half - slab_bins, half)
    interior = slice(slab_bins + margin, half - slab_bins - margin)
    zi = zeta[interior]
    slopes, l_int, l_e2e, jumps, x_hot, x_cold, x_slope = [], [], [], [], [], [], []
    distance = lz / 2.0 - lz / slabs              # between the slab edges
    centres = lz / 2.0                            # between the slab centres
    for b in range(len(raw)):
        a, c = np.polyfit(zi, tf[b, interior], 1)
        th, tc = tf[b, hot].mean(), tf[b, cold].mean()
        slopes.append(a)
        l_int.append(-flux / a)
        l_e2e.append(flux * centres / (th - tc))
        edge_hot, edge_cold = zeta[hot][-1] + 0.5 * w, zeta[cold][0] - 0.5 * w
        jumps.append(((th - (a * edge_hot + c)) + ((a * edge_cold + c) - tc)) / (th - tc))
        x_hot.append(xf[b, hot].mean())
        x_cold.append(xf[b, cold].mean())
        x_slope.append(np.polyfit(zi, xf[b, interior], 1)[0])

    def me(v: list[float]) -> tuple[float, float]:
        v = np.asarray(v)
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))

    # The ratio estimators are computed from the block-mean profile as well
    # (less biased than the mean of block ratios when blocks are noisy).
    tm = tf.mean(0)
    a, c = np.polyfit(zi, tm[interior], 1)
    return {
        "run": str(out), "blocks": int(len(raw)), "skip": skip, "flux": flux, "lz": lz,
        "slab_distance_centres": centres, "interior_length": distance,
        "T_mean": float(tm.mean()),
        "dTdzeta": me(slopes),
        "lambda_interior": (float(-flux / a), me(l_int)[1]),
        "lambda_end_to_end": (float(flux * centres / (tm[hot].mean() - tm[cold].mean())), me(l_e2e)[1]),
        "jump_fraction": me(jumps),
        "x_bound_hot": me(x_hot), "x_bound_cold": me(x_cold), "dx_bound_dzeta": me(x_slope),
        "slope_first_half_vs_second_half": [float(np.mean(slopes[: len(slopes) // 2])),
                                            float(np.mean(slopes[len(slopes) // 2 :]))],
        "profile_T": tm.tolist(), "profile_x_bound": xf.mean(0).tolist(), "zeta": zeta.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--skip", type=float, default=0.0, help="discard blocks ending before this time")
    ap.add_argument("--margin", type=int, default=1, help="bins next to the slabs left out of the fit")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    res = []
    for out in args.runs:
        r = analyse(out, args.skip, args.margin)
        res.append(r)
        print(f"== {out}: {r['blocks']} blocks, Lz {r['lz']:.1f}, flux {r['flux']}, <T> {r['T_mean']:.4f}")
        for k in ("lambda_interior", "lambda_end_to_end", "jump_fraction", "x_bound_hot", "x_bound_cold",
                  "dx_bound_dzeta", "slope_first_half_vs_second_half"):
            print(f"   {k:34s} {r[k]}")
    if args.json:
        args.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
