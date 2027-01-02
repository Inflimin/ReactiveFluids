#!/usr/bin/env python3
"""Compare the density, composition and temperature profiles of HEX runs
(used for the Lz = 960 scatter question, docs/HEX960_PROPOSAL_2027.md).

    python3 tools/report/density_profiles.py RUN/out[:SKIP] [RUN/out[:SKIP] ...]

For each run (blocks that start before SKIP dropped) it prints:

1. Profiles on 16 coarse bins from the slab at z = 0 to the slab at
   z = Lz/2 (in the campaign runs the cold slab sits at z = 0), for each half: density n / <n>, x_bound and T.
2. The two halves of the periodic box separately. They are mirror images
   by symmetry, so a persistent difference means the box holds something
   that is not symmetric (a cluster, a slow density pattern). For each
   half: the interior slope of T = (3 T_trans + 2 T_rot) / 5 and the
   conductivity it implies (measured flux and interior margin as in
   tools/hex.py; error from the scatter of 8 segments), and the mean
   density and x_bound.
3. The longest-wavelength density pattern that breaks the mirror symmetry:
   the sine and cosine amplitudes of delta n / <n> at wavelength Lz (the
   hot slab at z = 0). Printed as a mean over the run and over 8 segments,
   to show whether it persists.

Reads profiles.json / profiles.bin with the loaders of tools/hex.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hex as hx  # noqa: E402  (tools/hex.py)

COARSE = 16
SEGMENTS = 8


def slope(z: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Least-squares slope of t(z) (second value unused, kept for the caller)."""
    if len(z) < 2:
        return float("nan"), float("nan")
    return float(np.polyfit(z, t, 1)[0]), float("nan")


def analyse(spec: str) -> None:
    path, _, skip_s = spec.partition(":")
    out = Path(path)
    skip = float(skip_s) if skip_s else 0.0
    meta, raw = hx.load(out)
    g = hx.Geometry(meta["lz"], meta["bins"], meta["slabs"])
    area = hx.cross_section(meta, out)
    block = float(meta["block_time"])
    t1 = raw[:, 0]
    t0 = np.concatenate([[t1[0] - block], t1[:-1]])
    energy = np.diff(raw[:, 1], prepend=0.0)
    keep = t0 >= skip - 1e-9
    flux = float(energy[keep].sum() / (2.0 * area * (t1[keep] - t0[keep]).sum()))
    n = hx.per_bin(meta, raw, "n")[keep]                    # molecules per bin
    x = hx.per_bin(meta, raw, "x_bound")[keep]
    temp = ((3.0 * hx.per_bin(meta, raw, "T_trans") + 2.0 * hx.per_bin(meta, raw, "T_rot")) / 5.0)[keep]
    density = float(n.sum(1).mean() / (area * g.lz))
    mb = g.margin_bins(hx.mean_free_path(density))
    inter = g.interior(mb)
    print(f"== {out}  Lz {g.lz:g}, {g.bins} bins, {int(keep.sum())} of {len(raw)} blocks "
          f"(skip {skip:g}), flux {flux:.4g}, interior margin {mb} bins")

    # 1. the two halves of the box, each oriented from the slab at z = 0 to the one at Lz/2
    h = g.half
    def halves(p):
        return p[..., :h], p[..., ::-1][..., :h]
    nm = n.mean(0) / n.mean()
    na, nb = halves(nm); xa, xb = halves(x.mean(0)); ta, tb = halves(temp.mean(0))
    c = h // COARSE
    def coarse(p):
        return p[: c * COARSE].reshape(COARSE, c).mean(1)
    print("   zeta/(Lz/2)  n/<n> half A, B     x_bound A, B        T A, B")
    for k in range(COARSE):
        print(f"   {(k + 0.5) / COARSE:5.3f}    {coarse(na)[k]:.4f} {coarse(nb)[k]:.4f}    "
              f"{coarse(xa)[k]:.4f} {coarse(xb)[k]:.4f}    {coarse(ta)[k]:.4f} {coarse(tb)[k]:.4f}")

    # 2. interior slope of each half separately, with a block-resampled error
    zeta = g.zeta[inter]
    ta_b, tb_b = halves(temp)
    seg = np.array_split(np.arange(len(temp)), SEGMENTS)
    for name, tb_blocks, prof_n, prof_x in (("A", ta_b, na, xa), ("B", tb_b, nb, xb)):
        gmean, _ = slope(zeta, tb_blocks.mean(0)[inter])
        gs = np.array([slope(zeta, tb_blocks[i].mean(0)[inter])[0] for i in seg])
        ge = float(gs.std(ddof=1) / np.sqrt(len(gs)))
        lam = flux / abs(gmean)        # magnitude: which slab sits at z = 0 does not matter
        print(f"   half {name}: dT/dzeta {gmean:.4e} +- {ge:.1e} -> lambda_interior {lam:.3f} +- "
              f"{lam * ge / abs(gmean):.3f};  mean n/<n> {prof_n.mean():.4f}, mean x_bound {prof_x.mean():.4f}")

    # 3. density and composition pattern at wavelength Lz that breaks the mirror symmetry
    z = (np.arange(g.bins) + 0.5) * g.bin_width
    phase = 2 * np.pi * z / g.lz
    dn = n / n.mean(1, keepdims=True) - 1.0
    s_amp = 2 * (dn * np.sin(phase)).mean(1)
    c_amp = 2 * (dn * np.cos(phase)).mean(1)
    xs_amp = 2 * ((x - x.mean(1, keepdims=True)) * np.sin(phase)).mean(1)
    def msd(a):
        m = np.array([a[i].mean() for i in seg])
        return float(a.mean()), float(m.std(ddof=1) / np.sqrt(len(m))), m
    sm, se, sseg = msd(s_amp); xm_, xe, xseg = msd(xs_amp)
    print(f"   wavelength-Lz mirror-breaking part (sin): density {sm:+.4f} +- {se:.4f}, "
          f"x_bound {xm_:+.4f} +- {xe:.4f}; symmetric hot/cold part (cos): density {c_amp.mean():+.4f}")
    print("   per segment, density sin: " + " ".join(f"{v:+.4f}" for v in sseg))
    print("   per segment, x_bound sin: " + " ".join(f"{v:+.4f}" for v in xseg))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for spec in sys.argv[1:]:
        analyse(spec)


if __name__ == "__main__":
    main()
