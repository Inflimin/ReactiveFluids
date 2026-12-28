#!/usr/bin/env python3
"""Synthetic-data test of tools/hex.py (plain asserts; `python3 -I tools/test_hex.py`).

A `profiles.bin` / `profiles.json` pair is written in the exact layout of
`rfmd` (src/run.rs: row = t_end, energy added to the hot slab so far, then
per bin the `nemd::BIN_COLUMNS` n, T_trans, T_rot, x_bound, x_geom, phi) for
a HEX cell with a known conductivity:

* the steady profile of pure conduction with uniform slab sources
  (parabolic inside the slabs, linear in between), conductivity LAMBDA;
* Knudsen-like temperature jumps decaying over KNUDSEN next to each slab;
* a true flux 10 % below the nominal `Flux` (skipped exchanges), plus one
  more skipped exchange in block 17, all visible only in the exchanged
  energy column;
* a profile amplitude relaxing as 1 - exp(-t / TAU1) from a uniform start;
* AR(1) noise in time, independent per bin.

Checks: with the measured flux the interior conductivity is within 2 SE of
LAMBDA and with the nominal flux it is not; the fitted relaxation time is
within 30 % of TAU1; over 10 noise seeds the 2-SE error bar covers LAMBDA
at least 8 times. A noise-free profile checks the fold geometry and the
edge-to-edge and slab-mean conventions exactly. Stationarity fallback:
a stationary run with a slow amplitude fluctuation, on which the old
`--skip auto` aborted, keeps all blocks; a real drift is flagged and only
the last third is used; 60 stationary seeds never abort.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hex as hexmod  # noqa: E402  (tools/hex.py, not a package)

LX, LZ, BINS, SLABS = 12.0, 120.0, 80, 20
DT = 2.5e-4                     # time step of the exchange (period 1)
BLOCK, NBLOCKS = 200.0, 250
DENSITY = 0.02
FLUX_NOMINAL, FLUX_TRUE = 1e-3, 0.9e-3
LAMBDA, TAU1 = 0.8, 3000.0
KNUDSEN, JUMP = 3.0, 0.004      # decay length and size of the edge jumps
NOISE, PHI_AR = 0.006, 0.5      # stationary std per bin per block, AR(1) coefficient
BIN_COLUMNS = ["n", "T_trans", "T_rot", "x_bound", "x_geom", "phi"]


def steady_profile(z: np.ndarray, knudsen: bool) -> np.ndarray:
    """T(z) - 1 of the steady cell: hot slab centred at Lz/2 + w/2, cold
    slab at w/2, flux FLUX_TRUE through each half."""
    w = LZ / SLABS
    hot = LZ / 2 + w / 2
    zeta = np.abs((z - hot + LZ / 2) % LZ - LZ / 2)          # distance from the hot centre
    f, lam = FLUX_TRUE, LAMBDA
    zc = LZ / 2 - zeta                                       # distance from the cold centre
    t_edge = -f * w / (4 * lam)                              # at the hot-slab edge
    t_cold = 2 * t_edge - f * (LZ / 2 - w) / lam             # at the cold-slab centre
    t = np.where(zeta < w / 2, -f * zeta**2 / (lam * w), t_edge - f * (zeta - w / 2) / lam)
    t = np.where(zc < w / 2, t_cold + f * zc**2 / (lam * w), t)
    if knudsen:
        s_hot, s_cold = zeta - w / 2, zc - w / 2
        t = t - np.where(s_hot > 0, JUMP * np.exp(-s_hot / KNUDSEN), 0.0)
        t = t + np.where(s_cold > 0, JUMP * np.exp(-s_cold / KNUDSEN), 0.0)
    return t


def bin_means(f, sub: int = 16) -> np.ndarray:
    """Bin averages of f(z) by Simpson's rule on `sub` panels per bin (exact
    for the piecewise quadratic profile: slab edges are bin edges)."""
    wb = LZ / BINS
    u = np.linspace(0.0, 1.0, 2 * sub + 1)
    wts = np.ones_like(u)
    wts[1:-1:2], wts[2:-1:2] = 4.0, 2.0
    z = (np.arange(BINS)[:, None] + u) * wb
    return (f(z) * wts).sum(1) / wts.sum()


def write_run(out: Path, seed: int, knudsen: bool = True, noise: float = NOISE,
              relax: bool = True, nblocks: int = NBLOCKS, amp_sd: float = 0.0,
              amp_phi: float = 0.0, drift: float = 0.0) -> None:
    """Write one synthetic run. `amp_sd`, `amp_phi`: stationary AR(1)
    fluctuation of the profile amplitude from block to block (a slow
    thermal mode); `drift`: linear change of the amplitude over the run."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    area = LX * LX
    prof = bin_means(lambda z: steady_profile(z, knudsen))
    prof -= prof.mean()
    n_bin = DENSITY * area * LZ / BINS
    dq = 2.0 * FLUX_NOMINAL * area * DT
    rows, exchanged = [], 0.0
    ar = rng.normal(0.0, noise, BINS)
    slow = rng.normal(0.0, amp_sd) if amp_sd > 0 else 0.0
    for b in range(nblocks):
        t0, t1 = b * BLOCK, (b + 1) * BLOCK
        amp = 1.0 - TAU1 / BLOCK * (math.exp(-t0 / TAU1) - math.exp(-t1 / TAU1)) if relax else 1.0
        ar = PHI_AR * ar + math.sqrt(1 - PHI_AR**2) * rng.normal(0.0, noise, BINS)
        if amp_sd > 0:
            slow = amp_phi * slow + math.sqrt(1 - amp_phi**2) * rng.normal(0.0, amp_sd)
        amp += slow + drift * b / nblocks
        temp = 1.0 + amp * prof + ar
        exchanged += 2.0 * FLUX_TRUE * area * BLOCK - (dq if b == 17 else 0.0)
        x = 0.08 - 0.5 * (temp - 1.0)
        cols = np.stack([np.full(BINS, n_bin), temp, temp, x, x, np.full(BINS, -0.1)], 1)
        rows.append(np.concatenate([[t1, exchanged], cols.ravel()]))
    np.asarray(rows, dtype="<f8").tofile(out / "profiles.bin")
    (out / "profiles.json").write_text(json.dumps({
        "dtype": "<f8", "bins": BINS, "lz": LZ, "area": area, "flux": FLUX_NOMINAL,
        "slabs": SLABS, "block_time": BLOCK,
        "layout": "t_end, energy added to the hot slab so far, then per bin the columns",
        "bin_columns": BIN_COLUMNS}, indent=1))


#: Slow stationary fluctuation of the profile amplitude (correlation time
#: 10 blocks = 1/10 of the run): the relaxation fit finds a spurious
#: "transient" with 3 tau1 beyond the end of the run in a few % of seeds.
SLOW = dict(nblocks=100, amp_sd=0.15, amp_phi=0.9, relax=False)


def check_stationarity_fallback(tmp: Path) -> None:
    """`--skip auto` with a transient as long as the run (module docstring
    of hex.py, item 3, fallback)."""
    # (a) split_half itself: white noise gives |z| < 3, a 1-sigma step in
    #     the mean of 100 points (z about 5) is found.
    rng = np.random.default_rng(5)
    white = rng.normal(0.0, 1.0, 100)
    assert abs(hexmod.split_half(white)["z"]) < 3
    assert hexmod.split_half(white + np.r_[np.zeros(50), np.ones(50)])["z"] > 3

    # (b) Stationary run whose fit puts 3 tau1 beyond 2/3 of the run (the
    #     old code aborted on this seed: only 0 blocks after the skip). The
    #     halves agree, nothing is skipped, lambda is recovered.
    write_run(tmp / "slow130", 130, **SLOW)
    r = hexmod.analyse(tmp / "slow130")
    run_time = SLOW["nblocks"] * BLOCK
    print(f"slow fluctuation seed 130: tau1 {r['relaxation']['tau1']:.4g} (significance "
          f"{r['relaxation']['significance']:.3g}), split-half z {r['split_half']['z']:+.2f}, "
          f"skip {r['skip']:g} ({r['skip_reason']}), lambda {fmt(r['lambda_interior'])}")
    assert r["relaxation"]["significance"] >= hexmod.SIGNIFICANCE_MIN
    assert 3 * r["relaxation"]["tau1"] > 2 * run_time / 3, "fallback not exercised"
    assert r["stationary"] and r["skip"] == 0.0 and r["blocks"] == SLOW["nblocks"]
    assert any("slow fluctuation" in w for w in r["warnings"])
    lam, se = r["lambda_interior"]
    assert abs(lam - LAMBDA) < 2 * se

    # (c) A real drift of the amplitude (60 % over the run) is flagged NOT
    #     STATIONARY and only the last third is used (40 % is flagged in
    #     16 of 20 seeds, 60 % in 20 of 20).
    write_run(tmp / "drift", 0, nblocks=100, amp_sd=0.05, amp_phi=0.5, drift=0.6, relax=False)
    r = hexmod.analyse(tmp / "drift")
    print(f"drift: split-half z {r['split_half']['z']:+.2f}, skip {r['skip']:.6g} ({r['skip_reason']}),"
          f" {r['blocks']} blocks")
    assert not r["stationary"] and abs(r["skip"] - 2 * run_time / 3) < 1e-6
    assert r["blocks"] == 33 and any(w.startswith("NOT STATIONARY") for w in r["warnings"])

    # (d) 60 stationary seeds: the analysis never aborts and flags at most
    #     2 as not stationary (2 of 300 in a longer scan, both among the 20
    #     seeds that reach the fallback; DRIFT_Z in hex.py).
    flagged = 0
    for seed in range(60):
        write_run(tmp / f"slow{seed}", seed, **SLOW)
        flagged += not hexmod.analyse(tmp / f"slow{seed}")["stationary"]
    print(f"slow fluctuation, 60 seeds: {flagged} flagged not stationary, no abort")
    assert flagged <= 2

    # (e) The diagnostics run on the same data without any skip.
    st = hexmod.stationarity(tmp / "slow130", segments=4)
    assert len(st["segments"]) == 4 and sum(s["blocks"] for s in st["segments"]) == SLOW["nblocks"]
    assert st["auto_skip"] == 0.0 and st["stationary"]


def fmt(v) -> str:
    return f"{v[0]:.4g} +- {v[1]:.2g}"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 1. Geometry, noise free, no Knudsen layer, no relaxation: exact.
        write_run(tmp / "exact", 0, knudsen=False, noise=0.0, relax=False)
        r = hexmod.analyse(tmp / "exact", skip=0.0, margin_length=0.0)
        g = hexmod.Geometry(LZ, BINS, SLABS)
        w = LZ / SLABS
        print(f"exact: lambda_interior {r['lambda_interior'][0]:.12g}  e2e_edge {r['lambda_e2e_edge'][0]:.12g}"
              f"  e2e_slab/lambda {r['lambda_e2e_slab'][0] / LAMBDA:.12g} (expected {(LZ / 2) / (LZ / 2 - 2 * w / 3):.12g})"
              f"  jump {r['jump_fraction'][0]:.10g} (expected {g.conduction_jump_fraction():.10g})")
        flux_true_measured = FLUX_TRUE - 2.0 * FLUX_NOMINAL * LX * LX * DT / (2 * LX * LX * BLOCK * NBLOCKS)
        assert abs(r["flux_measured"] / flux_true_measured - 1) < 1e-12, r["flux_measured"]
        lam_exact = LAMBDA * flux_true_measured / FLUX_TRUE      # profile was built with FLUX_TRUE
        assert abs(r["lambda_interior"][0] / lam_exact - 1) < 1e-9
        assert abs(r["lambda_e2e_edge"][0] / lam_exact - 1) < 1e-9
        assert abs(r["lambda_e2e_slab"][0] / lam_exact - (LZ / 2) / (LZ / 2 - 2 * w / 3)) < 1e-9
        assert abs(r["jump_fraction"][0] - g.conduction_jump_fraction()) < 1e-9

        # 2. One noisy run with everything switched on, auto skip.
        write_run(tmp / "s0", 0)
        r = hexmod.analyse(tmp / "s0")
        hexmod.report(r)
        lam, se = r["lambda_interior"]
        lam_nominal = lam * r["flux_nominal"] / r["flux_measured"]
        print(f"seed 0: lambda_interior {lam:.5g} +- {se:.2g} (true {LAMBDA}); with nominal flux {lam_nominal:.5g}"
              f" ({(lam_nominal - LAMBDA) / se:+.1f} SE); tau1 {r['relaxation']['tau1']:.4g} (true {TAU1})")
        assert abs(lam - LAMBDA) < 2 * se, "measured flux: lambda not within 2 SE"
        assert abs(lam_nominal - LAMBDA) > 2 * se, "nominal flux should fail"
        assert any("nominal" in m for m in r["warnings"]), "no flux warning"
        assert abs(r["relaxation"]["tau1"] / TAU1 - 1) < 0.3, "tau1 not within 30 %"
        assert r["margin_bins"] == math.ceil(hexmod.mean_free_path(DENSITY) / (LZ / BINS))

        # 3. Coverage of the 2-SE error bar over 10 noise seeds.
        hits, devs = 0, []
        for seed in range(1, 11):
            write_run(tmp / f"s{seed}", seed)
            r = hexmod.analyse(tmp / f"s{seed}")
            lam, se = r["lambda_interior"]
            devs.append((lam - LAMBDA) / se)
            hits += abs(lam - LAMBDA) < 2 * se
        print("seeds 1-10: (lambda - true) / SE = " + " ".join(f"{d:+.2f}" for d in devs))
        print(f"2-SE coverage {hits}/10")
        assert hits >= 8, "error bar covers the truth fewer than 8 of 10 times"

        # 4. Stationarity fallback (christmas2026: C_hex240/B6.5_r0 and
        #    C_hex960/B7_r0 aborted with "only N blocks start after skip").
        check_stationarity_fallback(tmp)
    print("test_hex: all checks passed")


if __name__ == "__main__":
    main()
