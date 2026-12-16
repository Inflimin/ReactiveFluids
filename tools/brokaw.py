#!/usr/bin/env python3
"""Finite-rate (Brokaw) theory of the HEX conductivity of 2A <-> A2.

    python3 tools/brokaw.py --lf LAMBDA_0 --lr LAMBDA_R --D12 D --kd K_D \\
                            --xD X_D --ns N_S --Lz L [L ...] [--T T]
                            [--slabs 20] [--bins B [B ...]] [--margin-length M]
    python3 tools/brokaw.py --from analysis.json --ns N_S --Lz 120 240
    python3 tools/brokaw.py --selftest

Two predictions are printed for every box length `L_z`:

1. **Brokaw's two-plate formula** (Brokaw 1961, Eq. (12) of his 1964
   review; references below) for a gas between a non-catalytic and a
   perfectly catalytic plate a distance `l` apart:

       lambda* = lambda_e lambda_f / (lambda_f + lambda_r tanh(phi) / phi),
       phi     = l / ell,   ell^2 = (lambda_f / lambda_e) D_12 (1 - x_D) / (k_d (1 + x_D)^2),

   `lambda_e = lambda_f + lambda_r`. In the periodic HEX cell with
   infinitely thin exchange slabs the exchange planes are non-catalytic
   (the dimer flux vanishes there by mirror symmetry) and the planes midway
   between them catalytic (composition and temperature are both at their
   mean there by antisymmetry), so each quarter of the box is Brokaw's cell
   with `l = L_z / 4` (our mapping; docs/DERIVATIONS.md §7).

2. **The continuum HEX cell** (`solve_cell`): the steady linear-response
   equations on the periodic cell [0, L_z) with uniform heat sources and
   sinks in the hot and cold slabs exactly as in src/nemd.rs (slab 0 cold,
   slab `slabs/2` hot, width `L_z / slabs`),

       J_E   = -lambda_f T' + (dH/2) J_D
       J_D   = -2 n_s D_12 x' / (1 + x)                     (molecules in dimers)
       J_E'  = s(z)                                         (+-2 F / w in the slabs)
       J_D'  = -2 k_d n_s (1 + x)/(1 - x) (x - x_eq(T)),    dx_eq/dT = x (1-x)/(1+x) dH / T^2

   (`x = x_D`, dH per dimer at constant pressure; derivation and signs in
   docs/DERIVATIONS.md §7). The profiles are averaged over the HEX bins and
   passed through tools/hex.py's own `fold` and `estimators`, so
   `lambda_interior`, `lambda_e2e_edge` and `lambda_e2e_slab` are defined
   exactly as for the MD runs.

Inputs: `lambda_0` (frozen, `--lf`), `lambda_R` (`--lr`), `D_12`, `k_d`,
`x_D`, `n_s` (species number density `N_s / V`), `T`. With `--from FILE`
(the JSON written by `tools/analyse.py --json`, or any JSON holding these
keys) the values of the keys `lambda_0`, `lambda_R`, `D_12`, `k_d`, `x_D`
and, if present, `n_s` are read (averaged over all occurrences); command-
line values override them. `dH` is not an input: the continuum model is
Butler-Brokaw, so `dH = -T sqrt(lambda_R / (n_s D_12 X))`,
`X = x_D (1 - x_D) / (1 + x_D)^2`, is printed for comparison with the van 't
Hoff value.

References (as far as this repository can vouch for them):
    J. N. Butler and R. S. Brokaw, J. Chem. Phys. 26, 1636 (1957):
    the equilibrium (infinite-rate) reactive conductivity, lambda_R.
    R. S. Brokaw (1961), finite reaction rates, as reproduced in Brokaw's
    1964 review, Eq. (12): the two-plate formula above. The earlier text of
    this tool cited only "Brokaw (1961, as given in his 1964 review,
    Eq. 12)"; the full bibliographic entries of these two works have to be
    checked against the originals before publication (DERIVATIONS §7).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hex as hexmod  # noqa: E402  (tools/hex.py: fold, Geometry, estimators)


def lambda_star(lf: float, lr: float, phi: float) -> float:
    """Brokaw's plate-to-plate conductivity for `phi = l / ell`."""
    le = lf + lr
    t = 1.0 if phi < 1e-8 else math.tanh(phi) / phi
    return le * lf / (lf + lr * t)


@dataclass(frozen=True)
class Transport:
    """Linear-response coefficients of the reacting mixture at `T`."""

    lf: float       # frozen conductivity lambda_0
    lr: float       # reactive part lambda_R (lambda_e = lf + lr)
    D12: float      # mutual diffusion coefficient
    kd: float       # dissociation rate constant per dimer (1/time)
    xD: float       # dimer fraction of species, N_D / N_s
    ns: float       # species number density N_s / V
    T: float = 1.0

    @property
    def le(self) -> float:
        return self.lf + self.lr

    @property
    def X(self) -> float:
        return self.xD * (1.0 - self.xD) / (1.0 + self.xD) ** 2

    @property
    def dH(self) -> float:
        """Reaction enthalpy per dimer implied by Butler-Brokaw (negative:
        association is exothermic)."""
        return -self.T * math.sqrt(self.lr / (self.ns * self.D12 * self.X))

    @property
    def ell(self) -> float:
        """Penetration length: ell^2 = (lambda_f / lambda_e) D_12 (1 - x) / (k_d (1 + x)^2)."""
        if self.kd == 0.0:
            return math.inf
        x = self.xD
        return math.sqrt(self.lf / self.le * self.D12 * (1 - x) / (self.kd * (1 + x) ** 2))


@dataclass
class Cell:
    """Solution on the cell centres `z` of the periodic grid."""

    z: np.ndarray
    theta: np.ndarray       # T - <T>
    y: np.ndarray           # x_D - x_eq(<T>)
    flux: float
    lz: float
    slabs: int

    def at(self, f: np.ndarray, z0: float) -> float:
        """Periodic linear interpolation of a cell field at `z0`."""
        zz = np.concatenate([self.z - self.lz, self.z, self.z + self.lz])
        return float(np.interp(z0 % self.lz, zz, np.tile(f, 3)))

    def plate_to_plate(self) -> float:
        """`F (L_z/2) / (T(hot centre) - T(cold centre))`: Brokaw's
        lambda* when the slabs are infinitely thin."""
        w = self.lz / self.slabs
        dt = self.at(self.theta, 0.5 * self.lz + 0.5 * w) - self.at(self.theta, 0.5 * w)
        return self.flux * 0.5 * self.lz / dt

    def bins(self, bins: int, p: Transport) -> tuple[np.ndarray, np.ndarray]:
        """Bin averages of T and x_D (the cells subdivide the bins)."""
        m = len(self.z) // bins
        return (p.T + self.theta.reshape(bins, m).mean(1),
                p.xD + self.y.reshape(bins, m).mean(1))


def solve_cell(p: Transport, lz: float, slabs: int, cells_per_slab: int, flux: float = 1e-3) -> Cell:
    """Steady linear response of the periodic HEX cell (finite volumes).

    Cells `i` of width h hold T and x; fluxes live on the faces. With
    `a = 2 n_s D_12 / (1 + x)`, `b = 2 k_d n_s (1 + x)/(1 - x)`,
    `c = dx_eq/dT`, `h_D = dH / 2` (so `lambda_R = h_D a c`):

        J_D(i+1/2) = -a (y[i+1] - y[i]) / h
        J_E(i+1/2) - J_E(i-1/2) = h s[i]                     (energy)
        T[i+1] - T[i] = h (h_D J_D(i+1/2) - J_E(i+1/2)) / lambda_f
        J_D(i+1/2) - J_D(i-1/2) = -h b (y[i] - c T[i])        (dimers)

    The third line integrates to `T = -(h_D a / lambda_f) y + G`, with
    `G` the conduction-only profile; the fourth then becomes the periodic
    Helmholtz problem `-a y'' + b (lambda_e / lambda_f) y = b c G`, solved
    exactly by FFT (its circulant matrix is diagonal in Fourier space).
    Periodicity of T fixes the constant in J_E (zero mean). Finally the
    solution is shifted (T -> T + K, y -> y + c K leaves every equation
    unchanged) to zero mean temperature.
    """
    if slabs % 2:
        raise ValueError("slabs must be even")
    m = slabs * cells_per_slab
    h = lz / m
    w = lz / slabs
    z = (np.arange(m) + 0.5) * h
    x = p.xD
    a = 2.0 * p.ns * p.D12 / (1.0 + x)
    b = 2.0 * p.kd * p.ns * (1.0 + x) / (1.0 - x)
    c = x * (1.0 - x) / (1.0 + x) * p.dH / p.T**2
    hd = 0.5 * p.dH
    # Sources: -2F/w in slab 0, +2F/w in slab slabs/2 (src/nemd.rs).
    s = np.zeros(m)
    s[:cells_per_slab] = -2.0 * flux / w
    hot = (slabs // 2) * cells_per_slab
    s[hot : hot + cells_per_slab] = 2.0 * flux / w
    je = np.cumsum(s) * h                   # J_E on face i+1/2, up to a constant
    je -= je.mean()
    g = np.concatenate([[0.0], np.cumsum(-h * je[:-1] / p.lf)])
    if b == 0.0:
        y = np.zeros(m)                     # frozen: J_D = 0 (odd about the slab planes)
    else:
        k = np.fft.rfftfreq(m) * 2.0 * math.pi
        eig = a * (2.0 - 2.0 * np.cos(k)) / h**2 + b * p.le / p.lf
        y = np.fft.irfft(np.fft.rfft(b * c * g) / eig, m)
    theta = -(hd * a / p.lf) * y + g
    shift = theta.mean()
    return Cell(z, theta - shift, y - c * shift, flux, lz, slabs)


def hex_view(p: Transport, lz: float, slabs: int, bins: int, margin_length: float,
             cells_per_bin: int = 64, flux: float = 1e-3) -> dict:
    """The continuum cell analysed with tools/hex.py's estimators."""
    if bins % slabs:
        raise ValueError("bins must be a multiple of slabs")
    cell = solve_cell(p, lz, slabs, cells_per_bin * (bins // slabs), flux)
    tb, xb = cell.bins(bins, p)
    g = hexmod.Geometry(lz, bins, slabs)
    mb = g.margin_bins(margin_length)
    if g.interior_size(mb) < 2:
        mb = max(0, (g.half - 2 * g.slab_bins - 2) // 2)
    res = hexmod.estimators(hexmod.fold(tb, bins, slabs), hexmod.fold(xb, bins, slabs), g, flux, mb)
    res.update(margin_bins=mb, plate_to_plate=cell.plate_to_plate())
    return res


def default_bins(lz: float, slabs: int, width: float = 1.5) -> int:
    """Bins of width close to `width`, a multiple of 2 * slabs."""
    return max(1, round(lz / width / (2 * slabs))) * 2 * slabs


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------

#: Pilot-like PLACEHOLDER inputs for the self-test table (not measured:
#: lambda_0 and D_12 are dilute-gas magnitudes, k_d is a guess, x_D and n_s
#: are those of the C_hex120 B7 input; lambda_R is Butler-Brokaw with
#: dH = -9.68).
PLACEHOLDER = dict(lf=0.5, D12=10.0, kd=1e-3, xD=15 / 331, ns=331 / 17300, T=1.0)


def placeholder() -> Transport:
    p = PLACEHOLDER
    x = p["xD"]
    lr = p["ns"] * p["D12"] * x * (1 - x) / (1 + x) ** 2 * 9.68**2 / p["T"] ** 2
    return Transport(lr=lr, **p)


def selftest() -> None:
    t_start = time.time()
    p0 = placeholder()
    lz, slabs, bins = 120.0, 20, 80
    margin = hexmod.mean_free_path(p0.ns * (1 + p0.xD))
    print(f"placeholder inputs: {p0}  (dH {p0.dH:.4g}, ell {p0.ell:.4g})")

    # (i) frozen and infinitely fast chemistry, with the HEX estimators.
    print("(i) limits, Lz 120, 20 slabs, 80 bins:")
    sb = (0.5 * lz) / (0.5 * lz - 2.0 * (lz / slabs) / 3.0)
    for name, kd, target in (("k_d = 0", 0.0, p0.lf), ("k_d = 1e-14", 1e-14, p0.lf),
                             ("k_d = 1e12", 1e12, p0.le)):
        r = hex_view(replace(p0, kd=kd), lz, slabs, bins, margin)
        print(f"    {name:12s} e2e_edge/target - 1 = {r['lambda_e2e_edge'] / target - 1:+.2e}"
              f"  interior/target - 1 = {r['lambda_interior'] / target - 1:+.2e}"
              f"  slab-centre bias e2e_slab/target = {r['lambda_e2e_slab'] / target:.6f}"
              f" (conduction: (L/2)/(L/2 - 2w/3) = {sb:.6f})")
        assert abs(r["lambda_e2e_edge"] / target - 1) < 1e-6
        assert abs(r["lambda_interior"] / target - 1) < 1e-6
        # The slab means carry the O(h^2) error of the finite volumes at the
        # slab edges (the profile has a kink there); the interior is exact.
        assert abs(r["lambda_e2e_slab"] / target / sb - 1) < 1e-4

    # (ii) thin slabs: plate-to-plate against lambda* with l = Lz/4. The
    # finite slab width w adds a correction linear in w (for pure
    # conduction exactly w/Lz: the drop between the slab centres is
    # F (Lz/2 - w/2) / lambda), so the limit w -> 0 is also taken by
    # Richardson extrapolation from 2000 and 4000 slabs.
    print("(ii) thin slabs (Lz 120): plate-to-plate vs Brokaw lambda*(l = Lz/4)")
    l_quarter = lz / 4
    worst, worst_extrapolated = 0.0, 0.0
    for phi in (0.1, 0.3, 1.0, 3.0, 10.0):
        ell0sq = (l_quarter / phi) ** 2 * p0.le / p0.lf          # ell^2 lambda_e / lambda_f
        p = replace(p0, kd=p0.D12 * (1 - p0.xD) / (ell0sq * (1 + p0.xD) ** 2))
        want = lambda_star(p.lf, p.lr, l_quarter / p.ell)
        v = {n: solve_cell(p, lz, n, 8).plate_to_plate() for n in (200, 2000, 4000)}
        extrapolated = 2.0 * v[4000] - v[2000]
        worst = max(worst, abs(v[2000] / want - 1))
        worst_extrapolated = max(worst_extrapolated, abs(extrapolated / want - 1))
        print(f"    phi {phi:5.2f}  lambda* {want:.6f}  solver w=0.6: {v[200] / want - 1:+.2e}"
              f"  w=0.06: {v[2000] / want - 1:+.2e}  w=0.03: {v[4000] / want - 1:+.2e}"
              f"  w->0: {extrapolated / want - 1:+.2e}")
    print(f"    worst relative deviation: w = 0.06 {worst:.2e}, extrapolated to w = 0 {worst_extrapolated:.2e}")
    assert worst < 5e-3 and worst_extrapolated < 1e-4

    # (iii) antisymmetry of the composition about the midplanes.
    cps = 64
    cell = solve_cell(p0, lz, slabs, cps)
    m = len(cell.z)
    face = m // 4 + cps // 2                 # z = Lz/4 + w/2, between the slab centres
    k = np.arange(m // 2)
    asym_y = np.abs(cell.y[(face + k) % m] + cell.y[(face - 1 - k) % m]).max() / np.abs(cell.y).max()
    asym_t = np.abs(cell.theta[(face + k) % m] + cell.theta[(face - 1 - k) % m]).max() / np.abs(cell.theta).max()
    print(f"(iii) antisymmetry about the midplane: max |y(+s) + y(-s)| / max|y| = {asym_y:.1e}, T: {asym_t:.1e}")
    assert asym_y < 1e-9 and asym_t < 1e-9

    # (iv) table with the placeholder inputs.
    print("(iv) PLACEHOLDER inputs (not measured), 20 slabs, campaign bins, margin = mean free path"
          f" {margin:.3g}:")
    print(f"    {'L_z':>6s} {'bins':>5s} {'phi':>7s} {'Brokaw*':>8s} {'ctr-ctr':>8s} {'interior':>8s}"
          f" {'e2e_edge':>8s} {'e2e_slab':>8s}   lambda_f {p0.lf:.4g}  lambda_e {p0.le:.4g}")
    for lz_, bins_ in ((120, 80), (240, 80), (480, 160), (960, 320), (1920, 640)):
        r = hex_view(p0, lz_, slabs, bins_, margin, cells_per_bin=16)
        print(f"    {lz_:6.0f} {bins_:5d} {lz_ / 4 / p0.ell:7.3f} {lambda_star(p0.lf, p0.lr, lz_ / 4 / p0.ell):8.4f}"
              f" {r['plate_to_plate']:8.4f} {r['lambda_interior']:8.4f} {r['lambda_e2e_edge']:8.4f}"
              f" {r['lambda_e2e_slab']:8.4f}")
    elapsed = time.time() - t_start
    print(f"brokaw selftest: all checks passed in {elapsed:.2f} s")
    assert elapsed < 10.0


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------

def from_json(path: Path) -> dict[str, float]:
    """Mean of every numeric occurrence of the input keys in a JSON file
    (a `[value, error]` pair counts as its value)."""
    names = {"lambda_0": "lf", "lambda_R": "lr", "D_12": "D12", "k_d": "kd", "x_D": "xD", "n_s": "ns"}
    found: dict[str, list[float]] = {v: [] for v in names.values()}

    def walk(o) -> None:
        if isinstance(o, dict):
            for key, val in o.items():
                if key in names:
                    v = val[0] if isinstance(val, list) and val else val
                    if isinstance(v, (int, float)) and math.isfinite(v):
                        found[names[key]].append(float(v))
                walk(val)
        elif isinstance(o, list):
            for item in o:
                walk(item)

    walk(json.loads(path.read_text()))
    return {k: float(np.mean(v)) for k, v in found.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="docs/DERIVATIONS.md §7 has the derivations.")
    ap.add_argument("--selftest", action="store_true", help="run the checks and the placeholder table")
    ap.add_argument("--from", dest="source", type=Path, help="analyse.py --json output (or similar)")
    ap.add_argument("--lf", type=float, help="frozen conductivity lambda_0")
    ap.add_argument("--lr", type=float, help="reactive part lambda_R")
    ap.add_argument("--D12", type=float, help="mutual diffusion coefficient")
    ap.add_argument("--kd", type=float, help="dissociation rate constant (1/time)")
    ap.add_argument("--xD", type=float, help="dimer fraction of species")
    ap.add_argument("--ns", type=float, help="species number density")
    ap.add_argument("--T", type=float, default=1.0, help="temperature (default 1)")
    ap.add_argument("--Lz", type=float, nargs="+", help="HEX box lengths")
    ap.add_argument("--slabs", type=int, default=20)
    ap.add_argument("--bins", type=int, nargs="+", help="HEX bins per L_z (default: width ~1.5)")
    ap.add_argument("--margin-length", type=float, default=None,
                    help="interior margin (default: mean free path at n = n_s (1 + x_D))")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    vals = from_json(a.source) if a.source else {}
    for k in ("lf", "lr", "D12", "kd", "xD", "ns"):
        if getattr(a, k) is not None:
            vals[k] = getattr(a, k)
    missing = [k for k in ("lf", "lr", "D12", "kd", "xD", "ns") if k not in vals]
    if missing or not a.Lz:
        ap.error(f"missing inputs: {', '.join(missing + ([] if a.Lz else ['Lz']))}")
    if a.bins and len(a.bins) != len(a.Lz):
        ap.error("--bins needs one value per --Lz")
    p = Transport(T=a.T, **vals)
    margin = a.margin_length if a.margin_length is not None else hexmod.mean_free_path(p.ns * (1 + p.xD))
    print(f"inputs: {p}")
    print(f"lambda_f {p.lf:.4g}  lambda_e {p.le:.4g}  dH(Butler-Brokaw) {p.dH:.4g}"
          f"  penetration length ell {p.ell:.4g} -> L_z(phi = 1) = {4 * p.ell:.4g}  margin {margin:.3g}")
    print(f"{'L_z':>8s} {'bins':>5s} {'phi':>8s} {'lambda*':>9s} {'(l*-lf)/lr':>10s} {'interior':>9s}"
          f" {'e2e_edge':>9s} {'e2e_slab':>9s}")
    for i, lz in enumerate(a.Lz):
        bins = a.bins[i] if a.bins else default_bins(lz, a.slabs)
        phi = lz / 4 / p.ell
        ls = lambda_star(p.lf, p.lr, phi)
        r = hex_view(p, lz, a.slabs, bins, margin, cells_per_bin=16)
        print(f"{lz:8.4g} {bins:5d} {phi:8.4g} {ls:9.4g} {(ls - p.lf) / p.lr:10.3f} {r['lambda_interior']:9.4g}"
              f" {r['lambda_e2e_edge']:9.4g} {r['lambda_e2e_slab']:9.4g}")


if __name__ == "__main__":
    main()
