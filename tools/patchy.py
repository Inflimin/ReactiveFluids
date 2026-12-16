"""Independent Python implementation of the single-bond patchy LJ potential.

Written from the specification (Vlugt, December 2026, sections 1-2), not
from the Rust code, so it serves as a second reference:

* ``energy``: vectorised pair energy, safe for complex arguments, so
  ``complex_step_gradient`` gives machine-precision derivatives without
  using any analytic derivative.
* ``orientation_average``: <exp(-U/kT)> over both patch orientations at
  fixed distance (Gauss-Legendre in cos(theta_i), cos(theta_j)).
* ``pmf``, ``k_dilute``, ``b2``, ``van_t_hoff``: dilute-gas equilibrium
  properties (number-density units, sigma0 = eps0 = kB = 1).

Conventions: d = r_j - r_i; c_i = n_i.d/r; c_j = -n_j.d/r.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

TWO_SIXTH = 2.0 ** (1.0 / 6.0)


@dataclasses.dataclass(frozen=True)
class Params:
    eps_b: float = 9.2444
    sigma_b: float = 0.534539
    r_h: float = 0.85
    u_h: float = -0.0900
    theta_max_deg: float = 27.0
    dtheta_deg: float = 3.0
    r_cut: float = 2.5

    # Derived constants -------------------------------------------------
    @property
    def r_b(self) -> float:
        return TWO_SIXTH * self.sigma_b

    @property
    def e_shift(self) -> float:
        return 4.0 * (self.r_cut**-12 - self.r_cut**-6)

    @property
    def u0_min(self) -> float:
        return -1.0 - self.e_shift

    @property
    def alpha1(self) -> float:
        l1 = self.r_h - self.r_b
        return 72.0 * self.eps_b / self.r_b**2 * l1**2 / (self.u_h + self.eps_b)

    @property
    def alpha2(self) -> float:
        l2 = TWO_SIXTH - self.r_h
        return 72.0 / TWO_SIXTH**2 * l2**2 / (self.u_h - self.u0_min)

    @property
    def cos_in(self) -> float:
        return math.cos(math.radians(self.theta_max_deg - self.dtheta_deg))

    @property
    def cos_out(self) -> float:
        return math.cos(math.radians(self.theta_max_deg + self.dtheta_deg))


def smooth_step(x):
    """S(x) = 6x^5 - 15x^4 + 10x^3 on (0,1), clamped (branch on Re x)."""
    x = np.asarray(x)
    s = x**3 * (10.0 - 15.0 * x + 6.0 * x * x)
    re = np.real(x)
    return np.where(re <= 0.0, 0.0 * x, np.where(re >= 1.0, 1.0 + 0.0 * x, s))


def quintic(x, alpha):
    return smooth_step(x) + 0.5 * alpha * x * x * (1.0 - x) ** 3


def u0(r, p: Params):
    """LJ truncated and shifted at r_cut (energy shift only)."""
    s6 = r ** -6
    return np.where(np.real(r) < p.r_cut, 4.0 * (s6 * s6 - s6) - p.e_shift, 0.0 * r)


def ub(r, p: Params):
    """The aligned double-well bond potential U_b(r)."""
    r = np.asarray(r)
    re = np.real(r)
    sb6 = (p.sigma_b / r) ** 6
    inner = 4.0 * p.eps_b * (sb6 * sb6 - sb6)
    x = (r - p.r_b) / (p.r_h - p.r_b)
    slope1 = -p.eps_b + (p.u_h + p.eps_b) * quintic(x, p.alpha1)
    z = (TWO_SIXTH - r) / (TWO_SIXTH - p.r_h)
    slope2 = p.u0_min + (p.u_h - p.u0_min) * quintic(z, p.alpha2)
    out = np.where(re <= p.r_b, inner, np.where(re <= p.r_h, slope1, slope2))
    return np.where(re >= TWO_SIXTH, u0(r, p), out)


def g(c, p: Params):
    return smooth_step((c - p.cos_out) / (p.cos_in - p.cos_out))


def energy(d, ni, nj, p: Params):
    """Pair energy for arrays of shape (..., 3)."""
    d, ni, nj = (np.asarray(a) for a in (d, ni, nj))
    r = np.sqrt(np.sum(d * d, axis=-1))
    ci = np.sum(ni * d, axis=-1) / r
    cj = -np.sum(nj * d, axis=-1) / r
    base = u0(r, p)
    return base + g(ci, p) * g(cj, p) * (ub(r, p) - base)


def complex_step_gradient(d, ni, nj, p: Params, h=1e-30):
    """dU/dd, dU/dn_i, dU/dn_j by the complex step (no cancellation)."""
    args = [np.asarray(a, dtype=complex) for a in (d, ni, nj)]
    grads = []
    for which in range(3):
        grad = np.zeros(args[which].shape)
        for k in range(3):
            pert = [a.copy() for a in args]
            pert[which][..., k] += 1j * h
            grad[..., k] = np.imag(energy(*pert, p)) / h
        grads.append(grad)
    return grads


# ----------------------------------------------------------------------
# Dilute-gas equilibrium properties
# ----------------------------------------------------------------------

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def _edge_nodes(p: Params):
    """Nodes/weights in c over [cos_out, 1], split at cos_in (g = 1 above)."""
    a, b = p.cos_out, p.cos_in
    xe = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)
    we = 0.5 * (b - a) * _GL_W
    xc = np.append(xe, 1.0)  # the plateau [cos_in, 1] has g = 1 exactly
    wc = np.append(we, 1.0 - b)
    return xc, wc


def orientation_average(r, p: Params, kt=1.0):
    """<exp(-U/kT)> over uniform n_i, n_j (c_i, c_j uniform on [-1, 1]).

    Returns (average, log of average) for an array of r < r_cut. The
    log is computed with a log-sum-exp so deep wells do not overflow.
    """
    r = np.atleast_1d(np.asarray(r, dtype=float))
    xc, wc = _edge_nodes(p)
    gc = g(xc, p)
    p_out = 0.5 * (1.0 - p.cos_out)  # probability that one patch is inside
    base = u0(r, p)
    du = ub(r, p) - base
    # log of: (1 - p_out^2) + 1/4 sum_ab w_a w_b exp(-g_a g_b dU / kT)
    gg = np.outer(gc, gc).ravel()
    ww = np.log(np.outer(wc, wc).ravel() * 0.25)
    expo = -gg[None, :] * du[:, None] / kt + ww[None, :]
    mx = np.maximum(expo.max(axis=1), 0.0)
    inside = np.exp(expo - mx[:, None]).sum(axis=1)
    lse = mx + np.log(inside + (1.0 - p_out**2) * np.exp(-mx))
    log_avg = -base / kt + lse
    return np.exp(log_avg), log_avg


def pmf(r, p: Params, kt=1.0):
    """w(r) = -kT ln <exp(-U/kT)>."""
    return -kt * orientation_average(r, p, kt)[1]


def _gl_panels(a, b, n_panel, order=16):
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(a, b, n_panel + 1)
    lo, hi = edges[:-1, None], edges[1:, None]
    return (0.5 * (hi - lo) * x + 0.5 * (hi + lo)).ravel(), (0.5 * (hi - lo) * w).ravel()


def radial_nodes(p: Params, upper):
    """Nodes on (0.4, upper]; e^{-U} < 1e-300 below 0.4 for any physical row."""
    knots = sorted({0.40, p.r_b, p.r_h, TWO_SIXTH, p.r_cut, upper})
    knots = [k for k in knots if k <= upper]
    xs, ws = zip(*(_gl_panels(a, b, 64) for a, b in zip(knots[:-1], knots[1:])))
    return np.concatenate(xs), np.concatenate(ws)


def k_dilute(p: Params, kt=1.0, r_bar=0.8):
    """Equilibrium constant K = n_D / n_M^2 (number-density units) of the
    dilute gas, dimers defined by the centre distance r < r_bar (the
    MC convention): K = 1/2 int_0^r_bar 4 pi r^2 <exp(-U/kT)> dr."""
    r, w = radial_nodes(p, r_bar)
    avg, _ = orientation_average(r, p, kt)
    return 0.5 * np.sum(w * 4.0 * math.pi * r * r * avg)


def b2(p: Params, kt=1.0):
    """Second virial coefficient B2 = -2 pi int r^2 (<exp(-U/kT)> - 1) dr."""
    r, w = radial_nodes(p, p.r_cut)
    avg, _ = orientation_average(r, p, kt)
    core = (4.0 * math.pi / 3.0) * 0.40**3  # e^{-U} = 0 below 0.40
    return 0.5 * core - 2.0 * math.pi * np.sum(w * r * r * (avg - 1.0))


def van_t_hoff(p: Params, kt=1.0, r_bar=0.8, h=1e-3):
    """Reaction energy dU = kT^2 dlnK/dT (central difference, h relative)
    and enthalpy dH = dU - kT (2A -> A2 removes one ideal-gas molecule)."""
    kp, km = (k_dilute(p, kt * (1 + s * h), r_bar) for s in (1, -1))
    dlnk = (math.log(kp) - math.log(km)) / (2 * h * kt)
    du = kt * kt * dlnk
    return du, du - kt


def _extremum(f, lo, hi, sign, tol=1e-9):
    """Golden-section search for the minimum of sign*f on [lo, hi]."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = sign * f(c), sign * f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = sign * f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = sign * f(d)
    x = 0.5 * (a + b)
    return x, f(x)


def pmf_features(p: Params, kt=1.0):
    """(w1, r1, dW, r_bar) of Table 2: inner PMF minimum and its position,
    barrier height w(r_bar) - w(r0) and the barrier position."""

    def w(x):
        return float(pmf(np.array([x]), p, kt)[0])

    grid = np.linspace(0.50, 1.0, 501)
    wg = pmf(grid, p, kt)
    i = int(np.argmin(np.where(grid < 0.75, wg, np.inf)))
    j = int(np.argmax(np.where(grid > 0.70, wg, -np.inf)))
    r1, w1 = _extremum(w, grid[i - 1], grid[i + 1], 1.0)
    r_bar, wb = _extremum(w, grid[j - 1], grid[j + 1], -1.0)
    return w1, r1, wb - w(TWO_SIXTH), r_bar
