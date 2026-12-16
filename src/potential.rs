//! The single-bond patchy Lennard-Jones pair potential (T. J. H. Vlugt,
//! "A modified single-bond patchy Lennard-Jones potential with a
//! double-well bond interaction", December 2026; Fortran reference
//! `reference/thijs_fortran/patchpotential.f`).
//!
//! Two particles `i`, `j` at separation `d = r_j - r_i`, distance
//! `r = |d|`, carry unit patch vectors `n_i`, `n_j`. With
//! `c_i = n_i . d / r` and `c_j = -n_j . d / r` (each patch points at the
//! other particle when `c = 1`),
//!
//! ```text
//! U = U0(r) + g(c_i) g(c_j) [Ub(r) - U0(r)]
//! ```
//!
//! * `U0`: Lennard-Jones (`sigma0 = eps0 = 1`) truncated and shifted at
//!   `rc = 2.5` (energy shift only: the force jumps at `rc`, exactly as in
//!   the Monte Carlo code).
//! * `Ub`: a C2 double well. Inner LJ (`sigma_b`, `eps_b`, minimum
//!   `-eps_b` at `r_b = 2^(1/6) sigma_b`) for `r <= r_b`; a quintic
//!   S-curve `f(x; a1)` up to the barrier `u_h` at `r_h`; a second
//!   quintic down to `U0(r0)` at `r0 = 2^(1/6)`; `U0` beyond `r0`.
//! * `g(c) = S((c - cos 30 deg) / (cos 24 deg - cos 30 deg))` with the
//!   smooth step `S(x) = 6x^5 - 15x^4 + 10x^3` (default
//!   `theta_max = 27`, `dtheta = 3` degrees: no trimers, by geometry).
//!
//! `Ub - U0` vanishes with its first two derivatives at `r0`, so the
//! patch term is non-zero only for `r < r0`. A force pass therefore
//! evaluates [`Patchy::ljts`] for every listed pair and adds
//! [`Patchy::patch`] for the few pairs with `r^2 < r0^2`.
//!
//! Gradients are returned with respect to `d`, `n_i` and `n_j`. The force
//! on `j` is `-dU/dd`, on `i` `+dU/dd`; the torque of the orientation
//! dependence on a rotor with axis `n` is `-n x dU/dn`.

use serde::{Deserialize, Serialize};

/// `2^(1/6)`: the LJ minimum in units of sigma.
pub const TWO_SIXTH: f64 = 1.122_462_048_309_373;

/// The adjustable parameters (reduced units, `sigma0 = eps0 = 1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// Depth of the inner (bonded) well, `Ub(r_b) = -eps_b`.
    pub eps_b: f64,
    /// Inner LJ diameter; the bond length is `r_b = 2^(1/6) sigma_b`.
    pub sigma_b: f64,
    /// Position of the barrier top.
    pub r_h: f64,
    /// Energy of the barrier top (`Ub(r_h)`, aligned patches).
    pub u_h: f64,
    /// Patch half-angle at the middle of the smooth edge, degrees.
    pub theta_max_deg: f64,
    /// Half-width of the smooth patch edge, degrees.
    pub dtheta_deg: f64,
    /// LJ cut-off.
    pub r_cut: f64,
    /// `true`: plain LJTS everywhere (the `Llj` switch of the MC code).
    #[serde(default)]
    pub lj_only: bool,
}

impl Default for Params {
    /// The default of `patchpotential.f`: Table 2 row `w1 = -3`,
    /// `dW = 7` at `kT = 1`.
    fn default() -> Params {
        Params {
            eps_b: 9.2444,
            sigma_b: 0.534_539,
            r_h: 0.85,
            u_h: -0.0900,
            theta_max_deg: 27.0,
            dtheta_deg: 3.0,
            r_cut: 2.5,
            lj_only: false,
        }
    }
}

/// The potential with every constant derived from [`Params`] once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Patchy {
    pub params: Params,
    /// `r_cut^2`.
    pub rc2: f64,
    /// Energy shift `4 (rc^-12 - rc^-6)` (subtracted from the LJ).
    pub e_shift: f64,
    /// `r0^2 = 2^(1/3)`: the patch term vanishes beyond.
    pub r0_2: f64,
    r_b: f64,
    sigma_b6: f64,
    /// `U0(r0) = -1 - e_shift`.
    u0_min: f64,
    du1: f64,
    dl1: f64,
    alpha1: f64,
    du2: f64,
    dl2: f64,
    alpha2: f64,
    cos_out: f64,
    inv_dc: f64,
}

/// The patch correction of one pair: its energy and gradients.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchTerm {
    /// `g_i g_j (Ub - U0)`.
    pub energy: f64,
    /// Gradient with respect to `d = r_j - r_i`.
    pub grad_d: [f64; 3],
    /// Gradient with respect to `n_i` (unprojected).
    pub grad_ni: [f64; 3],
    /// Gradient with respect to `n_j` (unprojected).
    pub grad_nj: [f64; 3],
}

/// The smooth step `S(x)` and `S'(x)`, clamped to 0 and 1 outside `[0, 1]`.
#[inline]
pub fn smooth_step(x: f64) -> (f64, f64) {
    if x <= 0.0 {
        (0.0, 0.0)
    } else if x >= 1.0 {
        (1.0, 0.0)
    } else {
        let omx = 1.0 - x;
        (
            x * x * x * (10.0 + x * (-15.0 + 6.0 * x)),
            30.0 * x * x * omx * omx,
        )
    }
}

/// The quintic `f(x; a) = S(x) + (a/2) x^2 (1-x)^3` on `[0, 1]` and
/// `df/dx`: `f(0) = 0`, `f'(0) = 0`, `f''(0) = a`, `f(1) = 1`,
/// `f'(1) = f''(1) = 0`.
#[inline]
fn quintic(x: f64, a: f64) -> (f64, f64) {
    let omx = 1.0 - x;
    let s = x * x * x * (10.0 + x * (-15.0 + 6.0 * x));
    let f = s + 0.5 * a * x * x * omx * omx * omx;
    // f' = x (1-x)^2 [a (1-x) + (30 - 3a/2) x]
    let df = x * omx * omx * (a * omx + (30.0 - 1.5 * a) * x);
    (f, df)
}

impl Patchy {
    /// # Panics
    /// If the parameters do not describe a double well: `r_b < r_h < r0`,
    /// `u_h` above both minima, both S-curves monotone (`0 < alpha < 20`),
    /// `0 < theta_max - dtheta`, `r0 < r_cut`.
    pub fn new(params: Params) -> Patchy {
        let p = params;
        let r_b = TWO_SIXTH * p.sigma_b;
        let rc6 = p.r_cut.powi(-6);
        let e_shift = 4.0 * (rc6 * rc6 - rc6);
        let u0_min = -1.0 - e_shift;
        let du1 = p.u_h + p.eps_b;
        let dl1 = p.r_h - r_b;
        let alpha1 = 72.0 * p.eps_b / (r_b * r_b) * dl1 * dl1 / du1;
        let du2 = p.u_h - u0_min;
        let dl2 = TWO_SIXTH - p.r_h;
        let alpha2 = 72.0 / (TWO_SIXTH * TWO_SIXTH) * dl2 * dl2 / du2;
        let deg = std::f64::consts::PI / 180.0;
        let cos_in = ((p.theta_max_deg - p.dtheta_deg) * deg).cos();
        let cos_out = ((p.theta_max_deg + p.dtheta_deg) * deg).cos();
        if !p.lj_only {
            assert!(
                0.0 < r_b && r_b < p.r_h && p.r_h < TWO_SIXTH && TWO_SIXTH < p.r_cut,
                "need 0 < r_b < r_h < r0 < r_cut (r_b = {r_b}, r_h = {})",
                p.r_h
            );
            assert!(du1 > 0.0 && du2 > 0.0, "the barrier u_h must lie above both minima");
            assert!(
                alpha1 > 0.0 && alpha1 < 20.0 && alpha2 > 0.0 && alpha2 < 20.0,
                "S-curves not monotone: alpha1 = {alpha1}, alpha2 = {alpha2} (need 0 < alpha < 20)"
            );
            assert!(
                p.dtheta_deg > 0.0 && p.theta_max_deg > p.dtheta_deg,
                "need 0 < dtheta < theta_max"
            );
        }
        Patchy {
            params,
            rc2: p.r_cut * p.r_cut,
            e_shift,
            r0_2: TWO_SIXTH * TWO_SIXTH,
            r_b,
            sigma_b6: p.sigma_b.powi(6),
            u0_min,
            du1,
            dl1,
            alpha1,
            du2,
            dl2,
            alpha2,
            cos_out,
            inv_dc: 1.0 / (cos_in - cos_out),
        }
    }

    /// The two S-curve curvatures `(alpha1, alpha2)` (both in `(0, 20)`).
    pub fn alphas(&self) -> (f64, f64) {
        (self.alpha1, self.alpha2)
    }

    /// The bond length `r_b = 2^(1/6) sigma_b`.
    pub fn r_b(&self) -> f64 {
        self.r_b
    }

    /// The truncated and shifted LJ `U0` and `(dU0/dr)/r`, both zero for
    /// `r^2 >= rc^2`. The force on `j` is `-(dU0/dr)/r * d`.
    #[inline(always)]
    pub fn ljts(&self, r2: f64) -> (f64, f64) {
        if r2 >= self.rc2 {
            return (0.0, 0.0);
        }
        let s6 = 1.0 / (r2 * r2 * r2);
        let s12 = s6 * s6;
        (4.0 * (s12 - s6) - self.e_shift, (24.0 * s6 - 48.0 * s12) / r2)
    }

    /// The double well `Ub(r)` and `dUb/dr` for `r < r0` (aligned patches).
    pub fn ub(&self, r: f64) -> (f64, f64) {
        let p = &self.params;
        if r >= TWO_SIXTH {
            let (u, g) = self.ljts(r * r);
            return (u, g * r);
        }
        if r <= self.r_b {
            let s6 = self.sigma_b6 / (r * r).powi(3);
            let s12 = s6 * s6;
            (
                4.0 * p.eps_b * (s12 - s6),
                p.eps_b * (24.0 * s6 - 48.0 * s12) / r,
            )
        } else if r <= p.r_h {
            let (f, df) = quintic((r - self.r_b) / self.dl1, self.alpha1);
            (-p.eps_b + self.du1 * f, self.du1 * df / self.dl1)
        } else {
            let (f, df) = quintic((TWO_SIXTH - r) / self.dl2, self.alpha2);
            (self.u0_min + self.du2 * f, -self.du2 * df / self.dl2)
        }
    }

    /// The patch factor `g(c)` and `dg/dc`.
    #[inline]
    pub fn g(&self, c: f64) -> (f64, f64) {
        let (s, ds) = smooth_step((c - self.cos_out) * self.inv_dc);
        (s, ds * self.inv_dc)
    }

    /// The patch correction `g_i g_j (Ub - U0)` and its gradients, for a
    /// pair with `r^2 = d.d`. Zero (cheaply) unless `r < r0` and both
    /// patches lie within `theta_max + dtheta` of the pair axis.
    #[inline]
    pub fn patch(&self, d: [f64; 3], r2: f64, ni: [f64; 3], nj: [f64; 3]) -> PatchTerm {
        if self.params.lj_only || r2 >= self.r0_2 {
            return PatchTerm::default();
        }
        let r = r2.sqrt();
        let inv_r = 1.0 / r;
        let e = [d[0] * inv_r, d[1] * inv_r, d[2] * inv_r];
        let ci = ni[0] * e[0] + ni[1] * e[1] + ni[2] * e[2];
        let cj = -(nj[0] * e[0] + nj[1] * e[1] + nj[2] * e[2]);
        if ci <= self.cos_out || cj <= self.cos_out {
            return PatchTerm::default();
        }
        let (gi, dgi) = self.g(ci);
        let (gj, dgj) = self.g(cj);
        let (ub, dub) = self.ub(r);
        let (u0, du0_r) = self.ljts(r2);
        let du = ub - u0;
        let ddu = dub - du0_r * r;
        let gg = gi * gj;
        // dU/dd = gg dU' e + dU (g_i' g_j dc_i/dd + g_i g_j' dc_j/dd),
        // dc_i/dd = (n_i - c_i e)/r, dc_j/dd = (-n_j - c_j e)/r.
        let ai = du * dgi * gj * inv_r;
        let aj = du * gi * dgj * inv_r;
        let radial = gg * ddu - ai * ci - aj * cj;
        let mut grad_d = [0.0; 3];
        let mut grad_ni = [0.0; 3];
        let mut grad_nj = [0.0; 3];
        for k in 0..3 {
            grad_d[k] = radial * e[k] + ai * ni[k] - aj * nj[k];
            grad_ni[k] = ai * d[k];
            grad_nj[k] = -aj * d[k];
        }
        PatchTerm {
            energy: gg * du,
            grad_d,
            grad_ni,
            grad_nj,
        }
    }

    /// The full pair energy (reference evaluation, any distance).
    pub fn energy(&self, d: [f64; 3], ni: [f64; 3], nj: [f64; 3]) -> f64 {
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        self.ljts(r2).0 + self.patch(d, r2, ni, nj).energy
    }

    /// The full pair energy and gradients `(U, dU/dd, dU/dn_i, dU/dn_j)`.
    pub fn pair(&self, d: [f64; 3], ni: [f64; 3], nj: [f64; 3]) -> (f64, PatchTerm) {
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let (u0, g0) = self.ljts(r2);
        let mut t = self.patch(d, r2, ni, nj);
        for k in 0..3 {
            t.grad_d[k] += g0 * d[k];
        }
        (u0 + t.energy, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_double_well_is_c2_at_every_join() {
        let m = Patchy::new(Params::default());
        let h = 1e-6;
        let curv = |r: f64| (m.ub(r + h).1 - m.ub(r - h).1) / (2.0 * h);
        for (r, value) in [
            (m.r_b(), -m.params.eps_b),
            (m.params.r_h, m.params.u_h),
            (TWO_SIXTH, -1.0 - m.e_shift),
        ] {
            let (lo, hi) = (m.ub(r - 1e-12), m.ub(r + 1e-12));
            assert!((lo.0 - value).abs() < 1e-9 && (hi.0 - value).abs() < 1e-9);
            assert!(lo.1.abs() < 1e-7 && hi.1.abs() < 1e-7, "slope at {r}");
            // One-sided curvatures extrapolated linearly to the join (the
            // third derivative jumps there: the potential is C2, not C3).
            let side = |s: f64| 2.0 * curv(r + s * 2.0 * h) - curv(r + s * 4.0 * h);
            let (cl, cr) = (side(-1.0), side(1.0));
            let k_b = 72.0 * m.params.eps_b / (m.r_b() * m.r_b());
            assert!((cl - cr).abs() < 1e-5 * k_b, "curvature at {r}: {cl} {cr}");
        }
        let (a1, a2) = m.alphas();
        assert!((a1 - 12.62).abs() < 0.01 && (a2 - 4.75).abs() < 0.01, "Table 2: {a1} {a2}");
    }
}
