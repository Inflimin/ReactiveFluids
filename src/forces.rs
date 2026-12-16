//! The force pass: site forces and patch gradients of all molecules.
//!
//! Molecule `i` has its centre of mass at `X_i`, axis `u_i` and its
//! interaction site at `s_i = X_i - a u_i` (`a` = [`ForceField::offset`];
//! `a = 0` puts the site at the centre of mass). The patch vector of the
//! site is `n_i = u_i`. Every listed pair gets the truncated and shifted
//! LJ; pairs with `r < r0 = 2^(1/6)` are collected in [`Forces::short`]
//! and get the patch correction. The pass returns, per molecule,
//!
//! * `f[i]`: the force on the site (= the force on the molecule),
//! * `grad_n[i]`: `dU/dn_i` (unprojected; its torque is `-n_i x grad_n`),
//!
//! from which the integrators build their own equations of motion.
//!
//! # Observed passes
//!
//! With `OBS = true` the pass also accumulates, per molecule, the energy
//! share `phi_i = 1/2 sum_j u_ij` and the tensors
//!
//! ```text
//! M_i = 1/2 sum_j D_ij (x) F_ij,     R_i = 1/2 sum_j D_ij (x) tau^p_ij
//! ```
//!
//! with `D_ij = X_i - X_j` (centres of mass), `F_ij` the force of `j` on
//! `i` and `tau^p_ij = -n_i x dU_ij/dn_i` the patch torque of the pair on
//! `i`. The molecular pressure tensor is `P V = sum M V V + sum_i M_i`, and
//! the energy current is `J = sum_i (e_i V_i + M_i sdot_i + R_i w_i)` with
//! the site velocity `sdot_i = V_i + w_i x (s_i - X_i)` (see
//! `docs/DERIVATIONS.md`).

use crate::neighbor::VerletList;
use crate::potential::Patchy;
use crate::space::Space;
use crate::vec3::{V3, axpy, cross, dot, outer, scale, sub};

/// A pair inside `r0`: candidates for the patch term and for bonds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ShortPair {
    pub i: u32,
    pub j: u32,
    /// `s_j - s_i` (minimum image).
    pub d: V3,
    pub r2: f64,
    /// The patch factor product `g_i g_j` (0 for non-aligned pairs).
    pub gg: f64,
    /// The full pair energy.
    pub energy: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct ForceField {
    pub model: Patchy,
    /// Distance `a` of the site behind the centre of mass along `-u`.
    pub offset: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Forces {
    pub f: Vec<V3>,
    pub grad_n: Vec<V3>,
    pub energy: f64,
    pub short: Vec<ShortPair>,
    /// Filled on observed passes only.
    pub phi: Vec<f64>,
    pub m: Vec<[f64; 9]>,
    pub r: Vec<[f64; 9]>,
}

impl Forces {
    pub fn new(n: usize) -> Forces {
        Forces {
            f: vec![[0.0; 3]; n],
            grad_n: vec![[0.0; 3]; n],
            phi: vec![0.0; n],
            m: vec![[0.0; 9]; n],
            r: vec![[0.0; 9]; n],
            ..Forces::default()
        }
    }

    /// `sum_i M_i`: the configurational part of `P V` (row-major).
    pub fn virial(&self) -> [f64; 9] {
        let mut w = [0.0; 9];
        for m in &self.m {
            for k in 0..9 {
                w[k] += m[k];
            }
        }
        w
    }
}

impl ForceField {
    /// Site positions `s_i = X_i - a u_i`.
    pub fn sites(&self, x: &[V3], u: &[V3], out: &mut Vec<V3>) {
        out.clear();
        out.extend(x.iter().zip(u).map(|(x, u)| axpy(*x, -self.offset, *u)));
    }

    /// One force pass over the list `list` (built on the same sites).
    pub fn compute<const OBS: bool>(
        &self,
        space: &Space,
        s: &[V3],
        u: &[V3],
        list: &VerletList,
        out: &mut Forces,
    ) {
        let n = s.len();
        let model = &self.model;
        out.f.iter_mut().for_each(|f| *f = [0.0; 3]);
        out.grad_n.iter_mut().for_each(|g| *g = [0.0; 3]);
        out.short.clear();
        if OBS {
            out.phi.iter_mut().for_each(|p| *p = 0.0);
            out.m.iter_mut().for_each(|m| *m = [0.0; 9]);
            out.r.iter_mut().for_each(|r| *r = [0.0; 9]);
        }
        let mut energy = 0.0;
        let a = self.offset;
        for i in 0..n {
            let si = s[i];
            let mut fi = [0.0; 3];
            let row = list.start[i] as usize..list.start[i + 1] as usize;
            for &j in &list.partners[row] {
                let j = j as usize;
                let d = space.image(sub(s[j], si));
                let r2 = dot(d, d);
                if r2 >= model.rc2 {
                    continue;
                }
                let (mut uij, g0) = model.ljts(r2);
                // grad_d of U0; the force on i is +grad, on j -grad.
                let mut grad = scale(d, g0);
                if r2 < model.r0_2 {
                    let t = model.patch(d, r2, u[i], u[j]);
                    uij += t.energy;
                    grad = [grad[0] + t.grad_d[0], grad[1] + t.grad_d[1], grad[2] + t.grad_d[2]];
                    if t.energy != 0.0 {
                        for k in 0..3 {
                            out.grad_n[i][k] += t.grad_ni[k];
                            out.grad_n[j][k] += t.grad_nj[k];
                        }
                    }
                    let gg = model.g(dot(u[i], d) / r2.sqrt()).0 * model.g(-dot(u[j], d) / r2.sqrt()).0;
                    out.short.push(ShortPair { i: i as u32, j: j as u32, d, r2, gg, energy: uij });
                    if OBS && t.energy != 0.0 {
                        let dij = axpy(scale(d, -1.0), a, sub(u[i], u[j]));
                        let ti = cross(u[i], t.grad_ni);
                        let tj = cross(u[j], t.grad_nj);
                        // tau^p = -n x grad_n; R_i += 1/2 D_ij (x) tau_i,
                        // R_j += 1/2 D_ji (x) tau_j = 1/2 D_ij (x) (-tau_j).
                        let oi = outer(dij, ti);
                        let oj = outer(dij, tj);
                        for k in 0..9 {
                            out.r[i][k] -= 0.5 * oi[k];
                            out.r[j][k] += 0.5 * oj[k];
                        }
                    }
                }
                energy += uij;
                for k in 0..3 {
                    fi[k] += grad[k];
                    out.f[j][k] -= grad[k];
                }
                if OBS {
                    out.phi[i] += 0.5 * uij;
                    out.phi[j] += 0.5 * uij;
                    // D_ij = X_i - X_j = -d + a (u_i - u_j); F_ij = grad.
                    let dij = axpy(scale(d, -1.0), a, sub(u[i], u[j]));
                    let o = outer(dij, grad);
                    for k in 0..9 {
                        out.m[i][k] += 0.5 * o[k];
                        out.m[j][k] += 0.5 * o[k];
                    }
                }
            }
            for k in 0..3 {
                out.f[i][k] += fi[k];
            }
        }
        out.energy = energy;
    }
}
