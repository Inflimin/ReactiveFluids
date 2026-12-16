//! Exact identities of the observed force pass under periodic boundaries:
//! the molecular pressure tensor `P V` and the energy current `J` that the
//! Green-Kubo viscosity and conductivity integrate.
//!
//! `tests/integrators.rs` checks the virial and `J` on an isolated cluster,
//! where no pair crosses the box. Here a dense periodic fluid is placed so
//! that a bonded dimer straddles a corner of the box and many bonded and
//! LJ pairs cross the faces, which exercises the minimum-image centre
//! separation `D_ij = -d + a (u_i - u_j)` of `forces.rs` and, for RATTLE,
//! the dumbbell-to-rotor conversion before `Engine::observables`.
//!
//! Sign convention of `Engine::observables`: `P V = sum_i V_i (x) V_i + W`
//! (row-major, `M = 1`) with the configurational part
//! `W_rc = sum_{i<j} D_ij,r F_ij,c`, `D_ij = X_i - X_j` (centres of mass)
//! and `F_ij` the force of `j` on `i`. Under the homogeneous strain
//! `X_a -> X_a + eps_ab X_b` of the centres of mass (box and periodic
//! images strained alike, axes fixed) this is `W_rc = -dU/d eps_cr`: the
//! transpose of `-dU/d eps`, which matters because `W` is not symmetric.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use reactivefluids::engine::{Engine, Integrator, Molecules, Observables};
use reactivefluids::forces::ForceField;
use reactivefluids::init;
use reactivefluids::potential::{Params, Patchy};
use reactivefluids::space::Space;
use reactivefluids::vec3::{V3, add, axpy, dot, norm, scale, sub};

/// Vlugt's dumbbell: site offset `a`, `I = a^2`.
const A: f64 = 0.5;
const N: usize = 200;
/// Box edge: density 0.58 (smallest edge the neighbour list allows with
/// skin 0.3 is 5.6).
const EDGE: f64 = 7.0;
const DIMERS: usize = 60;
const SKIN: f64 = 0.3;

fn model() -> Patchy {
    Patchy::new(Params::default())
}

/// The periodic test fluid (rotor view), shifted so that the sites of
/// dimer `(0, 1)` straddle the corner of the box.
fn fluid() -> Molecules {
    let space = Space::cube(EDGE);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
    let (s, u) = init::random_gas(&model(), &space, N, DIMERS, 1.0, &mut rng).unwrap();
    let (v, w) = init::maxwell(&u, A * A, 1.0, &mut rng);
    let mid = axpy(s[0], 0.5, space.image(sub(s[1], s[0])));
    let s: Vec<V3> = s.iter().map(|p| sub(*p, mid)).collect();
    Molecules::from_sites(space, &s, &u, v, w, A * A, A)
}

fn engine(mol: Molecules, integrator: Integrator) -> Engine {
    Engine::new(mol, ForceField { model: model(), offset: A }, integrator, SKIN)
}

/// The observables of the current state (observed force pass first).
fn observe(e: &mut Engine) -> Observables {
    e.compute::<true>();
    e.observables()
}

/// The RATTLE engine one short step after `mol`: its molecular view then
/// comes from `Dumbbells::to_molecules`, the path production observes.
fn rattle_after_a_step(mol: Molecules) -> Engine {
    let mut e = engine(mol, Integrator::Rattle);
    e.step::<false>(1e-4);
    e
}

/// Site positions `s_i = X_i - a u_i` of the rotor view.
fn sites(m: &Molecules) -> Vec<V3> {
    m.x.iter().zip(&m.u).map(|(x, u)| axpy(*x, -A, *u)).collect()
}

/// Pairs within the cut-off whose site separation crosses the box:
/// `(all, bonded)`, bonded meaning both patches at least partly aligned
/// (`gg > 0`) inside `r0`.
fn crossing_pairs(e: &mut Engine) -> (usize, usize) {
    e.compute::<false>();
    let m = e.molecules().clone();
    let s = sites(&m);
    let rc2 = e.ff.model.rc2;
    let crosses = |i: usize, j: usize| {
        let raw = sub(s[j], s[i]);
        norm(sub(raw, m.space.image(raw))) > 0.5 * EDGE
    };
    let mut all = 0;
    for i in 0..N {
        for j in i + 1..N {
            let d = m.space.image(sub(s[j], s[i]));
            if dot(d, d) < rc2 && crosses(i, j) {
                all += 1;
            }
        }
    }
    let bonded =
        e.forces.short.iter().filter(|p| p.gg > 0.0 && crosses(p.i as usize, p.j as usize)).count();
    (all, bonded)
}

/// Largest component difference relative to the larger norm.
fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
    let n = |x: &[f64]| x.iter().map(|y| y * y).sum::<f64>().sqrt();
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    n(&d) / n(a).max(n(b))
}

#[test]
fn the_test_fluid_has_bonds_across_the_box_faces() {
    let mut e = engine(fluid(), Integrator::Rotor);
    let (all, bonded) = crossing_pairs(&mut e);
    let bonds = e.forces.short.iter().filter(|p| p.gg > 0.0).count();
    eprintln!("{bonds} aligned short pairs, {bonded} of them across the box; {all} pairs within r_cut across the box");
    assert!(bonds >= 40 && bonded >= 5 && all >= 500, "{bonds} bonds, {bonded} crossing, {all} crossing pairs");
}

/// (a) Translating every centre of mass by a non-lattice vector (then
/// wrapping) changes which pairs cross the box, not `U`, `P V` or `J`.
#[test]
fn energy_pressure_tensor_and_heat_current_are_translation_invariant() {
    let shift: V3 = [0.37 * EDGE, -1.91, 2.63 + 1e-3];
    for integrator in [Integrator::Rotor, Integrator::Rattle] {
        let mut e = match integrator {
            Integrator::Rotor => engine(fluid(), integrator),
            _ => rattle_after_a_step(fluid()),
        };
        let o = observe(&mut e);
        let mut moved = e.molecules().clone();
        for x in &mut moved.x {
            *x = add(*x, shift);
            moved.space.wrap(x);
        }
        let mut f = engine(moved, integrator);
        let p = observe(&mut f);
        let (du, dpv, dj) = (
            (o.potential - p.potential).abs() / o.potential.abs(),
            rel_diff(&o.pv, &p.pv),
            rel_diff(&o.heat, &p.heat),
        );
        eprintln!("{integrator:?}: translation changes U by {du:.1e}, PV by {dpv:.1e}, J by {dj:.1e} (relative)");
        assert!(du < 1e-12 && dpv < 1e-12 && dj < 1e-12, "{integrator:?}: {du:e} {dpv:e} {dj:e}");
    }
}

/// The potential energy of the rotor view `m` with the centres of mass
/// strained by `1 + eps` (row-major), the periodic images strained alike
/// and the axes fixed: an all-pairs sum independent of `forces.rs`.
///
/// For a pair with minimum-image site separation `d0` (unstrained), the
/// centre separation is `D0 = d0 + a (u_j - u_i)` and the strained site
/// separation `d0 + eps D0`. Returns `U(eps)` and `U(-eps)` summed pair by
/// pair as differences, `sum_pairs [u(+eps) - u(-eps)]`, which keeps the
/// rounding of the central difference at the level of single pairs.
fn strained_energy_difference(model: &Patchy, m: &Molecules, eps: &[f64; 9]) -> f64 {
    let s = sites(m);
    let reach2 = (model.params.r_cut + 0.1).powi(2);
    let strain = |d0: V3, d_x: V3, sign: f64| -> V3 {
        std::array::from_fn(|r| d0[r] + sign * (0..3).map(|c| eps[3 * r + c] * d_x[c]).sum::<f64>())
    };
    let mut diff = 0.0;
    for i in 0..m.n() {
        for j in i + 1..m.n() {
            let d0 = m.space.image(sub(s[j], s[i]));
            if dot(d0, d0) > reach2 {
                continue;
            }
            let dx = add(d0, scale(sub(m.u[j], m.u[i]), A));
            diff += model.energy(strain(d0, dx, 1.0), m.u[i], m.u[j])
                - model.energy(strain(d0, dx, -1.0), m.u[i], m.u[j]);
        }
    }
    diff
}

/// `dU/d eps_k` by the fourth-order central difference
/// `[8 (U(h) - U(-h)) - (U(2h) - U(-2h))] / 12h`. The plain second-order
/// difference at `h = 1e-6` agrees only to ~1e-6 on the smallest
/// components (truncation, growing as `h^2`, and rounding, growing as
/// `1/h`, are both ~1e-8 of the largest); with this stencil the
/// remaining differences at `h = 1e-5` are rounding (they shrink from
/// `h = 3e-6` to `3e-5`), a few 1e-8 at most.
fn strain_derivative(model: &Patchy, m: &Molecules, k: usize, h: f64) -> f64 {
    let at = |x: f64| {
        let mut eps = [0.0; 9];
        eps[k] = x;
        strained_energy_difference(model, m, &eps)
    };
    (8.0 * at(h) - at(2.0 * h)) / (12.0 * h)
}

/// The plain all-pairs energy (cross-check of the force pass' `U`).
fn all_pairs_energy(model: &Patchy, m: &Molecules) -> f64 {
    let s = sites(m);
    let mut u = 0.0;
    for i in 0..m.n() {
        for j in i + 1..m.n() {
            u += model.energy(m.space.image(sub(s[j], s[i])), m.u[i], m.u[j]);
        }
    }
    u
}

/// (b) The configurational part of `P V` is the strain derivative of the
/// energy, all nine components, for both integrators' force paths.
#[test]
fn the_molecular_virial_is_minus_the_strain_derivative_of_the_energy() {
    let model = model();
    let h = 1e-5;
    for integrator in [Integrator::Rotor, Integrator::Rattle] {
        let mut e = match integrator {
            Integrator::Rotor => engine(fluid(), integrator),
            _ => rattle_after_a_step(fluid()),
        };
        let o = observe(&mut e);
        let m = e.molecules().clone();
        let u_ref = all_pairs_energy(&model, &m);
        assert!((o.potential - u_ref).abs() < 1e-12 * u_ref.abs(), "{integrator:?}: U {} vs {u_ref}", o.potential);
        // W = P V - sum V (x) V
        let mut w = o.pv;
        for v in &m.v {
            for r in 0..3 {
                for c in 0..3 {
                    w[3 * r + c] -= v[r] * v[c];
                }
            }
        }
        let w_max = w.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
        let mut worst = 0.0_f64;
        for r in 0..3 {
            for c in 0..3 {
                // W_rc = -dU/d eps_cr
                let du = strain_derivative(&model, &m, 3 * c + r, h);
                let k = 3 * r + c;
                let err = (w[k] + du).abs() / w[k].abs().max(1e-6 * w_max);
                eprintln!("{integrator:?}: W[{r}{c}] = {:+.12e}, -dU/deps[{c}{r}] = {:+.12e}, rel {err:.1e}", w[k], -du);
                worst = worst.max(err);
            }
        }
        assert!(worst < 1e-6, "{integrator:?}: worst relative virial error {worst:e}");
    }
}

/// (c) One state, observed through the rotor and through the RATTLE
/// force path and dumbbell-to-rotor conversion, gives the same `U`,
/// `P V` and `J`; the dumbbell atoms carry the rotor's kinetic energy.
#[test]
fn rotor_and_rattle_observe_the_same_state_identically() {
    let mut rattle = rattle_after_a_step(fluid());
    let o_rattle = observe(&mut rattle);
    let mut rotor = engine(rattle.molecules().clone(), Integrator::Rotor);
    let o_rotor = observe(&mut rotor);
    let du = (o_rotor.potential - o_rattle.potential).abs() / o_rotor.potential.abs();
    let dk = (o_rotor.kin_trans + o_rotor.kin_rot - o_rattle.kin_trans - o_rattle.kin_rot).abs()
        / (o_rotor.kin_trans + o_rotor.kin_rot);
    let dpv = rel_diff(&o_rotor.pv, &o_rattle.pv);
    let dj = rel_diff(&o_rotor.heat, &o_rattle.heat);
    // Kinetic energy of the atoms (mass 1/2 each) against the rotor view.
    let d = rattle.dumbbells.as_ref().unwrap();
    let atoms: f64 = d.v1.iter().chain(&d.v2).map(|v| 0.25 * dot(*v, *v)).sum();
    let datoms = (atoms - o_rattle.kin_trans - o_rattle.kin_rot).abs() / atoms;
    eprintln!("rotor vs RATTLE: U {du:.1e}, K {dk:.1e}, PV {dpv:.1e}, J {dj:.1e}; atoms vs rotor K {datoms:.1e}");
    assert!(du < 1e-12 && dk < 1e-12 && dpv < 1e-12 && dj < 1e-12 && datoms < 1e-12);
}
