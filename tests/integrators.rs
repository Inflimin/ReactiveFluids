//! Exact identities and integrator checks on small bonded systems.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use reactivefluids::engine::{Engine, Integrator, Molecules};
use reactivefluids::forces::ForceField;
use reactivefluids::init;
use reactivefluids::potential::{Params, Patchy};
use reactivefluids::space::Space;
use reactivefluids::vec3::{V3, add, axpy, cross, dot, norm, scale, sub};

const A: f64 = 0.5; // Vlugt's dumbbell: l = 1, I = 1/4

fn system(n: usize, edge: f64, dimers: usize, integrator: Integrator, seed: u64) -> Engine {
    let model = Patchy::new(Params::default());
    let space = Space::cube(edge);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let (s, u) = init::random_gas(&model, &space, n, dimers, 1.0, &mut rng).unwrap();
    let (v, w) = init::maxwell(&u, A * A, 1.0, &mut rng);
    let mol = Molecules::from_sites(space, &s, &u, v, w, A * A, A);
    Engine::new(mol, ForceField { model, offset: A }, integrator, 0.3)
}

fn energy_at(e: &mut Engine) -> f64 {
    e.compute::<false>();
    e.forces.energy
}

#[test]
fn forces_and_torques_are_the_energy_gradients() {
    let mut e = system(60, 6.5, 20, Integrator::Rotor, 1);
    let patch_pairs = e.forces.short.iter().filter(|p| p.gg > 0.0).count();
    assert!(patch_pairs >= 15, "only {patch_pairs} bonded pairs");
    let h = 1e-6;
    let mut worst = 0.0_f64;
    for i in 0..e.mol.n() {
        e.compute::<false>();
        let f = e.forces.f[i];
        let tau = cross(axpy(e.forces.grad_n[i], A, f), e.mol.u[i]);
        let scale_i = 1.0 + norm(f) + norm(tau);
        for k in 0..3 {
            let x0 = e.mol.x[i];
            e.mol.x[i][k] = x0[k] + h;
            let up = energy_at(&mut e);
            e.mol.x[i][k] = x0[k] - h;
            let um = energy_at(&mut e);
            e.mol.x[i] = x0;
            worst = worst.max(((um - up) / (2.0 * h) - f[k]).abs() / scale_i);
            // rotation about the lab axis k (component of tau along k)
            let axis: V3 = std::array::from_fn(|c| if c == k { 1.0 } else { 0.0 });
            let u0 = e.mol.u[i];
            let rot = |t: f64| reactivefluids::vec3::rotate(u0, axis, t);
            e.mol.u[i] = rot(h);
            let up = energy_at(&mut e);
            e.mol.u[i] = rot(-h);
            let um = energy_at(&mut e);
            e.mol.u[i] = u0;
            worst = worst.max(((um - up) / (2.0 * h) - tau[k]).abs() / scale_i);
        }
    }
    assert!(worst < 1e-6, "worst relative gradient error {worst:e}");
}

fn energy_drift(integrator: Integrator, dt: f64, steps: usize) -> (f64, f64) {
    let mut e = system(200, 12.0, 30, integrator, 2);
    let e0 = e.total_energy();
    let mut sq = 0.0;
    let mut p_max = 0.0_f64;
    for _ in 0..steps {
        e.step::<false>(dt);
        let de = e.total_energy() - e0;
        sq += de * de;
        p_max = p_max.max(norm(e.molecules().momentum()));
    }
    ((sq / steps as f64).sqrt() / e.mol.n() as f64, p_max)
}

#[test]
fn energy_errors_are_second_order_and_momentum_is_conserved() {
    for integ in [Integrator::Rotor, Integrator::Rattle] {
        let t = 0.2;
        let (e1, p1) = energy_drift(integ, 2e-4, (t / 2e-4) as usize);
        let (e2, _) = energy_drift(integ, 1e-4, (t / 1e-4) as usize);
        let ratio = e1 / e2;
        assert!((3.0..5.0).contains(&ratio), "{integ:?}: rms dE/N {e1:e} -> {e2:e}, ratio {ratio}");
        assert!(e1 < 1e-4, "{integ:?}: rms dE/N {e1:e}");
        assert!(p1 < 1e-10, "{integ:?}: momentum {p1:e}");
    }
}

fn final_state(integrator: Integrator, dt: f64, t: f64) -> Molecules {
    let mut e = system(100, 9.0, 20, integrator, 3);
    for _ in 0..(t / dt).round() as usize {
        e.step::<false>(dt);
    }
    e.molecules().clone()
}

fn distance(a: &Molecules, b: &Molecules) -> f64 {
    (0..a.n())
        .map(|i| norm(sub(a.unwrapped(i), b.unwrapped(i))) + norm(sub(a.u[i], b.u[i])))
        .fold(0.0, f64::max)
}

#[test]
fn rotor_and_dumbbells_follow_the_same_trajectory() {
    // Over a short time (before chaos amplifies differences) the two
    // discretisations of the same dynamics differ by O(dt^2).
    let t = 0.04;
    let d1 = distance(&final_state(Integrator::Rotor, 2e-4, t), &final_state(Integrator::Rattle, 2e-4, t));
    let d2 = distance(&final_state(Integrator::Rotor, 1e-4, t), &final_state(Integrator::Rattle, 1e-4, t));
    let ratio = d1 / d2;
    assert!(d1 < 1e-4 && (3.0..5.0).contains(&ratio), "rotor vs RATTLE: {d1:e} -> {d2:e}, ratio {ratio}");
    // LINCS (one correction iteration) against RATTLE at the same dt.
    let dl = distance(&final_state(Integrator::Lincs(1), 1e-4, t), &final_state(Integrator::Rattle, 1e-4, t));
    assert!(dl < 1e-6, "LINCS vs RATTLE {dl:e}");
}

#[test]
fn lincs_keeps_the_bond_length() {
    let mut e = system(100, 9.0, 20, Integrator::Lincs(1), 4);
    let mut worst = 0.0_f64;
    for _ in 0..1000 {
        e.step::<false>(2e-4);
        worst = worst.max(e.bond_error());
    }
    assert!(worst < 1e-8, "LINCS bond error {worst:e}");
    let mut e = system(100, 9.0, 20, Integrator::Rattle, 4);
    for _ in 0..1000 {
        e.step::<false>(2e-4);
    }
    assert!(e.bond_error() < 1e-13, "RATTLE bond error {:e}", e.bond_error());
}

/// `G = sum_i X_i e_i` with unwrapped centres of mass and observed energies.
fn moment(e: &mut Engine) -> (V3, V3) {
    e.compute::<true>();
    let o = e.observables();
    let m = e.molecules().clone();
    let mut g = [0.0; 3];
    for i in 0..m.n() {
        let ei = 0.5 * dot(m.v[i], m.v[i]) + 0.5 * m.inertia * dot(m.w[i], m.w[i]) + e.forces.phi[i];
        g = axpy(g, ei, m.unwrapped(i));
    }
    (g, o.heat)
}

/// A cluster of 40 molecules (15 dimers) in the middle of a large box:
/// no pair crosses the boundary, so unwrapped and minimum-image pair
/// separations agree and the periodic identities become exact.
fn cluster(integrator: Integrator, seed: u64) -> Engine {
    let model = Patchy::new(Params::default());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let small = Space::cube(6.0);
    let (s, u) = init::random_gas(&model, &small, 40, 15, 1.0, &mut rng).unwrap();
    let s: Vec<V3> = s.iter().map(|p| add(*p, [12.0; 3])).collect();
    let (v, w) = init::maxwell(&u, A * A, 1.0, &mut rng);
    let mol = Molecules::from_sites(Space::cube(30.0), &s, &u, v, w, A * A, A);
    Engine::new(mol, ForceField { model, offset: A }, integrator, 0.3)
}

#[test]
fn the_energy_current_is_the_time_derivative_of_the_energy_moment() {
    // J = d/dt sum_i X_i e_i (centres of mass) for an isolated cluster.
    for integ in [Integrator::Rotor, Integrator::Rattle] {
        let mut e = cluster(integ, 5);
        // The difference quotient errs by O(dt^2): 1.2e-3, 7.5e-5, 6.4e-6 at
        // dt = 4e-6, 1e-6, 2.5e-7 (the bonded pairs vibrate fast).
        let dt = 2.5e-7;
        e.step::<false>(dt);
        let (g0, _) = moment(&mut e);
        e.step::<false>(dt);
        let (_, j) = moment(&mut e);
        e.step::<false>(dt);
        let (g2, _) = moment(&mut e);
        let dg = scale(sub(g2, g0), 0.5 / dt);
        let err = norm(sub(dg, j)) / norm(j);
        assert!(err < 2e-5, "{integ:?}: |dG/dt - J| / |J| = {err:e} (J = {j:?})");
    }
}

#[test]
fn the_molecular_virial_is_sum_x_f_for_an_isolated_cluster() {
    let mut e = cluster(Integrator::Rotor, 6);
    e.compute::<true>();
    let w = e.forces.virial();
    let mut xf = [0.0; 9];
    for i in 0..e.mol.n() {
        let (x, f) = (e.mol.x[i], e.forces.f[i]);
        for r in 0..3 {
            for c in 0..3 {
                xf[3 * r + c] += x[r] * f[c];
            }
        }
    }
    let scale_w = w.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    for k in 0..9 {
        assert!((w[k] - xf[k]).abs() < 1e-10 * scale_w, "component {k}: {} vs {}", w[k], xf[k]);
    }
}

/// Velocity Verlet with exact free rotation (rotor) and RATTLE are time
/// reversible: flipping all velocities after `n` steps and integrating `n`
/// more returns to the start (up to the growth of rounding errors).
#[test]
fn integrators_are_time_reversible() {
    for integ in [Integrator::Rotor, Integrator::Rattle] {
        let mut e = system(80, 7.5, 25, integ, 4);
        let start = e.molecules().clone();
        let steps = 400;
        for _ in 0..steps {
            e.step::<false>(1e-4);
        }
        // flip all velocities
        e.molecules();
        for v in e.mol.v.iter_mut().chain(e.mol.w.iter_mut()) {
            *v = scale(*v, -1.0);
        }
        if let Some(d) = &mut e.dumbbells {
            for v in d.v1.iter_mut().chain(d.v2.iter_mut()) {
                *v = scale(*v, -1.0);
            }
        }
        for _ in 0..steps {
            e.step::<false>(1e-4);
        }
        let end = e.molecules().clone();
        let mut dx = 0.0_f64;
        let mut du = 0.0_f64;
        let mut dv = 0.0_f64;
        for i in 0..start.n() {
            dx = dx.max(norm(sub(start.unwrapped(i), end.unwrapped(i))));
            du = du.max(norm(sub(start.u[i], end.u[i])));
            dv = dv.max(norm(add(start.v[i], end.v[i]))).max(norm(add(start.w[i], end.w[i])));
        }
        eprintln!("{integ:?}: reversibility errors x {dx:e} u {du:e} v,w {dv:e}");
        assert!(dx < 1e-8 && du < 1e-8 && dv < 1e-6, "{integ:?} is not time reversible");
    }
}
