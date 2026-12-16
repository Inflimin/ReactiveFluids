//! Initial configurations: a random gas with a chosen number of dimers,
//! and Maxwell-Boltzmann velocities.
//!
//! A dimer is inserted with its internal coordinates drawn from the
//! Boltzmann weight of the isolated pair, `r^2 exp(-U(r, c_i, c_j)/kT)` on
//! `r < r_bond_max`, `c_i, c_j > cos(theta_out)` (rejection sampling), so a
//! fluid that starts at the equilibrium composition also starts close to
//! equilibrium internally: essential for the frozen (high-barrier) member,
//! which cannot relax its composition by itself.

use crate::potential::Patchy;
use crate::space::Space;
use crate::vec3::{V3, add, axpy, cross, norm, norm2, perp, scale, sub};
use rand::{Rng, RngExt};
use rand_distr::{Distribution, StandardNormal};

/// A uniformly random unit vector.
pub fn random_unit<R: Rng + ?Sized>(rng: &mut R) -> V3 {
    loop {
        let z: V3 = std::array::from_fn(|_| StandardNormal.sample(rng));
        let n = norm(z);
        if n > 1e-8 {
            return scale(z, 1.0 / n);
        }
    }
}

/// A unit vector at angle `acos(c)` from the unit vector `axis`, random azimuth.
pub fn tilted<R: Rng + ?Sized>(axis: V3, c: f64, rng: &mut R) -> V3 {
    let e = perp(random_unit(rng), axis);
    let e = scale(e, 1.0 / norm(e));
    let s = (1.0 - c * c).max(0.0).sqrt();
    add(scale(axis, c), scale(e, s))
}

/// Internal coordinates `(r, c_i, c_j)` of an isolated dimer at
/// temperature `t`, drawn from `r^2 exp(-U/t)` on `r in [r_lo, r_max]`,
/// both `c` in `[cos theta_out, 1]` (rejection against a uniform proposal).
pub fn dimer_internal<R: Rng + ?Sized>(model: &Patchy, t: f64, r_max: f64, rng: &mut R) -> (f64, f64, f64) {
    let p = &model.params;
    let c_out = ((p.theta_max_deg + p.dtheta_deg).to_radians()).cos();
    let r_lo = 0.5 * model.r_b();
    // Envelope: r^2 <= r_max^2, exp(-U/t) <= exp(eps_b'/t) with U >= -eps_b - 1.
    let u_floor = -p.eps_b - 1.0;
    let energy = |r: f64, ci: f64, cj: f64| {
        let d = [0.0, 0.0, r];
        model.energy(d, tilted_fixed([0.0, 0.0, 1.0], ci), tilted_fixed([0.0, 0.0, -1.0], cj))
    };
    loop {
        let r = r_lo + (r_max - r_lo) * rng.random::<f64>();
        let ci = c_out + (1.0 - c_out) * rng.random::<f64>();
        let cj = c_out + (1.0 - c_out) * rng.random::<f64>();
        let w = (r * r / (r_max * r_max)) * (-(energy(r, ci, cj) - u_floor) / t).exp();
        assert!(w <= 1.0 + 1e-12, "rejection envelope violated");
        if rng.random::<f64>() < w {
            return (r, ci, cj);
        }
    }
}

/// A unit vector at angle `acos(c)` from the z-aligned `axis` (`+-z`), in
/// the x-z plane (the energy depends only on `c`).
fn tilted_fixed(axis: V3, c: f64) -> V3 {
    let s = (1.0 - c * c).max(0.0).sqrt();
    [s, 0.0, c * axis[2]]
}

/// Sites and axes of `n` molecules, the first `2 * dimers` paired as
/// dimers `(0,1), (2,3), ...`: sites at least `min_dist` from all others
/// (except the partner), uniformly random otherwise.
pub fn random_gas<R: Rng + ?Sized>(
    model: &Patchy,
    space: &Space,
    n: usize,
    dimers: usize,
    t: f64,
    rng: &mut R,
) -> Result<(Vec<V3>, Vec<V3>), String> {
    let min_dist = 0.95_f64;
    let r_max = 0.8;
    let mut s: Vec<V3> = Vec::with_capacity(n);
    let mut u: Vec<V3> = Vec::with_capacity(n);
    let free = |p: V3, s: &[V3]| s.iter().all(|q| norm2(space.image(sub(p, *q))) > min_dist * min_dist);
    let attempts = 10_000 * n.max(1);
    let mut tries = 0;
    while s.len() < n {
        tries += 1;
        if tries > attempts {
            return Err(format!("could not place {n} molecules in box {:?}", space.l));
        }
        let p: V3 = std::array::from_fn(|k| rng.random::<f64>() * space.l[k]);
        if s.len() < 2 * dimers {
            let (r, ci, cj) = dimer_internal(model, t, r_max, rng);
            let e = random_unit(rng);
            let q = axpy(p, r, e);
            if free(p, &s) && free(q, &s) {
                s.push(p);
                u.push(tilted(e, ci, rng));
                s.push(q);
                u.push(tilted(scale(e, -1.0), cj, rng));
            }
        } else if free(p, &s) {
            s.push(p);
            u.push(random_unit(rng));
        }
    }
    Ok((s, u))
}

/// Maxwell-Boltzmann velocities at temperature `t` with zero total
/// momentum, angular velocities perpendicular to the axes, then an exact
/// rescale to kinetic temperature `t` on `5N - 3` degrees of freedom.
pub fn maxwell<R: Rng + ?Sized>(u: &[V3], inertia: f64, t: f64, rng: &mut R) -> (Vec<V3>, Vec<V3>) {
    let n = u.len();
    let mut v: Vec<V3> = (0..n)
        .map(|_| std::array::from_fn(|_| StandardNormal.sample(rng)))
        .collect();
    let mean = scale(v.iter().fold([0.0; 3], |a, x| add(a, *x)), 1.0 / n as f64);
    for x in &mut v {
        *x = scale(sub(*x, mean), t.sqrt());
    }
    let mut w: Vec<V3> = u
        .iter()
        .map(|ui| {
            let z: V3 = std::array::from_fn(|_| StandardNormal.sample(rng));
            scale(perp(z, *ui), (t / inertia).sqrt())
        })
        .collect();
    let kin = 0.5 * v.iter().map(|x| norm2(*x)).sum::<f64>()
        + 0.5 * inertia * w.iter().map(|x| norm2(*x)).sum::<f64>();
    let target = 0.5 * (5 * n - 3) as f64 * t;
    let f = (target / kin).sqrt();
    for x in v.iter_mut().chain(w.iter_mut()) {
        *x = scale(*x, f);
    }
    (v, w)
}

/// Angular velocity of a rotor seen from a point: `w x c` (helper for
/// tests and diagnostics).
pub fn point_velocity(v: V3, w: V3, c: V3) -> V3 {
    add(v, cross(w, c))
}
