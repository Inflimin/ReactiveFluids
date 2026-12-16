//! The molecular state, its equations of motion and the instantaneous
//! observables.
//!
//! A molecule is a linear rigid rotor of mass `M = 1`: centre of mass
//! `X`, velocity `V`, unit axis `u` (the patch vector), angular velocity
//! `w` (perpendicular to `u`), moment of inertia `I`. Its interaction site
//! sits at `s = X - a u`. Three integrators move the same molecules:
//!
//! * [`Integrator::Rotor`]: velocity Verlet for the rigid rotor. Kick
//!   `V += h F`, `w += h tau / I` with the torque about the centre of mass
//!   `tau = (s - X) x F - u x dU/du = -u x (dU/du + a F)`; drift `X += dt V`
//!   and the exact free rotation of `u` about `w` by `|w| dt`.
//! * [`Integrator::Rattle`] and [`Integrator::Lincs`]: Vlugt's dumbbell.
//!   Two atoms of mass `M/2` a distance `l = 2a` apart: the site atom at
//!   `s` and a non-interacting tip at `s + l u`, the bond held by a
//!   constraint (`I = M l^2 / 4 = a^2`). Velocity Verlet with the
//!   constraint solved by RATTLE (exact, closed form for one bond) or by
//!   LINCS (Hess et al. 1997; for a single bond the matrix expansion is
//!   exact and only the correction for rotational lengthening iterates).
//!
//! The rotor and the dumbbell integrate the same Hamiltonian; their
//! trajectories agree to `O(dt^2)`, which `tests/integrators.rs` checks.

use crate::forces::{ForceField, Forces};
use crate::neighbor::VerletList;
use crate::space::Space;
use crate::vec3::{V3, add, axpy, cross, dot, norm, norm2, perp, rotate, scale, sub};
use rand::Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Integrator {
    #[default]
    Rotor,
    Rattle,
    /// LINCS with this many iterations of the lengthening correction.
    Lincs(u32),
}

/// The rigid-rotor state (centre-of-mass frame).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Molecules {
    pub space: Space,
    /// Centres of mass, wrapped into the box.
    pub x: Vec<V3>,
    /// Box crossings of `x` (the unwrapped position is `x + image L`).
    pub image: Vec<[i64; 3]>,
    pub v: Vec<V3>,
    pub u: Vec<V3>,
    pub w: Vec<V3>,
    pub inertia: f64,
}

impl Molecules {
    /// Molecules with sites `s` (site offset `a`), axes `u`, velocities.
    pub fn from_sites(
        space: Space,
        s: &[V3],
        u: &[V3],
        v: Vec<V3>,
        w: Vec<V3>,
        inertia: f64,
        a: f64,
    ) -> Molecules {
        let mut x = Vec::with_capacity(s.len());
        let mut image = Vec::with_capacity(s.len());
        for (si, ui) in s.iter().zip(u) {
            let mut xi = axpy(*si, a, *ui);
            space.wrap(&mut xi);
            x.push(xi);
            image.push([0; 3]);
        }
        Molecules { space, x, image, v, u: u.to_vec(), w, inertia }
    }

    pub fn n(&self) -> usize {
        self.x.len()
    }

    pub fn unwrapped(&self, i: usize) -> V3 {
        std::array::from_fn(|k| self.x[i][k] + self.image[i][k] as f64 * self.space.l[k])
    }

    pub fn kinetic_translational(&self) -> f64 {
        0.5 * self.v.iter().map(|v| norm2(*v)).sum::<f64>()
    }

    pub fn kinetic_rotational(&self) -> f64 {
        0.5 * self.inertia * self.w.iter().map(|w| norm2(*w)).sum::<f64>()
    }

    pub fn momentum(&self) -> V3 {
        self.v.iter().fold([0.0; 3], |a, v| add(a, *v))
    }

    /// Degrees of freedom with zero total momentum: `5 N - 3`.
    pub fn dof(&self) -> usize {
        5 * self.n() - 3
    }

    /// Largest `|u| - 1` and `|u . w| / |w|`.
    pub fn rotor_errors(&self) -> (f64, f64) {
        let mut e = (0.0_f64, 0.0_f64);
        for (u, w) in self.u.iter().zip(&self.w) {
            e.0 = e.0.max((norm(*u) - 1.0).abs());
            let wn = norm(*w);
            if wn > 0.0 {
                e.1 = e.1.max(dot(*u, *w).abs() / wn);
            }
        }
        e
    }
}

/// The dumbbell state: site atom `r1` (wrapped), bond `b = r2 - r1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dumbbells {
    pub r1: Vec<V3>,
    pub image: Vec<[i64; 3]>,
    pub b: Vec<V3>,
    pub v1: Vec<V3>,
    pub v2: Vec<V3>,
    pub length: f64,
}

impl Dumbbells {
    /// The dumbbells of rotors with site offset `a` (`l = 2a`, `I = a^2`).
    pub fn from_molecules(m: &Molecules, a: f64) -> Dumbbells {
        assert!(
            (m.inertia - a * a).abs() <= 1e-12 * m.inertia,
            "a dumbbell of two M/2 atoms needs I = a^2 (I = {}, a = {a})",
            m.inertia
        );
        let n = m.n();
        let mut d = Dumbbells {
            r1: Vec::with_capacity(n),
            image: m.image.clone(),
            b: Vec::with_capacity(n),
            v1: Vec::with_capacity(n),
            v2: Vec::with_capacity(n),
            length: 2.0 * a,
        };
        for i in 0..n {
            let (x, u, v, w) = (m.x[i], m.u[i], m.v[i], m.w[i]);
            d.r1.push(axpy(x, -a, u));
            d.b.push(scale(u, 2.0 * a));
            // velocity of a point at X + c is V + w x c
            d.v1.push(add(v, cross(w, scale(u, -a))));
            d.v2.push(add(v, cross(w, scale(u, a))));
        }
        d
    }

    /// Write the rigid-rotor view into `m` (positions wrapped there).
    pub fn to_molecules(&self, m: &mut Molecules) {
        let a = 0.5 * self.length;
        for i in 0..self.r1.len() {
            let u = scale(self.b[i], 1.0 / norm(self.b[i]));
            let mut x = axpy(self.r1[i], a, u);
            let shift = m.space.wrap(&mut x);
            m.x[i] = x;
            m.image[i] = std::array::from_fn(|k| self.image[i][k] + shift[k]);
            m.u[i] = u;
            m.v[i] = scale(add(self.v1[i], self.v2[i]), 0.5);
            // w = u x (v2 - v1) / l for a rigid rotation (w perpendicular to u)
            m.w[i] = scale(cross(u, sub(self.v2[i], self.v1[i])), 1.0 / self.length);
        }
    }
}

/// Everything a run integrates.
#[derive(Debug, Clone)]
pub struct Engine {
    pub mol: Molecules,
    pub ff: ForceField,
    pub integrator: Integrator,
    pub list: VerletList,
    pub forces: Forces,
    pub dumbbells: Option<Dumbbells>,
    sites: Vec<V3>,
    /// `true` when `mol` lags behind `dumbbells`.
    stale: bool,
    pub time: f64,
    pub steps: u64,
}

/// Instantaneous observables (centre-of-mass frame).
#[derive(Debug, Clone, Copy, Default)]
pub struct Observables {
    pub potential: f64,
    pub kin_trans: f64,
    pub kin_rot: f64,
    /// `P V` (row-major, not symmetric in general).
    pub pv: [f64; 9],
    /// The energy current `J` (times volume).
    pub heat: V3,
}

impl Engine {
    pub fn new(mol: Molecules, ff: ForceField, integrator: Integrator, skin: f64) -> Engine {
        let n = mol.n();
        let dumbbells = match integrator {
            Integrator::Rotor => None,
            _ => Some(Dumbbells::from_molecules(&mol, ff.offset)),
        };
        let mut e = Engine {
            mol,
            ff,
            integrator,
            list: VerletList::new(skin),
            forces: Forces::new(n),
            dumbbells,
            sites: Vec::with_capacity(n),
            stale: false,
            time: 0.0,
            steps: 0,
        };
        e.update_sites();
        e.list.build(&e.mol.space, &e.sites, e.ff.model.params.r_cut);
        e.compute::<false>();
        e
    }

    fn update_sites(&mut self) {
        match &self.dumbbells {
            None => self.ff.sites(&self.mol.x, &self.mol.u, &mut self.sites),
            Some(d) => {
                self.sites.clear();
                self.sites.extend_from_slice(&d.r1);
            }
        }
    }

    /// The patch vectors the force field sees.
    fn axes(&self) -> Vec<V3> {
        match &self.dumbbells {
            None => self.mol.u.clone(),
            Some(d) => d.b.iter().map(|b| scale(*b, 1.0 / norm(*b))).collect(),
        }
    }

    /// Positions changed: rebuild the list if needed, then the forces.
    pub fn compute<const OBS: bool>(&mut self) {
        self.update_sites();
        if self.list.stale(&self.mol.space, &self.sites) {
            self.list.build(&self.mol.space, &self.sites, self.ff.model.params.r_cut);
        }
        if self.dumbbells.is_none() {
            self.ff
                .compute::<OBS>(&self.mol.space, &self.sites, &self.mol.u, &self.list, &mut self.forces);
        } else {
            let u = self.axes();
            self.ff.compute::<OBS>(&self.mol.space, &self.sites, &u, &self.list, &mut self.forces);
        }
    }

    /// The molecular view, brought up to date.
    pub fn molecules(&mut self) -> &Molecules {
        if self.stale {
            if let Some(d) = &self.dumbbells {
                d.to_molecules(&mut self.mol);
            }
            self.stale = false;
        }
        &self.mol
    }

    // ------------------------------------------------------------------
    // Rigid rotor
    // ------------------------------------------------------------------

    fn rotor_kick(&mut self, h: f64) {
        let a = self.ff.offset;
        let hi = h / self.mol.inertia;
        let m = &mut self.mol;
        for i in 0..m.x.len() {
            let f = self.forces.f[i];
            m.v[i] = axpy(m.v[i], h, f);
            // tau = -u x (dU/du + a F)
            let tau = cross(axpy(self.forces.grad_n[i], a, f), m.u[i]);
            m.w[i] = axpy(m.w[i], hi, tau);
        }
    }

    fn rotor_move(&mut self, dt: f64) {
        let m = &mut self.mol;
        for i in 0..m.x.len() {
            let mut x = axpy(m.x[i], dt, m.v[i]);
            let shift = m.space.wrap(&mut x);
            m.x[i] = x;
            for k in 0..3 {
                m.image[i][k] += shift[k];
            }
            let u = rotate(m.u[i], m.w[i], dt);
            let u = scale(u, 1.0 / norm(u));
            m.u[i] = u;
            m.w[i] = perp(m.w[i], u);
        }
    }

    // ------------------------------------------------------------------
    // Dumbbell (RATTLE / LINCS); equal atom masses M/2 = 1/2
    // ------------------------------------------------------------------

    fn atom_forces(&self, i: usize) -> (V3, V3) {
        let d = self.dumbbells.as_ref().expect("dumbbell state");
        let l = d.length;
        let n = scale(d.b[i], 1.0 / norm(d.b[i]));
        // n = b/|b|: dU/dr2 = (I - n n) G / l, dU/dr1 = -dU/ds - (I - n n) G / l
        let gp = scale(perp(self.forces.grad_n[i], n), 1.0 / l);
        (add(self.forces.f[i], gp), scale(gp, -1.0))
    }

    fn dumbbell_kick(&mut self, h: f64) {
        // a = F / (M/2) = 2 F
        for i in 0..self.mol.n() {
            let (f1, f2) = self.atom_forces(i);
            let d = self.dumbbells.as_mut().expect("dumbbell state");
            d.v1[i] = axpy(d.v1[i], 2.0 * h, f1);
            d.v2[i] = axpy(d.v2[i], 2.0 * h, f2);
        }
    }

    /// Remove the relative velocity along the bond (RATTLE velocity stage;
    /// also the velocity constraint of LINCS).
    fn dumbbell_velocity_constraint(&mut self) {
        let d = self.dumbbells.as_mut().expect("dumbbell state");
        let l2 = d.length * d.length;
        for i in 0..d.b.len() {
            let k = dot(sub(d.v2[i], d.v1[i]), d.b[i]) / l2;
            d.v1[i] = axpy(d.v1[i], 0.5 * k, d.b[i]);
            d.v2[i] = axpy(d.v2[i], -0.5 * k, d.b[i]);
        }
    }

    fn dumbbell_move(&mut self, dt: f64) {
        let space = self.mol.space;
        let lincs = match self.integrator {
            Integrator::Lincs(it) => Some(it),
            _ => None,
        };
        let d = self.dumbbells.as_mut().expect("dumbbell state");
        let l = d.length;
        let l2 = l * l;
        for i in 0..d.b.len() {
            let b0 = d.b[i];
            let mut r1 = axpy(d.r1[i], dt, d.v1[i]);
            let mut b = axpy(b0, dt, sub(d.v2[i], d.v1[i]));
            // Change of the bond by the constraint, split equally: atom 1
            // moves by -db/2, atom 2 by +db/2.
            let db = match lincs {
                None => {
                    // RATTLE: b + g b0 has length l; the root near g = 0.
                    let bb0 = dot(b, b0);
                    let disc = bb0 * bb0 - l2 * (norm2(b) - l2);
                    let g = (-bb0 + disc.max(0.0).sqrt()) / l2;
                    scale(b0, g)
                }
                Some(iters) => {
                    // LINCS along the old direction n0, then the correction
                    // for rotational lengthening, p = sqrt(2 l^2 - |b|^2).
                    let n0 = scale(b0, 1.0 / l);
                    let mut db = scale(n0, -(dot(n0, b) - l));
                    for _ in 0..iters {
                        let bc = add(b, db);
                        let p = (2.0 * l2 - norm2(bc)).max(0.0).sqrt();
                        db = axpy(db, -(dot(n0, bc) - p), n0);
                    }
                    db
                }
            };
            b = add(b, db);
            r1 = axpy(r1, -0.5, db);
            d.v1[i] = axpy(d.v1[i], -0.5 / dt, db);
            d.v2[i] = axpy(d.v2[i], 0.5 / dt, db);
            let shift = space.wrap(&mut r1);
            d.r1[i] = r1;
            d.b[i] = b;
            for k in 0..3 {
                d.image[i][k] += shift[k];
            }
        }
    }

    /// Largest `| |b| - l | / l` of the dumbbells (0 for rotors).
    pub fn bond_error(&self) -> f64 {
        self.dumbbells.as_ref().map_or(0.0, |d| {
            d.b.iter().map(|b| (norm(*b) / d.length - 1.0).abs()).fold(0.0, f64::max)
        })
    }

    // ------------------------------------------------------------------
    // Steps
    // ------------------------------------------------------------------

    /// One NVE step. With `OBS` the final force pass also fills the
    /// observed per-molecule tensors (for [`Engine::observables`]).
    pub fn step<const OBS: bool>(&mut self, dt: f64) {
        let h = 0.5 * dt;
        if self.dumbbells.is_none() {
            self.rotor_kick(h);
            self.rotor_move(dt);
            self.compute::<OBS>();
            self.rotor_kick(h);
        } else {
            self.dumbbell_kick(h);
            self.dumbbell_move(dt);
            self.compute::<OBS>();
            self.dumbbell_kick(h);
            self.dumbbell_velocity_constraint();
            self.stale = true;
        }
        self.time += dt;
        self.steps += 1;
    }

    /// Total energy.
    pub fn total_energy(&mut self) -> f64 {
        let u = self.forces.energy;
        let m = self.molecules();
        u + m.kinetic_translational() + m.kinetic_rotational()
    }

    /// The observables of the current state; the last force pass must have
    /// been observed (`step::<true>` or `compute::<true>`).
    pub fn observables(&mut self) -> Observables {
        let a = self.ff.offset;
        self.molecules();
        let (m, f) = (&self.mol, &self.forces);
        let mut o = Observables {
            potential: f.energy,
            kin_trans: m.kinetic_translational(),
            kin_rot: m.kinetic_rotational(),
            ..Observables::default()
        };
        let mut pv = f.virial();
        for i in 0..m.n() {
            let (v, w) = (m.v[i], m.w[i]);
            for r in 0..3 {
                for c in 0..3 {
                    pv[3 * r + c] += v[r] * v[c];
                }
            }
            let e = 0.5 * norm2(v) + 0.5 * m.inertia * norm2(w) + f.phi[i];
            // site velocity: V + w x (s - X), s - X = -a u
            let sdot = add(v, cross(w, scale(m.u[i], -a)));
            for r in 0..3 {
                o.heat[r] += e * v[r];
                for c in 0..3 {
                    o.heat[r] += f.m[i][3 * r + c] * sdot[c] + f.r[i][3 * r + c] * w[c];
                }
            }
        }
        o.pv = pv;
        o
    }

    // ------------------------------------------------------------------
    // Thermostats (rotor state; the dumbbell velocities follow)
    // ------------------------------------------------------------------

    /// Bussi-Donadio-Parrinello stochastic velocity rescaling over `dt`
    /// with coupling time `tau` (`tau = 0`: canonical resampling of the
    /// kinetic energy), on `5N - 3` degrees of freedom.
    pub fn csvr<R: Rng + ?Sized>(&mut self, t: f64, dt: f64, tau: f64, rng: &mut R) {
        self.molecules();
        let nf = self.mol.dof();
        let kin = self.mol.kinetic_translational() + self.mol.kinetic_rotational();
        let alpha = csvr_factor(kin, nf, t, dt, tau, rng);
        for v in &mut self.mol.v {
            *v = scale(*v, alpha);
        }
        for w in &mut self.mol.w {
            *w = scale(*w, alpha);
        }
        if let Some(d) = &mut self.dumbbells {
            for v in d.v1.iter_mut().chain(d.v2.iter_mut()) {
                *v = scale(*v, alpha);
            }
        }
    }

    /// Kinetic energy of the molecules `ids` relative to their mean
    /// velocity (translation plus rotation).
    pub fn peculiar_kinetic(&mut self, ids: &[usize]) -> f64 {
        let m = self.molecules();
        if ids.is_empty() {
            return 0.0;
        }
        let vg = scale(ids.iter().fold([0.0; 3], |a, &i| add(a, m.v[i])), 1.0 / ids.len() as f64);
        ids.iter().map(|&i| 0.5 * norm2(sub(m.v[i], vg)) + 0.5 * m.inertia * norm2(m.w[i])).sum()
    }

    /// Add the energy `dq` (negative: remove) to the molecules `ids` by
    /// scaling their velocities relative to their mean velocity, and their
    /// angular velocities, by one factor. Momentum is unchanged, `w` stays
    /// perpendicular to `u`; for dumbbells both atom velocities are scaled
    /// about the same mean, which is the same rigid-body change.
    ///
    /// # Panics
    /// If the kinetic energy would become negative.
    pub fn heat_exchange(&mut self, ids: &[usize], dq: f64) {
        let k = self.peculiar_kinetic(ids);
        assert!(k + dq > 0.0, "heat exchange would remove more than the kinetic energy");
        let alpha = (1.0 + dq / k).sqrt();
        let m = &mut self.mol;
        let vg = scale(ids.iter().fold([0.0; 3], |a, &i| add(a, m.v[i])), 1.0 / ids.len() as f64);
        let rescale = |v: V3| add(vg, scale(sub(v, vg), alpha));
        for &i in ids {
            m.v[i] = rescale(m.v[i]);
            m.w[i] = scale(m.w[i], alpha);
        }
        if let Some(d) = &mut self.dumbbells {
            for &i in ids {
                d.v1[i] = rescale(d.v1[i]);
                d.v2[i] = rescale(d.v2[i]);
            }
        }
    }

    /// One BAOAB Langevin step of the rigid rotors (preparation only):
    /// friction `gamma` on `V` and `w`, rotational noise perpendicular to
    /// `u`, translational noise of zero sum (zero total momentum).
    ///
    /// # Panics
    /// For the dumbbell integrators (prepare with the rotor, then convert).
    pub fn step_langevin<R: Rng + ?Sized>(&mut self, dt: f64, t: f64, gamma: f64, rng: &mut R) {
        assert!(self.dumbbells.is_none(), "Langevin preparation uses the rotor integrator");
        let h = 0.5 * dt;
        let c = (-gamma * dt).exp();
        let sv = (t * (1.0 - c * c)).sqrt();
        let sw = sv / self.mol.inertia.sqrt();
        self.rotor_kick(h);
        self.rotor_move(h);
        let n = self.mol.n();
        let mut z: Vec<V3> = (0..n)
            .map(|_| std::array::from_fn(|_| StandardNormal.sample(rng)))
            .collect();
        let mean = scale(z.iter().fold([0.0; 3], |a, x| add(a, *x)), 1.0 / n as f64);
        for (v, z) in self.mol.v.iter_mut().zip(&mut z) {
            *v = axpy(scale(*v, c), sv, sub(*z, mean));
        }
        for (w, u) in self.mol.w.iter_mut().zip(&self.mol.u) {
            let zr: V3 = std::array::from_fn(|_| StandardNormal.sample(rng));
            *w = axpy(scale(*w, c), sw, perp(zr, *u));
        }
        self.rotor_move(h);
        self.compute::<false>();
        self.rotor_kick(h);
        self.time += dt;
        self.steps += 1;
    }
}

/// The CSVR rescaling factor (Bussi, Donadio and Parrinello 2007, eq. A7):
/// exact solution of the kinetic-energy SDE over `dt`.
pub fn csvr_factor<R: Rng + ?Sized>(kin: f64, nf: usize, t: f64, dt: f64, tau: f64, rng: &mut R) -> f64 {
    let kbar = 0.5 * nf as f64 * t;
    let c = if tau > 0.0 { (-dt / tau).exp() } else { 0.0 };
    let r1: f64 = StandardNormal.sample(rng);
    let rest = if nf > 1 {
        ChiSquared::new((nf - 1) as f64).expect("chi-squared").sample(rng)
    } else {
        0.0
    };
    let f = kbar / (nf as f64 * kin);
    let a2 = c + (1.0 - c) * f * (r1 * r1 + rest) + 2.0 * r1 * (c * (1.0 - c) * f).sqrt();
    let sgn = if r1 + (c / ((1.0 - c) * f)).sqrt() < 0.0 { -1.0 } else { 1.0 };
    sgn * a2.max(0.0).sqrt()
}
