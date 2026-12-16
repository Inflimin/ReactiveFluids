//! Chemical state: which molecules are bonded, and the reaction events.
//!
//! Three dimer definitions are tracked side by side:
//!
//! * **geometric** (Vlugt's Monte Carlo): site distance `r < r_geom`
//!   (0.8, just inside the PMF barrier at 0.836), orientation ignored. It
//!   defines the equilibrium constant `K = V <N_D> / <N_M>^2`. Instantaneous.
//! * **core**: site distance `r < r_core` (0.70) with both patches
//!   aligned (`g_i g_j > 0`): the pair is in the inner well. Counted as
//!   *core entries* only, which include short collision complexes.
//! * **bound** (committed, with hysteresis): a free pair becomes bound
//!   when it is in the core *and* its radial energy
//!   `E = mu/2 (v_rel . r_hat)^2 + U_pair` (relative site velocity,
//!   `mu = 1/2`) lies below the aligned barrier top `u_h`, so it cannot
//!   leave without exchanging energy with rotation or a third body. It
//!   stays bound until the site distance exceeds `r_free` (1.0, in the
//!   outer well). Association and dissociation events are the transitions
//!   of this definition; their rates are the phenomenological rate
//!   constants, free of barrier recrossings and short complexes.
//!
//! Each molecule has at most one partner (no trimers: the patch cone of
//! 30 degrees excludes them geometrically; a second candidate is counted
//! in `conflicts` and ignored).

use crate::engine::Molecules;
use crate::forces::ShortPair;
use crate::potential::TWO_SIXTH;
use crate::vec3::{add, cross, dot, scale, sub};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub struct KineticsConfig {
    #[serde(default = "r_geom")]
    pub r_geom: f64,
    #[serde(default = "r_core")]
    pub r_core: f64,
    #[serde(default = "r_free")]
    pub r_free: f64,
}

fn r_geom() -> f64 {
    0.8
}
fn r_core() -> f64 {
    0.7
}
fn r_free() -> f64 {
    1.0
}

impl KineticsConfig {
    /// Check the ordering `0 < r_core < r_geom <= r_free < r0 = 2^(1/6)`.
    ///
    /// The upper bound is required, not cosmetic: the force pass lists only
    /// pairs with `r < r0` in [`crate::forces::Forces::short`], and
    /// [`Kinetics::update`] treats a bound pair missing from that list as
    /// dissociated. With `r_free >= r0` bonds would silently break at `r0`
    /// instead of `r_free`, shortening every lifetime.
    pub fn check(&self) -> Result<(), String> {
        let KineticsConfig { r_geom, r_core, r_free } = *self;
        let ordered = 0.0 < r_core && r_core < r_geom && r_geom <= r_free && r_free < TWO_SIXTH;
        if ordered {
            Ok(())
        } else {
            Err(format!(
                "Kinetics: need 0 < RCore < RGeom <= RFree < 2^(1/6) = {TWO_SIXTH:.6} (pairs beyond \
                 2^(1/6) are not tracked); got RCore = {r_core}, RGeom = {r_geom}, RFree = {r_free}"
            ))
        }
    }
}

impl Default for KineticsConfig {
    fn default() -> Self {
        KineticsConfig { r_geom: r_geom(), r_core: r_core(), r_free: r_free() }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Event {
    pub t: f64,
    /// +1 association, -1 dissociation.
    pub kind: i8,
    pub i: u32,
    pub j: u32,
    /// Radial pair energy `E` at the event (association); always 0 for
    /// dissociations (the pair energy is not recorded when a bond breaks).
    pub energy: f64,
    /// Time the bond existed (dissociation), 0 for associations.
    pub lifetime: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Kinetics {
    pub cfg: KineticsConfig,
    /// Bound partner of each molecule (-1: free).
    pub partner: Vec<i32>,
    /// Time each current bond formed.
    pub formed: Vec<f64>,
    /// Geometric dimer partner at the last update (-1: none).
    pub geom_partner: Vec<i32>,
    pub core_entries: u64,
    pub associations: u64,
    pub dissociations: u64,
    pub conflicts: u64,
    /// Events not yet written out.
    pub pending: Vec<Event>,
    in_core: Vec<i32>,
    stamp: Vec<u64>,
    updates: u64,
}

impl Kinetics {
    pub fn new(n: usize, cfg: KineticsConfig) -> Kinetics {
        Kinetics {
            cfg,
            partner: vec![-1; n],
            formed: vec![0.0; n],
            geom_partner: vec![-1; n],
            core_entries: 0,
            associations: 0,
            dissociations: 0,
            conflicts: 0,
            pending: Vec::new(),
            in_core: vec![-1; n],
            stamp: vec![0; n],
            updates: 0,
        }
    }

    /// Number of bound (committed) dimers.
    pub fn bound(&self) -> usize {
        self.partner.iter().filter(|&&p| p >= 0).count() / 2
    }

    /// Number of geometric dimers at the last update.
    pub fn geometric(&self) -> usize {
        self.geom_partner.iter().filter(|&&p| p >= 0).count() / 2
    }

    /// Mark the bonds of the initial configuration as bound without events
    /// (core pairs whatever their energy; call once after preparation).
    pub fn prime(&mut self, short: &[ShortPair], t: f64) {
        for p in short {
            let (i, j) = (p.i as usize, p.j as usize);
            if p.r2 < self.cfg.r_core * self.cfg.r_core && p.gg > 0.0 && self.partner[i] < 0 && self.partner[j] < 0 {
                self.partner[i] = j as i32;
                self.partner[j] = i as i32;
                self.formed[i] = t;
                self.formed[j] = t;
            }
        }
    }

    /// Update the chemical state from the short pairs of the last force
    /// pass and the molecules' velocities, at time `t`.
    pub fn update(&mut self, short: &[ShortPair], mol: &Molecules, offset: f64, u_h: f64, t: f64) {
        self.updates += 1;
        let stamp = self.updates;
        let (rg2, rc2, rf2) = (
            self.cfg.r_geom * self.cfg.r_geom,
            self.cfg.r_core * self.cfg.r_core,
            self.cfg.r_free * self.cfg.r_free,
        );
        self.geom_partner.iter_mut().for_each(|p| *p = -1);
        let mut core_now: Vec<(usize, usize)> = Vec::new();
        for p in short {
            let (i, j) = (p.i as usize, p.j as usize);
            if p.r2 < rg2 {
                self.geom_partner[i] = j as i32;
                self.geom_partner[j] = i as i32;
            }
            // A bound pair still within r_free: keep it.
            if self.partner[i] == j as i32 && p.r2 <= rf2 {
                self.stamp[i] = stamp;
                self.stamp[j] = stamp;
                continue;
            }
            if p.r2 < rc2 && p.gg > 0.0 {
                core_now.push((i, j));
                if self.in_core[i] != j as i32 {
                    self.core_entries += 1;
                }
                if self.partner[i] < 0 && self.partner[j] < 0 {
                    // radial energy of the pair (site velocities)
                    let si = add(mol.v[i], cross(mol.w[i], scale(mol.u[i], -offset)));
                    let sj = add(mol.v[j], cross(mol.w[j], scale(mol.u[j], -offset)));
                    let vr = dot(sub(sj, si), p.d) / p.r2.sqrt();
                    let e = 0.25 * vr * vr + p.energy;
                    if e < u_h {
                        self.partner[i] = j as i32;
                        self.partner[j] = i as i32;
                        self.formed[i] = t;
                        self.formed[j] = t;
                        self.stamp[i] = stamp;
                        self.stamp[j] = stamp;
                        self.associations += 1;
                        self.pending.push(Event { t, kind: 1, i: i as u32, j: j as u32, energy: e, lifetime: 0.0 });
                    }
                } else if self.partner[i] != j as i32 {
                    self.conflicts += 1;
                }
            }
        }
        // Bound pairs not confirmed above have r > r_free: dissociated.
        for i in 0..self.partner.len() {
            let j = self.partner[i];
            if j > i as i32 && self.stamp[i] != stamp {
                let j = j as usize;
                self.pending.push(Event {
                    t,
                    kind: -1,
                    i: i as u32,
                    j: j as u32,
                    energy: 0.0,
                    lifetime: t - self.formed[i],
                });
                self.dissociations += 1;
                self.partner[i] = -1;
                self.partner[j] = -1;
            }
        }
        self.in_core.iter_mut().for_each(|p| *p = -1);
        for (i, j) in core_now {
            self.in_core[i] = j as i32;
            self.in_core[j] = i as i32;
        }
    }

    /// Bonds still alive at time `t` (for censored lifetime statistics):
    /// `(i, j, age)`.
    pub fn censored(&self, t: f64) -> Vec<(u32, u32, f64)> {
        (0..self.partner.len())
            .filter(|&i| self.partner[i] > i as i32)
            .map(|i| (i as u32, self.partner[i] as u32, t - self.formed[i]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    //! The state machine on hand-built short-pair lists: no force pass, so
    //! every branch of [`Kinetics::update`] is reached deliberately.

    use super::*;
    use crate::space::Space;
    use crate::vec3::V3;

    /// Barrier top of the B7 member (only its sign and size matter here).
    const U_H: f64 = -0.09;
    /// Site offset `a` of Vlugt's dumbbell.
    const A: f64 = 0.5;

    /// `n` molecules at rest with axes along `z` (positions are not read
    /// by `update`: the pair geometry comes from the `ShortPair`s).
    fn molecules(n: usize) -> Molecules {
        let s: Vec<V3> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
        let u = vec![[0.0, 0.0, 1.0]; n];
        Molecules::from_sites(Space::cube(10.0), &s, &u, vec![[0.0; 3]; n], vec![[0.0; 3]; n], A * A, A)
    }

    /// A pair at site distance `r` along `x`, patch product `gg`, energy `u`.
    fn pair(i: u32, j: u32, r: f64, gg: f64, u: f64) -> ShortPair {
        ShortPair { i, j, d: [r, 0.0, 0.0], r2: r * r, gg, energy: u }
    }

    /// Partners are mutual: `partner[partner[i]] == i` for every bound `i`.
    fn assert_symmetric(k: &Kinetics) {
        for (i, &p) in k.partner.iter().enumerate() {
            if p >= 0 {
                assert_eq!(k.partner[p as usize], i as i32, "partner of {p} is not {i}");
            }
        }
    }

    fn kinetics(n: usize) -> Kinetics {
        Kinetics::new(n, KineticsConfig::default())
    }

    #[test]
    fn a_core_pair_below_the_barrier_associates_once_with_its_radial_energy() {
        let mut k = kinetics(4);
        let mut mol = molecules(4);
        // Relative site velocity 2 along the pair axis: E = mu/2 vr^2 + U
        // = 0.25 * 4 - 5 = -4 < u_h. Rotation about the axis z moves the
        // sites (s - X = -a u along z) not at all, so only V counts.
        mol.v[1] = [2.0, 0.0, 0.0];
        mol.w[0] = [0.0, 0.0, 3.0];
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 1.5);
        assert_eq!(k.pending.len(), 1);
        let ev = k.pending[0];
        assert_eq!((ev.kind, ev.i, ev.j, ev.t, ev.lifetime), (1, 0, 1, 1.5, 0.0));
        assert!((ev.energy - (-4.0)).abs() < 1e-14, "E = {}", ev.energy);
        assert_eq!((k.partner[0], k.partner[1], k.partner[2]), (1, 0, -1));
        assert_eq!((k.formed[0], k.formed[1]), (1.5, 1.5));
        assert_eq!((k.associations, k.core_entries, k.dissociations, k.conflicts), (1, 1, 0, 0));
        assert_eq!(k.bound(), 1);
        assert_symmetric(&k);
        // Staying in the core: no new event, no new core entry.
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 1.6);
        assert_eq!((k.pending.len(), k.associations, k.core_entries), (1, 1, 1));
    }

    #[test]
    fn the_rotation_of_the_offset_sites_enters_the_radial_energy() {
        let mut k = kinetics(2);
        let mut mol = molecules(2);
        // w = (0, 1, 0) about the centre of mass, site at -a u = (0, 0, -a):
        // site velocity w x (-a u) = (-a, 0, 0) for molecule 0, so the
        // relative velocity along +x is +a and E = 0.25 a^2 + U.
        mol.w[0] = [0.0, 1.0, 0.0];
        k.update(&[pair(0, 1, 0.6, 1.0, -1.0)], &mol, A, U_H, 0.0);
        assert!((k.pending[0].energy - (0.25 * A * A - 1.0)).abs() < 1e-15);
    }

    #[test]
    fn a_core_pair_above_the_barrier_only_counts_a_core_entry() {
        let mut k = kinetics(2);
        let mut mol = molecules(2);
        // E = 0.25 * 9 - 2 = 0.25 > u_h: a collision complex.
        mol.v[1] = [3.0, 0.0, 0.0];
        let p = pair(0, 1, 0.65, 0.5, -2.0);
        k.update(&[p], &mol, A, U_H, 0.0);
        assert_eq!((k.core_entries, k.associations, k.bound()), (1, 0, 0));
        assert!(k.pending.is_empty());
        // Still in the core: the same entry.
        k.update(&[p], &mol, A, U_H, 0.1);
        assert_eq!(k.core_entries, 1);
        // Out (r_core < r < r_geom: a geometric dimer, not core) and back in:
        // a second entry.
        k.update(&[pair(0, 1, 0.75, 0.5, -2.0)], &mol, A, U_H, 0.2);
        assert_eq!((k.core_entries, k.geometric()), (1, 1));
        k.update(&[p], &mol, A, U_H, 0.3);
        assert_eq!((k.core_entries, k.associations), (2, 0));
        // Misaligned patches (gg = 0) are never core, however close.
        let mut k = kinetics(2);
        k.update(&[pair(0, 1, 0.6, 0.0, -2.0)], &molecules(2), A, U_H, 0.0);
        assert_eq!((k.core_entries, k.associations, k.geometric()), (0, 0, 1));
    }

    #[test]
    fn a_bound_pair_stays_bound_out_to_r_free() {
        let mut k = kinetics(2);
        let mol = molecules(2);
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 0.0);
        assert_eq!(k.bound(), 1);
        // Beyond r_core and r_geom, misaligned, energy above the barrier:
        // the hysteresis keeps the bond up to and including r_free.
        for (t, r) in [(0.1, 0.75), (0.2, 0.9), (0.3, 1.0)] {
            k.update(&[pair(0, 1, r, 0.0, 1.0)], &mol, A, U_H, t);
            assert_eq!((k.bound(), k.dissociations), (1, 0), "r = {r}");
        }
        assert_eq!(k.pending.len(), 1, "only the association event");
        assert_eq!(k.geometric(), 0);
    }

    #[test]
    fn a_bound_pair_beyond_r_free_or_out_of_the_list_dissociates_once() {
        for leave in [vec![pair(0, 1, 1.05, 0.0, -0.9)], vec![]] {
            let mut k = kinetics(3);
            let mol = molecules(3);
            k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 2.0);
            k.update(&[pair(0, 1, 0.9, 1.0, -1.0)], &mol, A, U_H, 2.25);
            k.update(&leave, &mol, A, U_H, 2.5);
            assert_eq!(k.pending.len(), 2);
            let ev = k.pending[1];
            assert_eq!((ev.kind, ev.i, ev.j, ev.t, ev.energy), (-1, 0, 1, 2.5, 0.0));
            assert!((ev.lifetime - 0.5).abs() < 1e-15, "lifetime {}", ev.lifetime);
            assert_eq!((k.partner[0], k.partner[1], k.bound(), k.dissociations), (-1, -1, 0, 1));
            // Nothing more happens while the pair stays apart.
            k.update(&leave, &mol, A, U_H, 2.75);
            assert_eq!((k.pending.len(), k.dissociations), (2, 1));
        }
    }

    #[test]
    fn a_third_candidate_is_a_conflict_and_does_not_rebind() {
        let mut k = kinetics(3);
        let mol = molecules(3);
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 0.0);
        // Molecule 2 reaches the core of 0 (or of 1) below the barrier.
        for third in [pair(0, 2, 0.62, 1.0, -4.0), pair(2, 1, 0.62, 1.0, -4.0)] {
            let before = k.conflicts;
            k.update(&[pair(0, 1, 0.6, 1.0, -5.0), third], &mol, A, U_H, 0.1);
            assert_eq!(k.conflicts, before + 1);
            assert_eq!((k.partner[0], k.partner[1], k.partner[2]), (1, 0, -1));
            assert_eq!((k.associations, k.bound()), (1, 1));
            assert_symmetric(&k);
        }
        // The own partner in the core again is not a conflict.
        let c = k.conflicts;
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 0.2);
        assert_eq!(k.conflicts, c);
    }

    #[test]
    fn a_bond_that_breaks_in_an_update_cannot_rebind_in_the_same_update() {
        // Existing behaviour, documented: candidates are tested before the
        // dissociation sweep, so molecule 0, whose bond to 1 breaks now, is
        // still taken and its new core pair with 2 counts as a conflict.
        // It can associate with 2 at the next update.
        let mut k = kinetics(3);
        let mol = molecules(3);
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 0.0);
        let new = pair(0, 2, 0.6, 1.0, -5.0);
        k.update(&[new], &mol, A, U_H, 0.1);
        assert_eq!((k.dissociations, k.conflicts, k.associations, k.bound()), (1, 1, 1, 0));
        k.update(&[new], &mol, A, U_H, 0.2);
        assert_eq!((k.associations, k.partner[0], k.partner[2]), (2, 2, 0));
        assert_symmetric(&k);
    }

    #[test]
    fn prime_binds_aligned_core_pairs_without_events() {
        let mut k = kinetics(8);
        let short = [
            pair(0, 1, 0.6, 1.0, 3.0),  // in the core, energy above u_h: bound
            pair(1, 2, 0.6, 1.0, -5.0), // 1 is taken: not bound
            pair(3, 4, 0.6, 0.0, -5.0), // misaligned: not bound
            pair(5, 6, 0.75, 1.0, -5.0), // outside the core: not bound
            pair(7, 2, 0.69, 0.3, -5.0), // bound
        ];
        k.prime(&short, 4.0);
        assert_eq!(&k.partner, &[1, 0, 7, -1, -1, -1, -1, 2]);
        assert_eq!((k.formed[0], k.formed[7], k.formed[3]), (4.0, 4.0, 0.0));
        assert!(k.pending.is_empty());
        assert_eq!((k.associations, k.core_entries, k.conflicts), (0, 0, 0));
        assert_eq!(k.bound(), 2);
        assert_symmetric(&k);
        // A primed bond has its age from the priming time.
        let mut ages = k.censored(5.0);
        ages.sort_by_key(|&(i, _, _)| i);
        assert_eq!(ages, vec![(0, 1, 1.0), (2, 7, 1.0)]);
    }

    #[test]
    fn counts_and_censored_lifetimes() {
        let mut k = kinetics(6);
        let mol = molecules(6);
        k.update(&[pair(0, 1, 0.6, 1.0, -5.0)], &mol, A, U_H, 1.0);
        k.update(
            &[
                pair(0, 1, 0.95, 0.0, -1.0), // bound, not geometric
                pair(2, 3, 0.6, 1.0, -5.0),  // new bond, geometric
                pair(4, 5, 0.79, 0.0, 0.5),  // geometric only
            ],
            &mol,
            A,
            U_H,
            3.0,
        );
        assert_eq!((k.bound(), k.geometric()), (2, 2));
        assert_eq!((k.geom_partner[4], k.geom_partner[5], k.geom_partner[0]), (5, 4, -1));
        // censored: one entry per bond, i < j, age t - formed.
        assert_eq!(k.censored(4.0), vec![(0, 1, 3.0), (2, 3, 1.0)]);
        k.update(&[], &mol, A, U_H, 5.0);
        assert_eq!((k.bound(), k.geometric(), k.dissociations), (0, 0, 2));
        assert!(k.censored(5.0).is_empty());
    }

    #[test]
    fn the_config_is_checked() {
        assert!(KineticsConfig::default().check().is_ok());
        let ok = KineticsConfig { r_geom: 0.8, r_core: 0.7, r_free: 0.8 };
        assert!(ok.check().is_ok(), "r_free = r_geom is allowed");
        for (r_core, r_geom, r_free) in [
            (0.7, 0.8, 1.2),       // beyond r0: lifetimes cut at r0
            (0.7, 0.8, TWO_SIXTH), // r0 itself is not listed either
            (0.85, 0.8, 1.0),      // core outside the geometric dimer
            (0.7, 1.05, 1.0),      // r_free inside r_geom
            (0.0, 0.8, 1.0),
            (f64::NAN, 0.8, 1.0),
        ] {
            let cfg = KineticsConfig { r_geom, r_core, r_free };
            let err = cfg.check().expect_err("invalid config accepted");
            assert!(err.contains("RFree") && err.contains("2^(1/6)"), "{err}");
        }
    }
}
