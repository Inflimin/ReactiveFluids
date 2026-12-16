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
    /// Radial pair energy at the event (association) or the pair energy
    /// at the last update before leaving (dissociation).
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
