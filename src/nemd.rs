//! Heat-exchange NEMD (HEX) and slab profiles along `z`.
//!
//! The box is cut into `slabs` equal slabs along `z`. Slab 0 is the cold
//! exchange slab, slab `slabs/2` the hot one; the periodic box holds two
//! mirror-image halves, each carrying the heat flux `flux` from the hot to
//! the cold slab. Every `period` steps the energy
//! `dQ = 2 flux A dt period` (`A` the box cross-section; two faces per
//! slab) is added to the molecules in the hot slab and removed from those in
//! the cold slab by [`Engine::heat_exchange`]: a common scaling of the
//! peculiar velocities and angular velocities. Momentum is conserved exactly
//! and the slab energy changes by exactly `dQ` (test below). An exchange
//! is skipped (nothing added, nothing removed) when a slab holds fewer than
//! two molecules or the cold slab too little peculiar kinetic energy; the
//! energy actually added is accumulated in [`Profiles::exchanged`] and
//! written with every profile row, and `tools/hex.py` takes the flux from
//! it. The eHEX correction of Wirnsberger et al. (2015), derived for point
//! particles, is not applied. A run does not report the resulting energy
//! drift separately: in NVE production the total energy is restored every
//! `RestoreEvery` by scaling all velocities, and `summary.json` gives only
//! the mean `|f - 1|` of those factors, which mixes the integrator and HEX
//! contributions. The HEX part was measured once, with the restoration
//! switched off: docs/DERIVATIONS.md §6.
//!
//! Profiles are accumulated on `bins` bins (a multiple of `slabs`) by the
//! centre of mass of each molecule and written as one row per block of
//! `block_time`, so steady-state convergence can be checked block by block.

use crate::engine::Engine;
use crate::kinetics::Kinetics;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub struct Hex {
    /// Number of slabs (even); slab 0 is cooled, slab `Slabs/2` heated.
    pub slabs: usize,
    /// Heat flux through each half of the box (energy / area / time).
    pub flux: f64,
    /// Steps between exchanges.
    #[serde(default = "one")]
    pub period: u64,
    /// Profile bins (a multiple of `Slabs`).
    pub bins: usize,
    /// Time between profile samples.
    #[serde(default = "tenth")]
    pub profile_stride: f64,
    /// Length of one profile block (one output row).
    #[serde(default = "hundred")]
    pub block_time: f64,
}

fn one() -> u64 {
    1
}
fn tenth() -> f64 {
    0.1
}
fn hundred() -> f64 {
    100.0
}

impl Hex {
    pub fn check(&self) -> Result<(), String> {
        let even = self.slabs >= 2 && self.slabs.is_multiple_of(2);
        if !even || self.bins == 0 || !self.bins.is_multiple_of(self.slabs) || self.period == 0 {
            return Err("Hex: Slabs must be even, Bins a multiple of Slabs, Period >= 1".into());
        }
        Ok(())
    }
}

/// Columns per bin of a profile row.
pub const BIN_COLUMNS: [&str; 6] = ["n", "T_trans", "T_rot", "x_bound", "x_geom", "phi"];

/// Profile accumulators of the current block.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profiles {
    pub bins: usize,
    pub samples: u64,
    /// Per bin: molecules, sum of `v^2`, sum of `I w^2`, molecules in a
    /// bound dimer, in a geometric dimer, sum of `phi`.
    pub acc: Vec<[f64; 6]>,
    /// Energy added to the hot slab so far.
    pub exchanged: f64,
    pub rows: u64,
}

impl Profiles {
    pub fn new(bins: usize) -> Profiles {
        Profiles { bins, samples: 0, acc: vec![[0.0; 6]; bins], exchanged: 0.0, rows: 0 }
    }

    /// Add one sample; `phi` is the per-molecule potential energy of the
    /// last observed force pass.
    pub fn sample(&mut self, eng: &mut Engine, kin: &Kinetics) {
        eng.molecules();
        let (m, phi) = (&eng.mol, &eng.forces.phi);
        let lz = m.space.l[2];
        let have_phi = phi.len() == m.n();
        for i in 0..m.n() {
            let b = bin_of(m.x[i][2], lz, self.bins);
            let a = &mut self.acc[b];
            a[0] += 1.0;
            a[1] += crate::vec3::norm2(m.v[i]);
            a[2] += m.inertia * crate::vec3::norm2(m.w[i]);
            a[3] += f64::from(u8::from(kin.partner[i] >= 0));
            a[4] += f64::from(u8::from(kin.geom_partner[i] >= 0));
            if have_phi {
                a[5] += phi[i];
            }
        }
        self.samples += 1;
    }

    /// The block row (`t`, energy exchanged, then [`BIN_COLUMNS`] per bin)
    /// and reset of the accumulators.
    pub fn take_row(&mut self, t: f64) -> Vec<f64> {
        let mut row = vec![t, self.exchanged];
        let s = self.samples.max(1) as f64;
        for a in &self.acc {
            let n = a[0].max(1.0);
            row.extend_from_slice(&[a[0] / s, a[1] / (3.0 * n), a[2] / (2.0 * n), a[3] / n, a[4] / n, a[5] / n]);
        }
        self.acc.iter_mut().for_each(|a| *a = [0.0; 6]);
        self.samples = 0;
        self.rows += 1;
        row
    }
}

/// Bin of a wrapped coordinate `z` in `[0, lz)`.
#[inline]
pub fn bin_of(z: f64, lz: f64, bins: usize) -> usize {
    ((z / lz * bins as f64) as usize).min(bins - 1)
}

/// One exchange: `+dq` into the hot slab, `-dq` out of the cold one.
/// Returns the energy added to the hot slab (0 if either slab could not
/// take part, in which case nothing is changed).
pub fn exchange(eng: &mut Engine, hex: &Hex, dq: f64) -> f64 {
    let lz = eng.mol.space.l[2];
    let m = eng.molecules();
    let mut hot = vec![];
    let mut cold = vec![];
    for i in 0..m.n() {
        match bin_of(m.x[i][2], lz, hex.slabs) {
            0 => cold.push(i),
            s if s == hex.slabs / 2 => hot.push(i),
            _ => {}
        }
    }
    let k_cold = eng.peculiar_kinetic(&cold);
    if hot.len() < 2 || cold.len() < 2 || k_cold <= dq {
        return 0.0;
    }
    eng.heat_exchange(&hot, dq);
    eng.heat_exchange(&cold, -dq);
    dq
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Integrator, Molecules};
    use crate::forces::ForceField;
    use crate::potential::{Params, Patchy};
    use crate::space::Space;
    use rand::SeedableRng;

    fn engine(integrator: Integrator) -> Engine {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(5);
        let model = Patchy::new(Params::default());
        let space = Space::new([9.0, 9.0, 36.0]);
        let (s, u) = crate::init::random_gas(&model, &space, 120, 6, 1.0, &mut rng).unwrap();
        let (v, w) = crate::init::maxwell(&u, 0.25, 1.0, &mut rng);
        let mol = Molecules::from_sites(space, &s, &u, v, w, 0.25, 0.5);
        Engine::new(mol, ForceField { model, offset: 0.5 }, integrator, 0.5)
    }

    #[test]
    fn exchange_moves_exactly_dq_and_conserves_momentum() {
        for integrator in [Integrator::Rotor, Integrator::Rattle] {
            let mut eng = engine(integrator);
            let hex = Hex { slabs: 4, flux: 0.0, period: 1, bins: 4, profile_stride: 0.1, block_time: 1.0 };
            let lz = eng.mol.space.l[2];
            let slab_energy = |eng: &mut Engine, s: usize| {
                let m = eng.molecules().clone();
                (0..m.n())
                    .filter(|&i| bin_of(m.x[i][2], lz, 4) == s)
                    .map(|i| 0.5 * crate::vec3::norm2(m.v[i]) + 0.5 * m.inertia * crate::vec3::norm2(m.w[i]))
                    .sum::<f64>()
            };
            let (h0, c0, p0) = (slab_energy(&mut eng, 2), slab_energy(&mut eng, 0), eng.molecules().momentum());
            let e0 = eng.total_energy();
            assert!((exchange(&mut eng, &hex, 0.7) - 0.7).abs() < f64::EPSILON);
            let (h1, c1, p1) = (slab_energy(&mut eng, 2), slab_energy(&mut eng, 0), eng.molecules().momentum());
            assert!((h1 - h0 - 0.7).abs() < 1e-12 && (c0 - c1 - 0.7).abs() < 1e-12, "{integrator:?}");
            assert!((0..3).all(|k| (p1[k] - p0[k]).abs() < 1e-12));
            assert!((eng.total_energy() - e0).abs() < 1e-11);
            let (n_err, w_err) = eng.molecules().rotor_errors();
            assert!(n_err < 1e-14 && w_err < 1e-12);
        }
    }
}
