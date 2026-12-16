//! A simulation run: JSON input, preparation, production, output and
//! checkpoints.
//!
//! # Stages
//!
//! 1. **Initial state**: random gas with `Dimers` dimers inserted with
//!    Boltzmann-distributed internal coordinates, Maxwell velocities.
//! 2. **Preparation** (rigid rotor): Langevin BAOAB for `LangevinTime`,
//!    then the kinetic energy is set to its canonical mean.
//! 3. **Production** with the chosen integrator, either NVE (energy
//!    restored exactly every `RestoreEvery` time units to remove the slow
//!    numerical drift; a scaling by `1 +- O(1e-5)`) or CSVR (isothermal).
//!
//! # Output (directory `Output`)
//!
//! * `series.bin` (+ `series.json` for the columns): one row of f64 every
//!   `SeriesStride`: instantaneous energies, dimer counts, pressure tensor,
//!   and the *time integrals* (trapezoidal, at `ObserveStride`) of the
//!   energy current `J`, the pressure tensor `P V` and the dimer mass
//!   fluxes. Einstein-Helfand transport coefficients follow from the
//!   integrals at any lag, Green-Kubo from `correlators.json`.
//! * `modes.bin` (+ `modes.json`): Fourier components of density, energy,
//!   bound-dimer density and longitudinal momentum every `ModesStride`.
//! * `events.csv`: association and dissociation events.
//! * `correlators.json`: multi-tau autocorrelations of the fluxes.
//! * `msd.json`: mean squared displacement of the centres of mass.
//! * `summary.json`: averages, counts, drift, timings and provenance.
//! * `checkpoint.json`: the complete state; a rerun with the same input
//!   continues bit for bit.

use crate::correlator::MultiTau;
use crate::engine::{Dumbbells, Engine, Integrator, Molecules};
use crate::forces::ForceField;
use crate::init;
use crate::kinetics::{Kinetics, KineticsConfig};
use crate::nemd::{self, Hex, Profiles};
use crate::order_n::OrderN;
use crate::potential::{Params, Patchy};
use crate::space::Space;
use crate::vec3::{V3, add, norm2, scale};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

// ----------------------------------------------------------------------
// Input
// ----------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub struct Input {
    /// Free-text label (e.g. the family member).
    #[serde(default)]
    pub label: String,
    pub potential: Params,
    /// Site offset `a` behind the centre of mass (Vlugt's dumbbell: 0.5).
    #[serde(default = "half")]
    pub offset: f64,
    /// Moment of inertia (dumbbell of two M/2 atoms: `a^2`).
    #[serde(default = "quarter")]
    pub inertia: f64,
    #[serde(default)]
    pub integrator: Integrator,
    pub n: usize,
    /// Number density; the box is a cube unless `BoxShape` is given.
    pub density: f64,
    /// Relative edge lengths (scaled to the density), e.g. `[1, 1, 8]`.
    #[serde(default)]
    pub box_shape: Option<V3>,
    pub temperature: f64,
    /// Dimers inserted at the start (e.g. the dilute equilibrium number).
    pub dimers: usize,
    pub seed: u64,
    pub dt: f64,
    #[serde(default = "skin")]
    pub skin: f64,
    pub preparation: Preparation,
    pub production: Production,
    #[serde(default)]
    pub sampling: Sampling,
    #[serde(default)]
    pub kinetics: KineticsConfig,
    /// Heat-exchange NEMD along z (NVE production only).
    #[serde(default)]
    pub hex: Option<Hex>,
    #[serde(default = "output")]
    pub output: String,
    /// Wall-clock seconds between checkpoints.
    #[serde(default = "checkpoint_every")]
    pub checkpoint_every: f64,
}

fn half() -> f64 {
    0.5
}
fn quarter() -> f64 {
    0.25
}
fn skin() -> f64 {
    0.5
}
fn output() -> String {
    "out".into()
}
fn checkpoint_every() -> f64 {
    1800.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub struct Preparation {
    pub langevin_time: f64,
    #[serde(default = "one")]
    pub friction: f64,
    /// Time step of the preparation (default: the production `Dt`).
    #[serde(default)]
    pub dt: Option<f64>,
}

fn one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub enum Ensemble {
    Nve,
    /// Stochastic velocity rescaling with this coupling time.
    Csvr(f64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub struct Production {
    pub time: f64,
    pub ensemble: Ensemble,
    /// NVE: restore the total energy exactly every this many time units.
    #[serde(default = "restore")]
    pub restore_every: f64,
}

fn restore() -> f64 {
    100.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "PascalCase")]
pub struct Sampling {
    /// Observed force pass (fluxes, correlators, flux integrals).
    pub observe_stride: f64,
    pub series_stride: f64,
    /// Chemical-state updates.
    pub kinetics_stride: f64,
    pub msd_stride: f64,
    pub modes_stride: f64,
    /// Wave numbers `2 pi m / L` along each axis for `m` in this list.
    pub modes: Vec<u32>,
    /// Multi-tau correlator: `p` lags per level, averaging `m`, levels.
    pub correlator: [usize; 3],
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            observe_stride: 0.01,
            series_stride: 0.5,
            kinetics_stride: 0.002,
            msd_stride: 0.1,
            modes_stride: 0.25,
            modes: vec![1, 2, 3],
            correlator: [16, 2, 24],
        }
    }
}

impl Input {
    pub fn space(&self) -> Space {
        let shape = self.box_shape.unwrap_or([1.0; 3]);
        let v = self.n as f64 / self.density;
        let f = (v / (shape[0] * shape[1] * shape[2])).cbrt();
        Space::new(scale(shape, f))
    }

    fn steps(&self, t: f64) -> u64 {
        ((t / self.dt).round() as u64).max(1)
    }
}

// ----------------------------------------------------------------------
// Sampled quantities
// ----------------------------------------------------------------------

/// Correlator channels: `J` (3), the symmetric off-diagonal stress (3),
/// the normal stress differences `(Pxx-Pyy)/2, (Pyy-Pzz)/2, (Pzz-Pxx)/2`
/// (3, for the isotropic average of the shear modulus), the pressure
/// `tr(P V)/3` (1, bulk viscosity: subtract the squared mean), the
/// bound-dimer mass flux `J_D` (3), `J + J_D` (3, for the cross term) and
/// the antisymmetric stress (3, rotational viscosity).
pub const CORRELATOR_CHANNELS: [&str; 19] = [
    "Jx", "Jy", "Jz", "Pxy", "Pxz", "Pyz", "Nxy", "Nyz", "Nzx", "Ptr", "JDx", "JDy", "JDz", "JpJDx",
    "JpJDy", "JpJDz", "Axy", "Axz", "Ayz",
];

/// Series columns.
pub const SERIES_COLUMNS: [&str; 33] = [
    "t", "U", "Ktr", "Krot", "ND_geom", "ND_bound", "Pxx", "Pxy", "Pxz", "Pyx", "Pyy", "Pyz", "Pzx",
    "Pzy", "Pzz", "IJx", "IJy", "IJz", "IPxx", "IPxy", "IPxz", "IPyx", "IPyy", "IPyz", "IPzx",
    "IPzy", "IPzz", "IJDx", "IJDy", "IJDz", "IJGx", "IJGy", "IJGz",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Averages {
    samples: f64,
    potential: f64,
    kin_trans: f64,
    kin_rot: f64,
    nd_geom: f64,
    nd_geom2: f64,
    nm_geom: f64,
    nm_geom2: f64,
    nd_bound: f64,
    pressure: f64,
    pressure2: f64,
    max_bond_error: f64,
    max_rotor_error: f64,
    /// Geometric dimer pairs (r < r_geom): count, sum of pair energies,
    /// of their squares and of r (internal statistics; fast to converge,
    /// so the sharpest test of timestep bias against exact quadrature).
    #[serde(default)]
    geom_pairs: f64,
    #[serde(default)]
    geom_pair_u: f64,
    #[serde(default)]
    geom_pair_u2: f64,
    #[serde(default)]
    geom_pair_r: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Sampler {
    corr: MultiTau,
    /// Integrals of J, P V (9), J_D bound, J_D geometric.
    integral: [f64; 18],
    last: Option<[f64; 18]>,
    avg: Averages,
    msd: OrderN<Vec<V3>>,
    msd_sum: Vec<Vec<f64>>,
    series_rows: u64,
    modes_rows: u64,
    events_written: u64,
}

// ----------------------------------------------------------------------
// Checkpoint
// ----------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Checkpoint {
    input_hash: u64,
    /// Production steps done.
    step: u64,
    mol: Molecules,
    dumbbells: Option<Dumbbells>,
    rng: Xoshiro256PlusPlus,
    kinetics: Kinetics,
    sampler: Sampler,
    energy_target: f64,
    restores: u64,
    restore_sum: f64,
    wall_seconds: f64,
    prep: serde_json::Value,
    /// HEX profile accumulators (NEMD runs only).
    #[serde(default)]
    profiles: Option<Profiles>,
    /// Length of `events.csv` in bytes at this checkpoint (0 in
    /// checkpoints written before this field existed: then the file is
    /// cut to `sampler.events_written` lines instead).
    #[serde(default)]
    events_bytes: u64,
}

/// FNV-1a of the input JSON (canonical serde form) without the fields
/// that do not affect the trajectory (label, output directory, checkpoint
/// interval): a restart must use the same physical input.
fn input_hash(input: &Input) -> u64 {
    let mut canonical = input.clone();
    canonical.label.clear();
    canonical.output.clear();
    canonical.checkpoint_every = 0.0;
    let s = serde_json::to_string(&canonical).expect("input serialises");
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Replace `path` by `text` so that a crash at any moment leaves either the
/// old or the new complete file: write a temporary file, flush it to disk,
/// rename it over `path`, then flush the directory entry.
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    write_synced(&tmp, text.as_bytes())?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    sync_dir(path)
}

/// Write `bytes` to `path` and wait until they are on disk.
fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = File::create(path).map_err(err)?;
    f.write_all(bytes).map_err(err)?;
    f.sync_all().map_err(err)
}

/// Flush the directory containing `path` (makes a rename durable). Some
/// file systems refuse `fsync` on a directory (`EINVAL`); that is ignored.
fn sync_dir(path: &Path) -> Result<(), String> {
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    match File::open(dir).and_then(|d| d.sync_all()) {
        Err(e) if e.kind() != std::io::ErrorKind::InvalidInput => Err(format!("{}: {e}", dir.display())),
        _ => Ok(()),
    }
}

/// File name of the checkpoint kept from the previous write.
const PREVIOUS_CHECKPOINT: &str = "checkpoint.prev.json";

/// Write the checkpoint crash-safely, keeping the previous one as
/// `checkpoint.prev.json`. The output files only ever grow between
/// checkpoints, so the previous checkpoint stays a valid restart point
/// (the rows and events after it are truncated on restart).
fn write_checkpoint(path: &Path, cp: &Checkpoint) -> Result<(), String> {
    let text = serde_json::to_string(cp).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    write_synced(&tmp, text.as_bytes())?;
    if path.exists() {
        // A crash between the two renames leaves only the previous
        // checkpoint, which `load_checkpoint` falls back to.
        let prev = path.with_file_name(PREVIOUS_CHECKPOINT);
        std::fs::rename(path, &prev).map_err(|e| format!("{}: {e}", prev.display()))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    sync_dir(path)
}

/// Read the checkpoint at `path`. If it is missing or does not parse (a
/// crash during a write on a file system without ordered metadata), fall
/// back to `checkpoint.prev.json` with a warning on stderr. `Ok(None)`:
/// neither exists, start afresh.
fn load_checkpoint(path: &Path) -> Result<Option<Checkpoint>, String> {
    let read = |p: &Path| -> Result<Checkpoint, String> {
        let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))
    };
    let prev = path.with_file_name(PREVIOUS_CHECKPOINT);
    let first = if path.exists() { Some(read(path)) } else { None };
    match first {
        Some(Ok(cp)) => Ok(Some(cp)),
        _ if prev.exists() => {
            let why = match &first {
                Some(Err(e)) => e.clone(),
                _ => format!("{} is missing", path.display()),
            };
            let cp = read(&prev)?;
            eprintln!("warning: {why}; continuing from {} (step {})", prev.display(), cp.step);
            Ok(Some(cp))
        }
        Some(Err(e)) => Err(e),
        None => Ok(None),
    }
}

/// Append-only binary file of little-endian f64 rows.
struct Rows {
    w: BufWriter<File>,
}

impl Rows {
    /// Open for appending after exactly `rows` rows of `cols` values,
    /// truncating anything written after the checkpoint. A file shorter
    /// than `rows` rows is an error (it lost data the checkpoint counts on).
    fn open(path: &Path, rows: u64, cols: usize) -> Result<Rows, String> {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let expected = rows * cols as u64 * 8;
        let found = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
        if found < expected {
            return Err(format!(
                "{}: {found} bytes, but the checkpoint counts {rows} rows = {expected} bytes \
                 (the file was truncated; delete the output directory to start over)",
                path.display()
            ));
        }
        f.set_len(expected).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Rows { w: BufWriter::new(f) })
    }

    fn push(&mut self, row: &[f64]) -> Result<(), String> {
        for x in row {
            self.w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Write the buffer out and wait until it is on disk (before a
    /// checkpoint that counts these rows is written).
    fn flush(&mut self) -> Result<(), String> {
        self.w.flush().map_err(|e| e.to_string())?;
        self.w.get_ref().sync_data().map_err(|e| e.to_string())
    }
}

/// Wave vectors `2 pi m / L_k e_k`.
fn wave_vectors(space: &Space, ms: &[u32]) -> Vec<V3> {
    let mut out = vec![];
    for &m in ms {
        for k in 0..3 {
            let mut q = [0.0; 3];
            q[k] = 2.0 * std::f64::consts::PI * f64::from(m) / space.l[k];
            out.push(q);
        }
    }
    out
}

pub struct Outcome {
    pub finished: bool,
    pub steps: u64,
}

/// Run `input` in its output directory (resolved against `base`).
pub fn run(input: &Input, base: &Path, stop: &Arc<AtomicBool>) -> Result<Outcome, String> {
    let out = base.join(&input.output);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let model = Patchy::new(input.potential);
    let ff = ForceField { model, offset: input.offset };
    let space = input.space();
    let hash = input_hash(input);
    let s = &input.sampling;
    let stride = |t: f64| ((t / input.dt).round() as u64).max(1);
    let (obs_k, ser_k, kin_k, msd_k, mod_k) = (
        stride(s.observe_stride),
        stride(s.series_stride),
        stride(s.kinetics_stride),
        stride(s.msd_stride),
        stride(s.modes_stride),
    );
    if !ser_k.is_multiple_of(obs_k) || !mod_k.is_multiple_of(obs_k) {
        return Err("SeriesStride and ModesStride must be multiples of ObserveStride".into());
    }
    let restore_k = stride(input.production.restore_every);
    if let Some(h) = &input.hex {
        h.check()?;
        if input.production.ensemble != Ensemble::Nve {
            return Err("Hex needs NVE production".into());
        }
        if !stride(h.profile_stride).is_multiple_of(obs_k) || !stride(h.block_time).is_multiple_of(stride(h.profile_stride)) {
            return Err("Hex: ProfileStride must be a multiple of ObserveStride, BlockTime of ProfileStride".into());
        }
    }
    let (prof_k, block_k) = input.hex.as_ref().map_or((0, 0), |h| (stride(h.profile_stride), stride(h.block_time)));
    let hex_dq = input.hex.as_ref().map_or(0.0, |h| 2.0 * h.flux * space.l[0] * space.l[1] * input.dt * h.period as f64);
    let total = input.steps(input.production.time);
    let qs = wave_vectors(&space, &s.modes);
    let cp_path = out.join("checkpoint.json");
    let started = Instant::now();

    // --- state: checkpoint or fresh preparation ---------------------------
    let mut cp: Checkpoint = if let Some(cp) = load_checkpoint(&cp_path)? {
        if cp.input_hash != hash {
            return Err("checkpoint.json belongs to another input (delete it to start over)".into());
        }
        cp
    } else if let Some(cp) = prepare(input, &ff, space, hash, stop)? {
        cp
    } else {
        // Stopped during the preparation: no checkpoint is written; the
        // rerun repeats the (deterministic) preparation from the seed.
        return Ok(Outcome { finished: false, steps: 0 });
    };
    if cp.step >= total {
        return Ok(Outcome { finished: true, steps: cp.step });
    }
    let wall0 = cp.wall_seconds;

    let mut eng = Engine::new(cp.mol.clone(), ff, input.integrator, input.skin);
    if let Some(d) = cp.dumbbells.take() {
        eng.dumbbells = Some(d);
        eng.compute::<false>();
    }
    eng.time = cp.step as f64 * input.dt;
    eng.steps = cp.step;
    let mut rng = cp.rng.clone();
    let mut kin = cp.kinetics.clone();
    let mut smp = cp.sampler.clone();

    let mut series = Rows::open(&out.join("series.bin"), smp.series_rows, SERIES_COLUMNS.len())?;
    let mode_cols = 1 + qs.len() * 8;
    let mut modes = Rows::open(&out.join("modes.bin"), smp.modes_rows, mode_cols)?;
    let mut profile_rows = match (&input.hex, &cp.profiles) {
        (Some(h), Some(p)) => {
            write_atomic(
                &out.join("profiles.json"),
                &serde_json::to_string_pretty(&serde_json::json!({
                    "dtype": "<f8", "bins": h.bins, "lz": space.l[2], "area": space.l[0] * space.l[1],
                    "flux": h.flux, "slabs": h.slabs, "block_time": block_k as f64 * input.dt,
                    "layout": "t_end, energy added to the hot slab so far, then per bin the columns",
                    "bin_columns": nemd::BIN_COLUMNS.to_vec(),
                }))
                .unwrap(),
            )?;
            Some(Rows::open(&out.join("profiles.bin"), p.rows, 2 + nemd::BIN_COLUMNS.len() * h.bins)?)
        }
        _ => None,
    };
    let events_path = out.join("events.csv");
    let mut events = open_events(&events_path, smp.events_written, cp.events_bytes)?;
    write_atomic(
        &out.join("series.json"),
        &serde_json::to_string_pretty(&serde_json::json!({
            "columns": SERIES_COLUMNS.to_vec(), "dtype": "<f8", "stride": ser_k as f64 * input.dt,
            "volume": space.volume(), "n": input.n,
        }))
        .unwrap(),
    )?;
    write_atomic(
        &out.join("modes.json"),
        &serde_json::to_string_pretty(&serde_json::json!({
            "wave_vectors": qs, "dtype": "<f8", "stride": mod_k as f64 * input.dt,
            "layout": "t, then per wave vector: Re,Im of density, energy, bound-dimer density, longitudinal momentum",
        }))
        .unwrap(),
    )?;

    let mut last_cp = Instant::now();
    let u_h = input.potential.u_h;
    let mut step = cp.step;
    while step < total {
        let next = step + 1;
        let observe = next.is_multiple_of(obs_k);
        if observe {
            eng.step::<true>(input.dt);
        } else {
            eng.step::<false>(input.dt);
        }
        step = next;
        let t = step as f64 * input.dt;
        if let Ensemble::Csvr(tau) = input.production.ensemble {
            eng.csvr(input.temperature, input.dt, tau, &mut rng);
        }
        if let (Some(h), Some(p)) = (&input.hex, &mut cp.profiles)
            && step.is_multiple_of(h.period)
        {
            p.exchanged += nemd::exchange(&mut eng, h, hex_dq);
        }
        if step.is_multiple_of(kin_k) || observe {
            eng.molecules(); // brings `eng.mol` up to date
            kin.update(&eng.forces.short, &eng.mol, input.offset, u_h, t);
        }
        if input.production.ensemble == Ensemble::Nve && step.is_multiple_of(restore_k) {
            let f = restore_energy(&mut eng, cp.energy_target);
            cp.restores += 1;
            cp.restore_sum += (f - 1.0).abs();
        }
        if observe {
            sample(&mut eng, &kin, &mut smp, obs_k as f64 * input.dt);
            if step.is_multiple_of(ser_k) {
                let o = smp.last.expect("sampled");
                let u_pot = eng.forces.energy;
                let m = eng.molecules();
                let mut row = vec![
                    t,
                    u_pot,
                    m.kinetic_translational(),
                    m.kinetic_rotational(),
                    kin.geometric() as f64,
                    kin.bound() as f64,
                ];
                row.extend_from_slice(&o[3..12]);
                row.extend_from_slice(&smp.integral[0..3]);
                row.extend_from_slice(&smp.integral[3..12]);
                row.extend_from_slice(&smp.integral[12..18]);
                series.push(&row)?;
                smp.series_rows += 1;
            }
            if step.is_multiple_of(mod_k) {
                modes.push(&mode_row(&mut eng, &kin, &qs, t))?;
                smp.modes_rows += 1;
            }
            if let (Some(p), Some(rows)) = (&mut cp.profiles, &mut profile_rows) {
                if step.is_multiple_of(prof_k) {
                    p.sample(&mut eng, &kin);
                }
                if step.is_multiple_of(block_k) {
                    rows.push(&p.take_row(t))?;
                }
            }
        }
        if step.is_multiple_of(msd_k) {
            let m = eng.molecules();
            let pos: Vec<V3> = (0..m.n()).map(|i| m.unwrapped(i)).collect();
            let sums = &mut smp.msd_sum;
            smp.msd.sample(&pos, |b, e, old| {
                sums[b][e] += pos.iter().zip(old).map(|(a, b)| norm2(crate::vec3::sub(*a, *b))).sum::<f64>();
            });
        }
        for ev in kin.pending.drain(..) {
            writeln!(events, "{},{},{},{},{},{}", ev.t, ev.kind, ev.i, ev.j, ev.energy, ev.lifetime)
                .map_err(|e| e.to_string())?;
            smp.events_written += 1;
        }
        let stopping = stop.load(Ordering::Relaxed);
        if stopping || step == total || last_cp.elapsed().as_secs_f64() > input.checkpoint_every {
            series.flush()?;
            modes.flush()?;
            if let Some(rows) = &mut profile_rows {
                rows.flush()?;
            }
            events.flush().map_err(|e| e.to_string())?;
            events.get_ref().sync_data().map_err(|e| e.to_string())?;
            cp.events_bytes = events.get_ref().metadata().map_err(|e| e.to_string())?.len();
            cp.step = step;
            cp.mol = eng.molecules().clone();
            cp.dumbbells.clone_from(&eng.dumbbells);
            cp.rng = rng.clone();
            cp.kinetics = kin.clone();
            cp.sampler = smp.clone();
            cp.wall_seconds = wall0 + started.elapsed().as_secs_f64();
            write_checkpoint(&cp_path, &cp)?;
            write_results(&out, input, &cp, &eng, &kin, obs_k as f64 * input.dt, msd_k as f64 * input.dt)?;
            last_cp = Instant::now();
            if stopping {
                return Ok(Outcome { finished: false, steps: step });
            }
        }
    }
    Ok(Outcome { finished: true, steps: step })
}

/// Header line of `events.csv`.
const EVENTS_HEADER: &str = "t,kind,i,j,energy,lifetime\n";

/// Open `events.csv` for appending at the state of the checkpoint: cut to
/// `bytes` bytes, or (`bytes == 0`: a fresh run or a checkpoint from
/// before `events_bytes` existed) to the header and `written` lines. A file
/// shorter than the checkpoint says is an error.
fn open_events(path: &Path, written: u64, bytes: u64) -> Result<BufWriter<File>, String> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    if bytes > 0 {
        let f = OpenOptions::new().append(true).open(path).map_err(err)?;
        let found = f.metadata().map_err(err)?.len();
        if found < bytes {
            return Err(format!(
                "{}: {found} bytes, but the checkpoint counts {bytes} bytes (the file was truncated)",
                path.display()
            ));
        }
        f.set_len(bytes).map_err(err)?;
        return Ok(BufWriter::new(f));
    }
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut keep = String::from(EVENTS_HEADER);
    let mut lines = 0;
    for line in text.lines().skip(1).take(written as usize) {
        keep.push_str(line);
        keep.push('\n');
        lines += 1;
    }
    if lines < written {
        return Err(format!(
            "{}: {lines} event lines, but the checkpoint counts {written} (the file was truncated)",
            path.display()
        ));
    }
    write_atomic(path, &keep)?;
    let f = OpenOptions::new().append(true).open(path).map_err(err)?;
    Ok(BufWriter::new(f))
}

/// Langevin steps between two looks at the stop flag in the preparation.
const PREPARATION_STOP_CHECK: u64 = 1000;

/// Preparation from a fresh random state; returns the production start,
/// or `None` if `stop` was raised before it finished.
fn prepare(input: &Input, ff: &ForceField, space: Space, hash: u64, stop: &AtomicBool) -> Result<Option<Checkpoint>, String> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(input.seed);
    let (s, u) = init::random_gas(&ff.model, &space, input.n, input.dimers, input.temperature, &mut rng)?;
    let (v, w) = init::maxwell(&u, input.inertia, input.temperature, &mut rng);
    let mol = Molecules::from_sites(space, &s, &u, v, w, input.inertia, input.offset);
    let mut eng = Engine::new(mol, *ff, Integrator::Rotor, input.skin);
    let p = &input.preparation;
    let dt = p.dt.unwrap_or(input.dt);
    let steps = (p.langevin_time / dt).round() as u64;
    let t0 = Instant::now();
    for i in 0..steps {
        if i % PREPARATION_STOP_CHECK == 0 && stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        eng.step_langevin(dt, input.temperature, p.friction, &mut rng);
    }
    // Kinetic energy to its canonical mean: the production energy.
    let m = &mut eng.mol;
    let kin = m.kinetic_translational() + m.kinetic_rotational();
    let f = (0.5 * m.dof() as f64 * input.temperature / kin).sqrt();
    for v in m.v.iter_mut().chain(m.w.iter_mut()) {
        *v = scale(*v, f);
    }
    let energy_target = eng.total_energy();
    let prep_info = serde_json::json!({
        "langevin_steps": steps, "dt": dt, "seconds": t0.elapsed().as_secs_f64(),
        "dimers_inserted": input.dimers, "energy_target": energy_target,
        "list_builds": eng.list.builds,
    });
    // Production integrator.
    let mut prod = Engine::new(eng.mol.clone(), *ff, input.integrator, input.skin);
    prod.compute::<false>();
    let mut kinetics = Kinetics::new(input.n, input.kinetics);
    kinetics.prime(&prod.forces.short, 0.0);
    let [p_, m_, levels] = input.sampling.correlator;
    let msd_blocks = ((input.production.time / input.sampling.msd_stride).max(10.0).log10()).ceil() as usize + 1;
    Ok(Some(Checkpoint {
        input_hash: hash,
        step: 0,
        mol: prod.molecules().clone(),
        dumbbells: prod.dumbbells.clone(),
        rng,
        kinetics,
        sampler: Sampler {
            corr: MultiTau::new(CORRELATOR_CHANNELS.len(), p_, m_, levels),
            integral: [0.0; 18],
            last: None,
            avg: Averages::default(),
            msd: OrderN::new(msd_blocks, 10),
            msd_sum: vec![vec![0.0; 10]; msd_blocks],
            series_rows: 0,
            modes_rows: 0,
            events_written: 0,
        },
        energy_target,
        restores: 0,
        restore_sum: 0.0,
        profiles: input.hex.as_ref().map(|h| Profiles::new(h.bins)),
        wall_seconds: 0.0,
        prep: prep_info,
        events_bytes: 0,
    }))
}

/// Scale all velocities so the total energy equals `target` exactly;
/// returns the factor.
fn restore_energy(eng: &mut Engine, target: f64) -> f64 {
    let u = eng.forces.energy;
    let m = eng.molecules();
    let kin = m.kinetic_translational() + m.kinetic_rotational();
    let f = ((target - u) / kin).max(0.0).sqrt();
    for v in eng.mol.v.iter_mut().chain(eng.mol.w.iter_mut()) {
        *v = scale(*v, f);
    }
    if let Some(d) = &mut eng.dumbbells {
        for v in d.v1.iter_mut().chain(d.v2.iter_mut()) {
            *v = scale(*v, f);
        }
    }
    f
}

/// One observed sample: fluxes into the correlator, the flux integrals,
/// the averages.
fn sample(eng: &mut Engine, kin: &Kinetics, smp: &mut Sampler, h: f64) {
    let o = eng.observables();
    let m = &eng.mol;
    let mut jd_bound = [0.0; 3];
    let mut jd_geom = [0.0; 3];
    for i in 0..m.n() {
        if kin.partner[i] >= 0 {
            jd_bound = add(jd_bound, m.v[i]);
        }
        if kin.geom_partner[i] >= 0 {
            jd_geom = add(jd_geom, m.v[i]);
        }
    }
    let mut now = [0.0; 18];
    now[0..3].copy_from_slice(&o.heat);
    now[3..12].copy_from_slice(&o.pv);
    now[12..15].copy_from_slice(&jd_bound);
    now[15..18].copy_from_slice(&jd_geom);
    if let Some(prev) = smp.last {
        for k in 0..18 {
            smp.integral[k] += 0.5 * h * (prev[k] + now[k]);
        }
    }
    smp.last = Some(now);
    let p = &o.pv;
    let sym = |a: usize, b: usize| 0.5 * (p[a] + p[b]);
    let anti = |a: usize, b: usize| 0.5 * (p[a] - p[b]);
    let ptr = (p[0] + p[4] + p[8]) / 3.0;
    let ch = [
        o.heat[0],
        o.heat[1],
        o.heat[2],
        sym(1, 3),
        sym(2, 6),
        sym(5, 7),
        0.5 * (p[0] - p[4]),
        0.5 * (p[4] - p[8]),
        0.5 * (p[8] - p[0]),
        ptr,
        jd_bound[0],
        jd_bound[1],
        jd_bound[2],
        o.heat[0] + jd_bound[0],
        o.heat[1] + jd_bound[1],
        o.heat[2] + jd_bound[2],
        anti(1, 3),
        anti(2, 6),
        anti(5, 7),
    ];
    smp.corr.add(&ch);
    let a = &mut smp.avg;
    let (ng, nb) = (kin.geometric() as f64, kin.bound() as f64);
    let nm = m.n() as f64 - 2.0 * ng;
    a.samples += 1.0;
    a.potential += o.potential;
    a.kin_trans += o.kin_trans;
    a.kin_rot += o.kin_rot;
    a.nd_geom += ng;
    a.nd_geom2 += ng * ng;
    a.nm_geom += nm;
    a.nm_geom2 += nm * nm;
    a.nd_bound += nb;
    a.pressure += ptr;
    a.pressure2 += ptr * ptr;
    let rg2 = kin.cfg.r_geom * kin.cfg.r_geom;
    for p in eng.forces.short.iter().filter(|p| p.r2 < rg2) {
        a.geom_pairs += 1.0;
        a.geom_pair_u += p.energy;
        a.geom_pair_u2 += p.energy * p.energy;
        a.geom_pair_r += p.r2.sqrt();
    }
    a.max_bond_error = a.max_bond_error.max(eng.bond_error());
    a.max_rotor_error = a.max_rotor_error.max(m.rotor_errors().0);
}

fn mode_row(eng: &mut Engine, kin: &Kinetics, qs: &[V3], t: f64) -> Vec<f64> {
    let inertia = eng.mol.inertia;
    eng.molecules();
    let (m, phi) = (&eng.mol, &eng.forces.phi);
    let mut row = Vec::with_capacity(1 + 8 * qs.len());
    row.push(t);
    for q in qs {
        let qn = norm2(*q).sqrt();
        let mut acc = [0.0; 8];
        for i in 0..m.n() {
            let ph = crate::vec3::dot(*q, m.x[i]);
            let (s, c) = ph.sin_cos();
            let e = 0.5 * norm2(m.v[i]) + 0.5 * inertia * norm2(m.w[i]) + phi[i];
            let xi = if kin.partner[i] >= 0 { 1.0 } else { 0.0 };
            let jl = crate::vec3::dot(*q, m.v[i]) / qn;
            for (k, w) in [1.0, e, xi, jl].into_iter().enumerate() {
                acc[2 * k] += w * c;
                acc[2 * k + 1] += w * s;
            }
        }
        row.extend_from_slice(&acc);
    }
    row
}

fn write_results(
    out: &Path,
    input: &Input,
    cp: &Checkpoint,
    eng: &Engine,
    kin: &Kinetics,
    h: f64,
    msd_h: f64,
) -> Result<(), String> {
    let s = &cp.sampler;
    let a = &s.avg;
    let n = a.samples.max(1.0);
    let vol = input.space().volume();
    let corr: Vec<serde_json::Value> = s
        .corr
        .result()
        .into_iter()
        .map(|(lag, v)| serde_json::json!([lag as f64 * h, v]))
        .collect();
    write_atomic(
        &out.join("correlators.json"),
        &serde_json::to_string(&serde_json::json!({
            "channels": CORRELATOR_CHANNELS.to_vec(), "lags_and_values": corr, "means": s.corr.mean(),
            "samples": s.corr.samples, "volume": vol, "temperature": input.temperature,
        }))
        .unwrap(),
    )?;
    let msd: Vec<serde_json::Value> = s
        .msd
        .lags()
        .into_iter()
        .map(|(b, e, lag, count)| serde_json::json!([lag as f64 * msd_h, s.msd_sum[b][e] / (count * input.n as f64)]))
        .collect();
    write_atomic(&out.join("msd.json"), &serde_json::to_string(&serde_json::json!({"lag_msd": msd})).unwrap())?;
    let nd = a.nd_geom / n;
    let nm = a.nm_geom / n;
    let summary = serde_json::json!({
        "label": input.label,
        "version": env!("CARGO_PKG_VERSION"),
        "git": option_env!("RF_GIT").unwrap_or("unknown"),
        "input_hash": format!("{:016x}", cp.input_hash),
        "steps": cp.step, "time": cp.step as f64 * input.dt,
        "finished": cp.step >= input.steps(input.production.time),
        "volume": vol,
        "samples": a.samples,
        "potential_per_molecule": a.potential / n / input.n as f64,
        "temperature": 2.0 * (a.kin_trans + a.kin_rot) / n / (5 * input.n - 3) as f64,
        "temperature_trans": 2.0 * a.kin_trans / n / (3 * input.n - 3) as f64,
        "temperature_rot": a.kin_rot / n / input.n as f64,
        "pressure": a.pressure / n / vol,
        "nd_geom": nd, "nm_geom": nm,
        "K_geom_ratio_of_means": vol * nd / (nm * nm),
        "nd_bound": a.nd_bound / n,
        "geom_pair_energy_mean": a.geom_pair_u / a.geom_pairs.max(1.0),
        "geom_pair_energy_var": a.geom_pair_u2 / a.geom_pairs.max(1.0) - (a.geom_pair_u / a.geom_pairs.max(1.0)).powi(2),
        "geom_pair_r_mean": a.geom_pair_r / a.geom_pairs.max(1.0),
        "geom_pair_samples": a.geom_pairs,
        "associations": kin.associations, "dissociations": kin.dissociations,
        "core_entries": kin.core_entries, "conflicts": kin.conflicts,
        "bonds_alive": kin.censored(cp.step as f64 * input.dt).len(),
        "energy_restores": cp.restores,
        "mean_abs_restore_factor_minus_1": if cp.restores > 0 { cp.restore_sum / cp.restores as f64 } else { 0.0 },
        "max_bond_error": a.max_bond_error, "max_rotor_norm_error": a.max_rotor_error,
        "list_builds": eng.list.builds,
        "wall_seconds": cp.wall_seconds,
        "us_per_molecule_step": cp.wall_seconds / (cp.step.max(1) as f64 * input.n as f64) * 1e6,
        "preparation": cp.prep,
        "hex_energy_added": cp.profiles.as_ref().map(|p| p.exchanged),
    });
    write_atomic(&out.join("summary.json"), &serde_json::to_string_pretty(&summary).unwrap())?;
    write_atomic(&out.join("input.used.json"), &serde_json::to_string_pretty(input).unwrap())?;
    // censored bonds (alive at the last checkpoint)
    let mut text = String::from("i,j,age\n");
    for (i, j, age) in kin.censored(cp.step as f64 * input.dt) {
        let _ = writeln!(text, "{i},{j},{age}");
    }
    write_atomic(&out.join("censored.csv"), &text)
}

/// Install SIGTERM/SIGINT/SIGUSR1 handlers that request a checkpointed
/// stop (Slurm sends SIGUSR1 before the wall-time limit with
/// `--signal=B:USR1@<seconds>`).
pub fn stop_flag() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT, signal_hook::consts::SIGUSR1] {
        signal_hook::flag::register(sig, Arc::clone(&flag)).expect("signal handler");
    }
    flag
}

/// The path of the output directory of `input` relative to `base`.
pub fn output_dir(input: &Input, base: &Path) -> PathBuf {
    base.join(&input.output)
}
