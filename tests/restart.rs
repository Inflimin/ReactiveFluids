//! A run stopped by a signal and continued from its checkpoint ends in
//! exactly the state (and writes exactly the output) of an unbroken run;
//! so does a run restarted from an older checkpoint after a crash. Damaged
//! output is refused rather than silently continued.

use reactivefluids::run::{Input, run};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The `Production` section of the test input.
const PRODUCTION: &str = r#"{"Time": 12.0, "Ensemble": "Nve", "RestoreEvery": 1.0}"#;

fn input(out: &str, integrator: &str, extra: &str) -> Input {
    input_with(out, integrator, extra, PRODUCTION)
}

/// The test input with `extra` top-level fields and this `Production`.
fn input_with(out: &str, integrator: &str, extra: &str, production: &str) -> Input {
    serde_json::from_str(&format!(
        r#"{{
        "Potential": {{"eps_b": 9.2444, "sigma_b": 0.534539, "r_h": 0.85, "u_h": -0.09,
                       "theta_max_deg": 27.0, "dtheta_deg": 3.0, "r_cut": 2.5}},
        "Integrator": {integrator},
        "N": 120, "Density": 0.05, "Temperature": 1.0, "Dimers": 12, "Seed": 3,
        "Dt": 2e-4,
        "Preparation": {{"LangevinTime": 2.0}},
        "Production": {production},
        "Sampling": {{"ObserveStride": 0.01, "SeriesStride": 0.1, "KineticsStride": 0.002,
                      "MsdStride": 0.05, "ModesStride": 0.1, "Modes": [1], "Correlator": [8, 2, 8]}},
        {extra}
        "Output": "{out}"
    }}"#
    ))
    .unwrap()
}

/// Checkpoint fields holding wall-clock times (not reproducible).
const WALL_TIME_FIELDS: [&str; 3] = ["wall_seconds", "equilibration_wall_seconds", "production_wall_seconds"];

fn files(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> =
        ["series.bin", "modes.bin", "events.csv", "correlators.json", "msd.json", "profiles.bin"]
            .iter()
            .filter(|f| dir.join(f).exists())
            .map(|f| (f.to_string(), std::fs::read(dir.join(f)).unwrap()))
            .collect();
    // The checkpoint state without the wall-clock times.
    let mut cp: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("checkpoint.json")).unwrap()).unwrap();
    for wall in WALL_TIME_FIELDS {
        cp[wall] = serde_json::Value::Null;
    }
    cp["prep"]["seconds"] = serde_json::Value::Null;
    v.push(("checkpoint".into(), serde_json::to_vec(&cp).unwrap()));
    v
}

/// A fresh scratch directory (per process: test binaries of other checkouts
/// may run at the same time).
fn scratch(tag: &str) -> std::path::PathBuf {
    let base = std::env::temp_dir().join(format!("rf_restart_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    base
}

/// Run `input` until production has written its first block of series
/// rows, then raise the stop flag: a checkpoint in mid-production.
fn run_to_midpoint(input: &Input, base: &Path) {
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = Arc::clone(&stop);
    let series = base.join(&input.output).join("series.bin");
    let watcher = std::thread::spawn(move || {
        while !s2.load(Ordering::Relaxed) {
            if std::fs::metadata(&series).is_ok_and(|m| m.len() > 0) {
                s2.store(true, Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    });
    let done = run(input, base, &stop).unwrap().finished;
    stop.store(true, Ordering::Relaxed);
    watcher.join().unwrap();
    assert!(!done, "the run finished before the stop flag was raised");
    assert!(base.join(&input.output).join("checkpoint.json").exists());
}

/// A stop flag raised `ms` milliseconds after the preparation of the run
/// in `dir` is done (a stop during the preparation discards it, so a
/// preparation longer than `ms` would never finish).
fn stop_later(dir: &Path, ms: u64) -> (Arc<AtomicBool>, std::thread::JoinHandle<()>) {
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = Arc::clone(&stop);
    let prepared = dir.join("series.json"); // written after the preparation
    let h = std::thread::spawn(move || {
        while !prepared.exists() && !s2.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        std::thread::sleep(std::time::Duration::from_millis(ms));
        s2.store(true, Ordering::Relaxed);
    });
    (stop, h)
}

fn never() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

#[test]
fn an_interrupted_run_continues_bit_for_bit() {
    let hex = r#""BoxShape": [1, 1, 3],
        "Hex": {"Slabs": 6, "Flux": 0.02, "Bins": 12, "ProfileStride": 0.05, "BlockTime": 1.0},"#;
    for (integ, extra) in [("\"Rotor\"", ""), ("\"Rattle\"", ""), ("\"Rattle\"", hex)] {
        let tag = format!("{}{}", integ.trim_matches('"'), if extra.is_empty() { "" } else { "_hex" });
        let base = scratch(&tag);
        let never = Arc::new(AtomicBool::new(false));
        assert!(run(&input("whole", integ, extra), &base, &never).unwrap().finished);
        // Interrupt three times at arbitrary moments, then finish.
        let mut pieces = 0;
        loop {
            let (stop, h) = stop_later(&base.join("pieces"), 150);
            let done = run(&input("pieces", integ, extra), &base, &stop).unwrap().finished;
            h.join().unwrap();
            pieces += 1;
            if done {
                break;
            }
        }
        assert!(pieces >= 2, "{tag}: the run was never interrupted");
        let (a, b) = (files(&base.join("whole")), files(&base.join("pieces")));
        assert_eq!(a.len(), b.len());
        if !extra.is_empty() {
            assert!(a.iter().any(|(n, x)| n == "profiles.bin" && x.len() == 12 * (2 + 12 * 6) * 8), "{tag}: profile rows");
        }
        for ((name, x), (_, y)) in a.iter().zip(&b) {
            assert!(x == y, "{tag}: {name} differs after {pieces} pieces");
        }
    }
}

const HEX: &str = r#""BoxShape": [1, 1, 3],
        "Hex": {"Slabs": 6, "Flux": 0.02, "Bins": 12, "ProfileStride": 0.05, "BlockTime": 1.0},"#;

/// A crash after a checkpoint: the output files ran ahead of it (here: to
/// the end of the run). Restarting from that checkpoint truncates them and
/// reproduces the unbroken run.
#[test]
fn a_restart_from_an_older_checkpoint_reproduces_the_unbroken_run() {
    for (tag, extra) in [("crash_rattle", ""), ("crash_rattle_hex", HEX)] {
        let base = scratch(tag);
        assert!(run(&input("whole", "\"Rattle\"", extra), &base, &never()).unwrap().finished);
        let crash = input("crash", "\"Rattle\"", extra);
        let dir = base.join("crash");
        run_to_midpoint(&crash, &base);
        std::fs::copy(dir.join("checkpoint.json"), base.join("old_checkpoint.json")).unwrap();
        assert!(run(&crash, &base, &never()).unwrap().finished);
        std::fs::copy(base.join("old_checkpoint.json"), dir.join("checkpoint.json")).unwrap();
        assert!(run(&crash, &base, &never()).unwrap().finished);
        let (a, b) = (files(&base.join("whole")), files(&dir));
        assert_eq!(a.len(), b.len());
        for ((name, x), (_, y)) in a.iter().zip(&b) {
            assert!(x == y, "{tag}: {name} differs after the restart from an old checkpoint");
        }
    }
}

/// A corrupt checkpoint (e.g. empty after a node crash) falls back to
/// `checkpoint.prev.json`.
#[test]
fn a_corrupt_checkpoint_falls_back_to_the_previous_one() {
    let base = scratch("corrupt");
    assert!(run(&input("whole", "\"Rattle\"", ""), &base, &never()).unwrap().finished);
    let inp = input("broken", "\"Rattle\"", "");
    let dir = base.join("broken");
    run_to_midpoint(&inp, &base);
    run_to_midpoint(&inp, &base);
    assert!(dir.join("checkpoint.prev.json").exists());
    std::fs::write(dir.join("checkpoint.json"), "").unwrap();
    assert!(run(&inp, &base, &never()).unwrap().finished);
    let (a, b) = (files(&base.join("whole")), files(&dir));
    for ((name, x), (_, y)) in a.iter().zip(&b) {
        assert!(x == y, "{name} differs after the fallback");
    }
}

/// Deleting checkpoint.json starts the run over, even when an older
/// `checkpoint.prev.json` is left: the fallback applies only when a
/// `checkpoint.tmp` shows that a checkpoint write was interrupted.
#[test]
fn a_deleted_checkpoint_starts_over_unless_a_write_was_interrupted() {
    let base = scratch("deleted");
    let inp = input("del", "\"Rattle\"", "");
    let dir = base.join("del");
    run_to_midpoint(&inp, &base);
    run_to_midpoint(&inp, &base);
    assert!(dir.join("checkpoint.prev.json").exists());
    // A crash between the two renames: checkpoint.json gone, tmp present.
    let prev_step = |d: &Path| -> u64 {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(d.join("checkpoint.prev.json")).unwrap()).unwrap();
        v["step"].as_u64().unwrap()
    };
    let step = prev_step(&dir);
    std::fs::copy(dir.join("checkpoint.json"), dir.join("checkpoint.tmp")).unwrap();
    std::fs::remove_file(dir.join("checkpoint.json")).unwrap();
    let mut other = input("del", "\"Rattle\"", "");
    other.seed += 1;
    let err = run(&other, &base, &never()).err().expect("the fallback checkpoint belongs to another input");
    assert!(err.contains("checkpoint.prev.json"), "{err}");
    assert_eq!(prev_step(&dir), step);
    // No tmp: a deleted checkpoint.json means start over, here with
    // another seed, which a fallback to checkpoint.prev.json would refuse.
    std::fs::remove_file(dir.join("checkpoint.tmp")).unwrap();
    let r = run(&other, &base, &never());
    assert!(r.as_ref().is_ok_and(|o| o.finished), "{:?}", r.err());
}

/// A checkpoint written before this version (no `events_bytes`, timing,
/// momentum or equilibration fields; `Production.Time` in the hash) still
/// continues the run, and the output equals an unbroken run.
#[test]
fn a_checkpoint_from_the_previous_version_still_loads() {
    let base = scratch("legacy");
    assert!(run(&input("whole", "\"Rattle\"", ""), &base, &never()).unwrap().finished);
    let inp = input("old", "\"Rattle\"", "");
    let dir = base.join("old");
    run_to_midpoint(&inp, &base);
    let mut cp: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("checkpoint.json")).unwrap()).unwrap();
    let obj = cp.as_object_mut().unwrap();
    for new in [
        "events_bytes",
        "equilibration_step",
        "production_time",
        "equilibration_wall_seconds",
        "production_wall_seconds",
        "max_abs_momentum",
    ] {
        assert!(obj.remove(new).is_some(), "{new} is not in the checkpoint");
    }
    // The old hash: FNV-1a of the input without label, output and
    // checkpoint interval, but with `Production.Time`.
    let mut canonical = inp.clone();
    canonical.label.clear();
    canonical.output.clear();
    canonical.checkpoint_every = 0.0;
    let text = serde_json::to_string(&canonical).unwrap();
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    obj.insert("input_hash".into(), hash.into());
    std::fs::write(dir.join("checkpoint.json"), serde_json::to_vec(&cp).unwrap()).unwrap();
    std::fs::remove_file(dir.join("checkpoint.prev.json")).ok();
    assert!(run(&inp, &base, &never()).unwrap().finished);
    // The checkpoint is left out: max_abs_momentum restarts from the old
    // checkpoint, which did not track it.
    let (a, b) = (files(&base.join("whole")), files(&dir));
    assert_eq!(a.len(), b.len());
    for ((name, x), (_, y)) in a.iter().zip(&b).filter(|((n, _), _)| n != "checkpoint") {
        assert!(x == y, "{name} differs after resuming from a previous-version checkpoint");
    }
}

/// An output file shorter than the checkpoint says is refused.
#[test]
fn a_truncated_output_file_is_an_error() {
    let base = scratch("truncated");
    let inp = input("cut", "\"Rattle\"", "");
    run_to_midpoint(&inp, &base);
    let series = base.join("cut").join("series.bin");
    let len = std::fs::metadata(&series).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&series).unwrap().set_len(len - 8).unwrap();
    let err = run(&inp, &base, &never()).err().expect("a truncated series.bin must be refused");
    assert!(err.contains("series.bin"), "{err}");
}

/// A stop requested during the preparation ends the run without a
/// checkpoint (the rerun repeats the deterministic preparation).
#[test]
fn a_stop_during_the_preparation_writes_no_checkpoint() {
    let base = scratch("prep_stop");
    let stop = Arc::new(AtomicBool::new(true));
    let o = run(&input("prep", "\"Rattle\"", ""), &base, &stop).unwrap();
    assert!(!o.finished);
    assert!(!base.join("prep").join("checkpoint.json").exists());
}

/// Run `input` to the end, raising the stop flag every `ms` milliseconds;
/// returns the checkpoint after each interrupted piece.
fn run_in_pieces(input: &Input, base: &Path, ms: u64) -> Vec<serde_json::Value> {
    let mut states = Vec::new();
    loop {
        let (stop, h) = stop_later(&base.join(&input.output), ms);
        let done = run(input, base, &stop).unwrap().finished;
        h.join().unwrap();
        if done {
            return states;
        }
        let cp = base.join(&input.output).join("checkpoint.json");
        if cp.exists() {
            states.push(serde_json::from_slice(&std::fs::read(cp).unwrap()).unwrap());
        }
    }
}

fn series_times(dir: &Path) -> Vec<f64> {
    let bytes = std::fs::read(dir.join("series.bin")).unwrap();
    let row = 33 * 8;
    bytes.chunks(row).map(|r| f64::from_le_bytes(r[..8].try_into().unwrap())).collect()
}

/// `EquilibrationTime`: interrupted (also during the equilibration) and
/// continued bit for bit; nothing from the equilibration is in the output.
#[test]
fn an_equilibration_is_interruptible_and_not_sampled() {
    let eq = r#"{"Time": 12.0, "Ensemble": "Nve", "RestoreEvery": 1.0, "EquilibrationTime": 3.0}"#;
    let make = |out: &str| input_with(out, "\"Rattle\"", "", eq);
    let base = scratch("equilibration");
    assert!(run(&make("whole"), &base, &never()).unwrap().finished);
    let states = run_in_pieces(&make("pieces"), &base, 100);
    let in_eq = states
        .iter()
        .filter(|c| c["step"] == 0 && c["equilibration_step"].as_u64().unwrap() < 15_000)
        .count();
    assert!(states.len() >= 3 && in_eq >= 1, "{} interruptions, {in_eq} in the equilibration", states.len());
    let (a, b) = (files(&base.join("whole")), files(&base.join("pieces")));
    assert_eq!(a.len(), b.len());
    for ((name, x), (_, y)) in a.iter().zip(&b) {
        assert!(x == y, "{name} differs after {} pieces", states.len());
    }
    // Sampling starts at t = 0: 120 rows at t = 0.1, 0.2, ..., 12.
    let t = series_times(&base.join("whole"));
    assert_eq!(t.len(), 120);
    assert!((t[0] - 0.1).abs() < 1e-12 && (t[119] - 12.0).abs() < 1e-9, "{} .. {}", t[0], t[119]);
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(base.join("whole").join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["equilibration_steps"], 15_000);
    assert_eq!(summary["steps"], 60_000);
    let wall = |k: &str| summary[k].as_f64().unwrap();
    assert!(wall("production_wall_seconds") > 0.0 && wall("equilibration_wall_seconds") > 0.0);
    assert!(wall("production_wall_seconds") + wall("equilibration_wall_seconds") <= wall("wall_seconds"));
    assert!(wall("us_per_molecule_step_production") < wall("us_per_molecule_step"));
    assert!(wall("max_abs_momentum") < 1e-10, "momentum {}", wall("max_abs_momentum"));
}

/// Raising `Production.Time` extends a finished run bit for bit; lowering
/// it below the steps done, or changing the physics, is refused.
#[test]
fn a_finished_run_can_be_extended() {
    for (tag, extra) in [("extend_rattle", ""), ("extend_rattle_hex", HEX)] {
        let base = scratch(tag);
        assert!(run(&input("whole", "\"Rattle\"", extra), &base, &never()).unwrap().finished);
        let mut short = input("ext", "\"Rattle\"", extra);
        short.production.time = 6.0;
        assert!(run(&short, &base, &never()).unwrap().finished);
        let long = input("ext", "\"Rattle\"", extra);
        assert!(run(&long, &base, &never()).unwrap().finished);
        // msd.json is left out: its block levels follow the original
        // `Time` (stored in the checkpoint), so it may differ from a run
        // that was long from the start. The checkpoint holds that
        // original time too.
        let pick = |dir: &Path| -> Vec<(String, Vec<u8>)> {
            ["series.bin", "modes.bin", "events.csv", "profiles.bin", "correlators.json"]
                .iter()
                .filter(|f| dir.join(f).exists())
                .map(|f| (f.to_string(), std::fs::read(dir.join(f)).unwrap()))
                .collect()
        };
        let (a, b) = (pick(&base.join("whole")), pick(&base.join("ext")));
        assert_eq!(a.len(), b.len());
        for ((name, x), (_, y)) in a.iter().zip(&b) {
            assert!(x == y, "{tag}: {name} differs after the extension");
        }
        let summary: serde_json::Value =
            serde_json::from_slice(&std::fs::read(base.join("ext").join("summary.json")).unwrap()).unwrap();
        assert_eq!(summary["finished"], true);
        assert_eq!(summary["steps"], 60_000);
        let err = run(&short, &base, &never()).err().expect("a shorter Time must be refused");
        assert!(err.contains("fewer than"), "{err}");
        let mut other = input("ext", "\"Rattle\"", extra);
        other.seed += 1;
        assert!(run(&other, &base, &never()).err().unwrap().contains("another input"));
        let mut other = input("ext", "\"Rattle\"", extra);
        other.dt = 1e-4;
        assert!(run(&other, &base, &never()).err().unwrap().contains("another input"));
    }
}

/// `SegmentTime`: the last snapshot of `correlators_segments.bin` is the
/// final `correlators.json`; an interrupted run writes the same file.
#[test]
fn correlator_segments_rebuild_the_correlators_and_survive_restarts() {
    let base = scratch("segments");
    let make = |out: &str| -> Input {
        let mut i = input(out, "\"Rattle\"", "");
        i.sampling.segment_time = 1.0;
        i
    };
    assert!(run(&make("whole"), &base, &never()).unwrap().finished);
    let states = run_in_pieces(&make("pieces"), &base, 150);
    assert!(states.len() >= 2, "only {} interruptions", states.len());
    let read = |d: &str, f: &str| std::fs::read(base.join(d).join(f)).unwrap();
    assert!(
        read("whole", "correlators_segments.bin") == read("pieces", "correlators_segments.bin"),
        "correlators_segments.bin differs after {} interruptions",
        states.len()
    );

    let layout: serde_json::Value = serde_json::from_slice(&read("whole", "correlators_segments.json")).unwrap();
    let corr: serde_json::Value = serde_json::from_slice(&read("whole", "correlators.json")).unwrap();
    let cols = layout["columns"].as_u64().unwrap() as usize;
    let c = layout["channels"].as_array().unwrap().len();
    let lags: Vec<f64> = layout["lags"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let bytes = read("whole", "correlators_segments.bin");
    let rows: Vec<Vec<f64>> = bytes
        .chunks(cols * 8)
        .map(|r| r.chunks(8).map(|x| f64::from_le_bytes(x.try_into().unwrap())).collect())
        .collect();
    assert_eq!(rows.len(), 12);
    let last = rows.last().unwrap();
    assert_eq!(last[0] as u64, 60_000, "step of the last snapshot");
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1e-300);
    let samples = last[2];
    assert_eq!(samples as u64, corr["samples"].as_u64().unwrap());
    let sums = &last[21..21 + c];
    for (s, m) in sums.iter().zip(corr["means"].as_array().unwrap()) {
        assert!(close(s / samples, m.as_f64().unwrap()));
    }
    let mut rebuilt = Vec::new();
    for (k, lag) in lags.iter().enumerate() {
        let at = 21 + c + k * (1 + c);
        if last[at] > 0.0 {
            rebuilt.push((*lag, last[at + 1..at + 1 + c].iter().map(|s| s / last[at]).collect::<Vec<f64>>()));
        }
    }
    let stored = corr["lags_and_values"].as_array().unwrap();
    assert_eq!(rebuilt.len(), stored.len());
    for ((lag, v), s) in rebuilt.iter().zip(stored) {
        assert!(close(*lag, s[0].as_f64().unwrap()));
        for (a, b) in v.iter().zip(s[1].as_array().unwrap()) {
            assert!(close(*a, b.as_f64().unwrap()), "lag {lag}: {a} vs {b}");
        }
    }
    // The flux integrals of the last snapshot are those of the last series row.
    let series = read("whole", "series.bin");
    let tail: Vec<f64> = series[series.len() - 33 * 8..].chunks(8).map(|x| f64::from_le_bytes(x.try_into().unwrap())).collect();
    assert_eq!(&last[3..21], &tail[15..33]);
}
