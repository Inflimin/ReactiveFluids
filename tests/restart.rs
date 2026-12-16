//! A run stopped by a signal and continued from its checkpoint ends in
//! exactly the state (and writes exactly the output) of an unbroken run;
//! so does a run restarted from an older checkpoint after a crash. Damaged
//! output is refused rather than silently continued.

use reactivefluids::run::{Input, run};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn input(out: &str, integrator: &str, extra: &str) -> Input {
    serde_json::from_str(&format!(
        r#"{{
        "Potential": {{"eps_b": 9.2444, "sigma_b": 0.534539, "r_h": 0.85, "u_h": -0.09,
                       "theta_max_deg": 27.0, "dtheta_deg": 3.0, "r_cut": 2.5}},
        "Integrator": {integrator},
        "N": 120, "Density": 0.05, "Temperature": 1.0, "Dimers": 12, "Seed": 3,
        "Dt": 2e-4,
        "Preparation": {{"LangevinTime": 2.0}},
        "Production": {{"Time": 12.0, "Ensemble": "Nve", "RestoreEvery": 1.0}},
        "Sampling": {{"ObserveStride": 0.01, "SeriesStride": 0.1, "KineticsStride": 0.002,
                      "MsdStride": 0.05, "ModesStride": 0.1, "Modes": [1], "Correlator": [8, 2, 8]}},
        {extra}
        "Output": "{out}"
    }}"#
    ))
    .unwrap()
}

fn files(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> =
        ["series.bin", "modes.bin", "events.csv", "correlators.json", "msd.json", "profiles.bin"]
            .iter()
            .filter(|f| dir.join(f).exists())
            .map(|f| (f.to_string(), std::fs::read(dir.join(f)).unwrap()))
            .collect();
    // The checkpoint state without the wall-clock time.
    let mut cp: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("checkpoint.json")).unwrap()).unwrap();
    cp["wall_seconds"] = serde_json::Value::Null;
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
            if std::fs::metadata(&series).map(|m| m.len() > 0).unwrap_or(false) {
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
            let stop = Arc::new(AtomicBool::new(false));
            let s2 = Arc::clone(&stop);
            let h = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(150));
                s2.store(true, Ordering::Relaxed);
            });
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
