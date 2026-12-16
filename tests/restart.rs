//! A run stopped by a signal and continued from its checkpoint ends in
//! exactly the state (and writes exactly the output) of an unbroken run.

use reactivefluids::run::{Input, run};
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

#[test]
fn an_interrupted_run_continues_bit_for_bit() {
    let hex = r#""BoxShape": [1, 1, 3],
        "Hex": {"Slabs": 6, "Flux": 0.02, "Bins": 12, "ProfileStride": 0.05, "BlockTime": 1.0},"#;
    for (integ, extra) in [("\"Rotor\"", ""), ("\"Rattle\"", ""), ("\"Rattle\"", hex)] {
        let tag = format!("{}{}", integ.trim_matches('"'), if extra.is_empty() { "" } else { "_hex" });
        let base = std::env::temp_dir().join(format!("rf_restart_{tag}"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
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
