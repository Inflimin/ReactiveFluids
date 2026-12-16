//! `run()` refuses a kinetics configuration the force pass cannot serve,
//! before any simulation work (see `KineticsConfig::check`).

use reactivefluids::run::{Input, run};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// A small valid input with `kinetics` as its `Kinetics` section.
fn input(out: &str, kinetics: &str) -> Input {
    serde_json::from_str(&format!(
        r#"{{
        "Potential": {{"eps_b": 9.2444, "sigma_b": 0.534539, "r_h": 0.85, "u_h": -0.09,
                       "theta_max_deg": 27.0, "dtheta_deg": 3.0, "r_cut": 2.5}},
        "Integrator": "Rattle",
        "N": 40, "Density": 0.05, "Temperature": 1.0, "Dimers": 4, "Seed": 1,
        "Dt": 2.5e-4,
        "Preparation": {{"LangevinTime": 0.01}},
        "Production": {{"Time": 0.01, "Ensemble": "Nve"}},
        "Kinetics": {kinetics},
        "Output": "{out}"
    }}"#
    ))
    .unwrap()
}

#[test]
fn an_r_free_beyond_two_to_the_sixth_is_refused() {
    let base = std::env::temp_dir().join(format!("rf_kinetics_config_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let stop = Arc::new(AtomicBool::new(false));
    for (kinetics, what) in [
        (r#"{"RFree": 1.2}"#, "RFree = 1.2"),
        (r#"{"RCore": 0.9}"#, "RCore = 0.9"),
    ] {
        let Err(err) = run(&input("bad", kinetics), &base, &stop) else {
            panic!("invalid Kinetics {kinetics} accepted");
        };
        eprintln!("{kinetics}: {err}");
        assert!(err.contains("Kinetics") && err.contains("2^(1/6)") && err.contains(what), "{err}");
        // Refused before any state is written.
        assert!(!base.join("bad/checkpoint.json").exists());
    }
    let _ = std::fs::remove_dir_all(&base);
}
