//! The Rust potential against two independent references
//! (`reference/pair_reference.csv`, from `tools/make_pair_reference.py`):
//! Thijs's unmodified Fortran energy, and the complex-step gradients of
//! the independent Python implementation.

use reactivefluids::potential::{Params, Patchy};

fn rows() -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/reference/pair_reference.csv"))
        .expect("reference/pair_reference.csv (run tools/make_pair_reference.py)");
    text.lines()
        .skip(1)
        .map(|l| l.split(',').map(|x| x.trim().parse().unwrap()).collect())
        .collect()
}

fn v3(r: &[f64], at: usize) -> [f64; 3] {
    [r[at], r[at + 1], r[at + 2]]
}

#[test]
fn energies_match_the_fortran_and_python_references() {
    let m = Patchy::new(Params::default());
    let rows = rows();
    assert!(rows.len() >= 5000);
    let (mut worst_f, mut worst_p) = (0.0_f64, 0.0_f64);
    for r in &rows {
        let u = m.energy(v3(r, 0), v3(r, 3), v3(r, 6));
        worst_f = worst_f.max((u - r[9]).abs() / (1.0 + r[9].abs()));
        worst_p = worst_p.max((u - r[10]).abs() / (1.0 + r[10].abs()));
    }
    // Rounding only: inside the patch U = U0 + (Ub - U0) cancels terms of
    // up to U0(0.45) ~ 1e4, and the Fortran's pi has 15 digits.
    assert!(worst_f < 1e-11, "Fortran: {worst_f:e}");
    assert!(worst_p < 1e-11, "Python: {worst_p:e}");
}

#[test]
fn gradients_match_the_complex_step_reference() {
    let m = Patchy::new(Params::default());
    let mut worst = 0.0_f64;
    for r in &rows() {
        let (_, t) = m.pair(v3(r, 0), v3(r, 3), v3(r, 6));
        let reference = [v3(r, 11), v3(r, 14), v3(r, 17)];
        let mine = [t.grad_d, t.grad_ni, t.grad_nj];
        let scale = 1.0 + reference.iter().flatten().fold(0.0_f64, |a, x| a.max(x.abs()));
        for (a, b) in mine.iter().flatten().zip(reference.iter().flatten()) {
            worst = worst.max((a - b).abs() / scale);
        }
    }
    assert!(worst < 1e-11, "worst relative gradient error {worst:e}");
}
