//! The Rust potential against two independent references
//! (`reference/pair_reference.csv`, from `tools/make_pair_reference.py`):
//! Thijs's unmodified Fortran energy, and the complex-step gradients of
//! the independent Python implementation; for the default parameters and,
//! from `reference/pair_reference_family.csv` (`--family`), for every
//! member of the barrier family.

use reactivefluids::potential::{Params, Patchy, TWO_SIXTH};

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

// ----------------------------------------------------------------------
// The barrier family (data/family_geometry.json)
// ----------------------------------------------------------------------
//
// The members share K(T = 1), tuned with the Python implementation
// (tools/patchy.py, tools/retune.py). That the MD samples the same
// equilibrium for every member rests on Rust == Python for each member's
// parameters, which `reference/pair_reference_family.csv`
// (`tools/make_pair_reference.py --family`) checks.

/// One family member: name, parameters, and the curvatures the family
/// file records.
struct Member {
    name: String,
    params: Params,
    alphas: (f64, f64),
}

fn family() -> Vec<Member> {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/data/family_geometry.json"))
        .expect("data/family_geometry.json");
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Member {
            name: row["name"].as_str().unwrap().to_string(),
            params: serde_json::from_value(row["params"].clone()).unwrap(),
            alphas: (row["alpha1"].as_f64().unwrap(), row["alpha2"].as_f64().unwrap()),
        })
        .collect()
}

/// The rows of the family reference: `(member, values)`, the values in
/// the column order of `pair_reference.csv`.
fn family_rows() -> Vec<(String, Vec<f64>)> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/pair_reference_family.csv");
    let text = std::fs::read_to_string(path).expect("reference/pair_reference_family.csv (run tools/make_pair_reference.py --family)");
    text.lines()
        .skip(1)
        .map(|l| {
            let (name, rest) = l.split_once(',').unwrap();
            (name.to_string(), rest.split(',').map(|x| x.trim().parse().unwrap()).collect())
        })
        .collect()
}

#[test]
fn every_family_member_builds_with_the_recorded_curvatures() {
    let members = family();
    assert!(members.len() >= 9, "{} members", members.len());
    for m in &members {
        // Patchy::new panics on parameters that are not a double well.
        let model = Patchy::new(m.params);
        let (a1, a2) = model.alphas();
        let err = (a1 - m.alphas.0).abs().max((a2 - m.alphas.1).abs());
        eprintln!("{:>5}: alpha1 {a1:.12} alpha2 {a2:.12}  |alpha - family| {err:.1e}", m.name);
        assert!(err < 1e-10, "{}: alphas ({a1}, {a2}) vs family {:?}", m.name, m.alphas);
    }
}

#[test]
fn the_double_well_of_every_family_member_is_c2_at_every_join() {
    for m in &family() {
        let model = Patchy::new(m.params);
        let h = 1e-6;
        let curv = |r: f64| (model.ub(r + h).1 - model.ub(r - h).1) / (2.0 * h);
        // Curvature scale of the inner well, the stiffest part.
        let k_b = 72.0 * m.params.eps_b / (model.r_b() * model.r_b());
        for (r, value) in [
            (model.r_b(), -m.params.eps_b),
            (m.params.r_h, m.params.u_h),
            (TWO_SIXTH, -1.0 - model.e_shift),
        ] {
            let (lo, hi) = (model.ub(r - 1e-12), model.ub(r + 1e-12));
            assert!((lo.0 - value).abs() < 1e-9 && (hi.0 - value).abs() < 1e-9, "{}: value at {r}", m.name);
            assert!(lo.1.abs() < 1e-7 && hi.1.abs() < 1e-7, "{}: slope at {r}: {} {}", m.name, lo.1, hi.1);
            // One-sided curvatures extrapolated linearly to the join.
            let side = |s: f64| 2.0 * curv(r + s * 2.0 * h) - curv(r + s * 4.0 * h);
            let (cl, cr) = (side(-1.0), side(1.0));
            assert!((cl - cr).abs() < 1e-5 * k_b, "{}: curvature at {r}: {cl} {cr}", m.name);
        }
    }
}

#[test]
fn every_family_member_matches_the_fortran_and_python_references() {
    let members = family();
    let rows = family_rows();
    let mut overall = (0.0_f64, 0.0_f64, 0.0_f64);
    for m in &members {
        let model = Patchy::new(m.params);
        let mine: Vec<&Vec<f64>> = rows.iter().filter(|(n, _)| *n == m.name).map(|(_, r)| r).collect();
        assert!(mine.len() >= 500, "{}: {} reference rows", m.name, mine.len());
        let (mut worst_f, mut worst_p, mut worst_g) = (0.0_f64, 0.0_f64, 0.0_f64);
        for r in mine {
            let (u, t) = model.pair(v3(r, 0), v3(r, 3), v3(r, 6));
            // `energy` (no gradients) is the same sum.
            assert!((u - model.energy(v3(r, 0), v3(r, 3), v3(r, 6))).abs() <= 1e-14 * (1.0 + u.abs()));
            worst_f = worst_f.max((u - r[9]).abs() / (1.0 + r[9].abs()));
            worst_p = worst_p.max((u - r[10]).abs() / (1.0 + r[10].abs()));
            let reference = [v3(r, 11), v3(r, 14), v3(r, 17)];
            let scale = 1.0 + reference.iter().flatten().fold(0.0_f64, |a, x| a.max(x.abs()));
            for (a, b) in [t.grad_d, t.grad_ni, t.grad_nj].iter().flatten().zip(reference.iter().flatten()) {
                worst_g = worst_g.max((a - b).abs() / scale);
            }
        }
        eprintln!(
            "{:>5}: worst relative error  U vs Fortran {worst_f:.2e}  U vs Python {worst_p:.2e}  gradient {worst_g:.2e}",
            m.name
        );
        overall = (overall.0.max(worst_f), overall.1.max(worst_p), overall.2.max(worst_g));
    }
    // Every row belongs to a member of the family file.
    assert!(rows.iter().all(|(n, _)| members.iter().any(|m| m.name == *n)));
    let (f, p, g) = overall;
    assert!(f < 1e-11 && p < 1e-11 && g < 1e-11, "worst: Fortran {f:e}, Python {p:e}, gradient {g:e}");
}
