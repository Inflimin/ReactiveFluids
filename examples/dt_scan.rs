//! Timestep scan: energy conservation of NVE runs from one prepared state.
//!
//! cargo run --release --example dt_scan -- <integrator: rotor|rattle> <N> <rho> <t_run> <dt...>
//!
//! Prepares N molecules at kT = 1 and density rho (equilibrium dimer
//! number of the dilute gas inserted, 100 tau Langevin at dt = 1e-4),
//! then runs NVE for t_run at each dt from the same state and prints the
//! rms energy fluctuation and the linear drift per molecule, the number
//! of steps per second and the cost in microseconds per molecule-step.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use reactivefluids::engine::{Engine, Integrator, Molecules};
use reactivefluids::forces::ForceField;
use reactivefluids::init;
use reactivefluids::potential::{Params, Patchy};
use reactivefluids::space::Space;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let integ = match a[1].as_str() {
        "rotor" => Integrator::Rotor,
        "rattle" => Integrator::Rattle,
        s => panic!("integrator {s}"),
    };
    let n: usize = a[2].parse().unwrap();
    let rho: f64 = a[3].parse().unwrap();
    let t_run: f64 = a[4].parse().unwrap();
    let dts: Vec<f64> = a[5..].iter().map(|x| x.parse().unwrap()).collect();
    let k = 2.691_658;
    let nm = (-1.0 + (1.0 + 8.0 * k * rho).sqrt()) / (4.0 * k);
    let dimers = ((rho - nm) / 2.0 * n as f64 / rho).round() as usize;
    let model = Patchy::new(Params::default());
    let space = Space::cube((n as f64 / rho).cbrt());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let (s, u) = init::random_gas(&model, &space, n, dimers, 1.0, &mut rng).unwrap();
    let (v, w) = init::maxwell(&u, 0.25, 1.0, &mut rng);
    let mol = Molecules::from_sites(space, &s, &u, v, w, 0.25, 0.5);
    let ff = ForceField { model, offset: 0.5 };
    let mut e = Engine::new(mol, ff, Integrator::Rotor, 0.5);
    for _ in 0..1_000_000 {
        e.step_langevin(1e-4, 1.0, 1.0, &mut rng);
    }
    let prepared = e.molecules().clone();
    println!("# N {n} rho {rho} L {:.3} dimers_inserted {dimers} integrator {integ:?}", space.l[0]);
    println!("# dt steps rms_dE_per_N drift_per_N_per_1000tau max_abs_dE_per_N T_kin steps_per_s us_per_molstep mean_dimers_r<0.8");
    for dt in dts {
        let mut e = Engine::new(prepared.clone(), ff, integ, 0.5);
        let e0 = e.total_energy();
        let steps = (t_run / dt).round() as usize;
        let every = (0.1 / dt).round().max(1.0) as usize;
        let (mut sq, mut cnt, mut mx) = (0.0, 0.0, 0.0_f64);
        let (mut st, mut sy, mut stt, mut sty) = (0.0, 0.0, 0.0, 0.0);
        let mut tk = 0.0;
        let mut nd = 0.0;
        let start = Instant::now();
        for s in 1..=steps {
            e.step::<false>(dt);
            if s % every == 0 {
                let de = (e.total_energy() - e0) / n as f64;
                let t = s as f64 * dt;
                sq += de * de;
                cnt += 1.0;
                mx = mx.max(de.abs());
                st += t;
                sy += de;
                stt += t * t;
                sty += t * de;
                nd += e.forces.short.iter().filter(|p| p.r2 < 0.64).count() as f64;
                let m = e.molecules();
                tk += 2.0 * (m.kinetic_translational() + m.kinetic_rotational()) / m.dof() as f64;
            }
        }
        let secs = start.elapsed().as_secs_f64();
        let slope = (cnt * sty - st * sy) / (cnt * stt - st * st);
        println!(
            "{dt:e} {steps} {:.3e} {:.3e} {:.3e} {:.4} {:.0} {:.4} {:.3}",
            (sq / cnt).sqrt(),
            slope * 1000.0,
            mx,
            tk / cnt,
            steps as f64 / secs,
            secs / (steps as f64 * n as f64) * 1e6,
            nd / cnt
        );
    }
}
