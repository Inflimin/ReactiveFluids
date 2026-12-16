# ReactiveFluids

Molecular dynamics of a reversibly dimerising fluid, `2A <=> A2`. Each
molecule is a rigid linear rotor (mass `M = 1`, moment of inertia `I = 1/4`)
carrying one interaction site `s = X - a u` a distance `a = 1/2` behind its
centre of mass. Two sites interact through the single-bond patchy
Lennard-Jones potential of T. J. H. Vlugt (docs/DERIVATIONS.md §1):

```
u_ij = U0(r) + g(c_i) g(c_j) [Ub(r) - U0(r)]
```

`U0` is LJ truncated and shifted at `r_c = 2.5`, `Ub` a double well (inner bond
well, barrier of height `u_h` at `r_h = 0.85`), and `g` a smooth patch factor
(patch edge 24-30 degrees), so a molecule can form at most one bond and no
trimers exist. The program `rfmd` integrates the equations of motion (rigid
rotor, or the equivalent RATTLE/LINCS dumbbell), tracks which molecules are
bonded and every association and dissociation event, and records the energy
current, the molecular pressure tensor and the dimer mass flux, from which
the thermal conductivity (frozen, equilibrium and reactive parts), viscosity
and diffusion coefficients follow by Green-Kubo or Einstein-Helfand. A
heat-exchange NEMD mode (HEX) measures the conductivity at finite reaction
rate directly.

**Research question.** How do reaction equilibrium and reaction kinetics
separately affect transport (thermal conductivity, viscosity, diffusion)? A
family of potentials (`data/family_geometry.json`, members B6.5-B13 and B20)
varies the barrier height, and with it the reaction rate, while the
equilibrium constant is held fixed at `K(T = 1) = 2.691658`.

## Documentation

| file | contents |
|---|---|
| [docs/DERIVATIONS.md](docs/DERIVATIONS.md) | model, integrators, observables, chemistry and transport formulas |
| [docs/INPUT_OUTPUT.md](docs/INPUT_OUTPUT.md) | every input field, every output file and column, exit codes |
| [docs/CAMPAIGN.md](docs/CAMPAIGN.md) | building, submitting and monitoring a campaign on DelftBlue |
| [docs/PILOT_RESULTS.md](docs/PILOT_RESULTS.md) | pilot runs: timestep, MD against MC, density screen, with provenance |

## Requirements

* Rust: `hpc/build.sh` and `Cargo.toml` (`rust-version`) state Rust >= 1.87.
  The code uses `if let ... && ...` chains, which became stable in Rust 1.88,
  so 1.88 or newer is the safe choice. Tested here with rustc 1.97 only.
* Python 3 with numpy, for the analysis tools in `tools/` and the campaign
  scripts in `hpc/`.

## Build and test

```bash
cargo build --release            # target/release/rfmd
hpc/build.sh                     # cluster build: hpc/bin/rfmd plus a provenance record
cargo test --release             # unit and integration tests
```

On a shared machine, limit the parallel jobs with `-j 2`. Python self-tests,
where present, are the files `tools/test_*.py` (run them with `python3 -I`);
`hpc/test_worker.sh` tests the batch scripts end to end.

## Quick start

From the repository root:

```bash
cargo run --release --bin rfmd -- examples/inputs/smoke.json
python3 -I tools/analyse.py examples/inputs/out
```

The first command builds `rfmd` and runs the example: 256 molecules of member
B7 at `rho = 0.02`, `T = 1`, RATTLE, 20 time units of preparation and 200 of
NVE production (about half a minute of wall time on one core). The output
directory `Output` is taken relative to the directory of the input file, so
the results go to `examples/inputs/out/` (ignored by git). The second command
prints statics, kinetics, structure and Green-Kubo transport. A second
`rfmd` call with the same input finds the finished checkpoint and does
nothing; delete `examples/inputs/out/` to start again.

For campaigns (many runs from one specification, on a cluster) see
[docs/CAMPAIGN.md](docs/CAMPAIGN.md).

## Repository layout

```
src/            the library and the rfmd binary (src/bin/rfmd.rs)
  potential.rs    pair potential, energies and analytic gradients
  forces.rs       force pass over the neighbour list
  neighbor.rs     Verlet neighbour list (cell list build)
  engine.rs       molecules, integrators (rotor, RATTLE, LINCS), Langevin, CSVR, observables
  kinetics.rs     dimer definitions (geometric, core, bound) and reaction events
  correlator.rs   multi-tau time correlators
  order_n.rs      order-n mean squared displacement
  nemd.rs         heat-exchange NEMD and slab profiles
  run.rs          input, preparation, production, output, checkpoints
  init.rs, space.rs, vec3.rs
tests/          integrators.rs, pair_reference.rs, restart.rs
examples/       dt_scan.rs (timestep scan); inputs/smoke.json (example input)
tools/          analysis (analyse.py, hex.py, brokaw.py) and the model in Python
                (patchy.py, retune.py, make_pair_reference.py)
hpc/            campaign expansion, packing, cost estimate, Slurm scripts, status
campaigns/      campaign specifications (christmas2026.json)
data/           the barrier family (family_geometry.json, family_thermo.json) and logs
reference/      Vlugt's Fortran potential and the pair reference table for the tests
docs/           see the table above
```

## Attribution and licence

The pair potential and its parameters are due to T. J. H. Vlugt; his
Fortran implementation is in `reference/thijs_fortran/` (`patchpotential.f`)
and the tests check the Rust implementation against it.

Licence: `Cargo.toml` declares `license = "MIT"`, but the repository has no
LICENSE file yet.
