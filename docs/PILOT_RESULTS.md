# Pilot results (December 2026)

All numbers below come from runs executed in the development container
(4 cores, x86-64). A *Provenance* line under each table
names the code version (the `git` field that `rfmd` writes into each run's
`summary.json`: `git describe --dirty` of the source tree at build time), the
run directories under `runs/` (not in git), the inputs that matter and the
analysis, as far as they could be traced afterwards; what could not be traced
is marked "provenance unknown". `runs/<campaign>/campaign.json` records the
commit at which `hpc/make_campaign.py` wrote the inputs. Errors are one
standard error from block averages unless stated otherwise. Reduced units:
`sigma_0 = epsilon_0 = k_B = 1`, molecule mass `M = 1`.

Nothing here is a production result. The purpose of the pilots is to choose the
state point, the integrator and timestep, and the run lengths of the Christmas
campaign (`campaigns/christmas2026.json`).

## 1. Integrator and timestep

Energy conservation in NVE, `N = 500`, `rho = 0.03`, `T = 1`, member B7.
`rms dE` is the root-mean-square deviation of the total energy per molecule from
its initial value.

| integrator | `dt` | run | `rms dE` per molecule | drift per 1000 tau |
|---|---|---|---|---|
| RATTLE | `2.5e-4` | 200 tau | `7.8e-4` | |
| RATTLE | `2.5e-4` | 2000 tau | `6.8e-4` | `6e-5` |
| RATTLE | `1.25e-4` | 200 tau | `2.4e-5` | |
| rotor | `1.25e-4` | 200 tau | `8e-5` | |
| rotor | `2.5e-4` | 200 tau | `3.4e-3` | `-1.6e-3` |
| either | `1e-3` | | unstable | |

*Provenance.* Output of `examples/dt_scan.rs` (`cargo run --release --example
dt_scan -- <rotor|rattle> 500 0.03 <t_run> <dt...>`), saved in
`runs/dtscan/*.txt` (written 14:38-14:49 UTC; the example was committed in
`e930132` at 14:48 UTC; exact binary version: provenance unknown, the files
record none). `dt_scan` uses `Params::default()`, i.e. the `patchpotential.f`
default (`eps_b = 9.2444`, `u_h = -0.0900`), not the family row B7
(`u_h = -0.090045`); 31 dimers inserted, 100 tau Langevin at `dt = 1e-4`,
seed 11. Rows 1, 3, 6 from `rattle.txt` (200 tau = 800000 / 1600000 steps),
row 2 from `long_rattle_2.5e-4.txt` (8000000 steps), row 4 from `rotor_b.txt`,
row 6 also from `rotor_a.txt`. Row 5 (rotor, `2.5e-4`): the values
`3.4e-3` and `-1.6e-3` are those of `long_rotor_2.5e-4.txt`, a **2000 tau**
run (8000000 steps); the 200 tau run in `rotor_a.txt` gives `rms dE` `4.3e-4`
and drift `-4.5e-3`. The run length in that row is therefore probably wrong
(not changed here).

The fluctuation is set by the steep angular wall at the patch edge (`theta_max`
with width `Delta theta = 3 degrees`). Both models have the same mass
distribution (`I = 1/4`), so the difference comes from the splitting: the rotor
applies torques as kicks around an exact free rotation, RATTLE moves the two
sites in Cartesian space and projects back onto the bond. We have not analysed
why the second is more accurate here; the measured numbers decide.

**Choice:** RATTLE dumbbells, `dt = 2.5e-4`. Cost with production sampling
0.08-0.10 microseconds per molecule-step (rotor 0.067-0.071).

*Provenance (cost).* `us_per_molecule_step` of `summary.json` (includes the
preparation). The rotor range is that of `runs/mdmc/n256_rotor_*` (0.0666,
0.0714; git `e93013284c21-dirty`); RATTLE gives 0.080-0.086 there and in
`runs/integ/rattle` (N = 256), 0.074-0.099 in `runs/density` (N = 2048,
rho = 0.01-0.03). Which runs the quoted range was taken from: provenance
unknown.

Both integrators are time reversible to rounding error
(`tests/integrators.rs::integrators_are_time_reversible`: position error
`3.5e-14`, orientation `7.5e-14` for RATTLE after 2000 steps forward and back).
Reproduced at `8777d79` with `cargo test --release -j 2 -- --nocapture`
(stderr: `Rattle: reversibility errors x 3.465e-14 u 7.489e-14`).

### Timestep bias in the bonded-pair energy

Mean energy of geometric dimer pairs (`r < 0.8`). The exact dilute value from
the pair integral is `-8.6784` with variance `0.666`.

| run | `<u_pair>` |
|---|---|
| rotor, 8 x 5000 tau, `dt = 1.25e-4` | `-8.6819 +- 0.0024` |
| RATTLE, 8 x 5000 tau, `dt = 2.5e-4` | `-8.6813 +- 0.0015` |
| `dt` scan, 1500 tau each | `-8.683` to `-8.701` |

*Provenance.* `geom_pair_energy_mean` of `summary.json`, mean and standard
error over replicas. Rows 1-2: `runs/integ/{rotor,rattle}/B7_r0..r7`
(campaign `integ`, inputs written at `0d86f31`, binary git
`c8b4884bb4f8-dirty`; B7 from `data/family_geometry.json`, N = 256,
rho = 0.03, T = 1, CSVR tau = 1, 5000 tau, 50 tau Langevin at `dt = 1.25e-4`).
The rotor runs of `runs/integ/rotor` have `Dt = 2.5e-4` in their
`input.json`, not the `1.25e-4` written in row 1; the row's numbers
(`-8.6819 +- 0.0024`) are those of these runs, so the `dt` in its label is
probably wrong (not changed here). Row 3: `runs/dtbias/Rattle_{6.25e-5,
1.25e-4,2.5e-4}` (git `c8b4884bb4f8-dirty`; `Params::default()` potential,
N = 256, rho = 0.03, CSVR, 1500 tau) give -8.6893, -8.7007, -8.6833; the
rotor runs of `runs/dtbias` (-8.664 to -8.692) are outside the quoted range,
so the row refers to the RATTLE runs. The `3.5e-4` runs have no summary.
The exact value `-8.6784` equals `dU_vH_T1` of B7 in
`data/family_geometry.json` (-8.67841); the variance `0.666`: provenance
unknown.

No detectable timestep or integrator bias inside a bond.

## 2. Composition: MD against Thijs Vlugt's Monte Carlo

Mean number of geometric dimers, `N = 256`, `rho = 0.03`, `T = 1`. MC: Thijs
Vlugt's code (translation, rotation, AVB moves), 27,000 cycles per seed. MD: 8
replicas of 5000 tau under CSVR.

| member | MC seeds | MC mean | MD RATTLE | MD rotor |
|---|---|---|---|---|
| B7 | 17.31, 18.18, 17.89 | 17.79 | `18.07 +- 0.57` | `16.52 +- 0.93` |
| B10 | 18.19, 17.48, 16.09 | 17.25 | | |
| B20 | 18.54, 18.29, 16.64 | 17.82 | | |

*Provenance.* MC: Thijs Vlugt's Monte Carlo code, 27,000 cycles per seed as
stated above; the code version, inputs and output files are not in this
repository or under `runs/`: provenance unknown. MD: `nd_geom` of
`summary.json` of `runs/integ/rattle/B7_r0..r7` and
`runs/integ/rotor/B7_r0..r7` (see §1: git `c8b4884bb4f8-dirty`, inputs from
`0d86f31`, B7 family row, N = 256, rho = 0.03, CSVR, 5000 tau, `Dt = 2.5e-4`
for **both** integrators), mean and standard error over the 8 replicas
(recomputed: 18.066 +- 0.568 and 16.524 +- 0.932). The `k_d` values below
are the mean over the 8 replicas of `k_d` printed by
`python3 -I tools/analyse.py runs/integ/<group>/B7_r*/out` (recomputed at
`8777d79`: 1.770e-3 rotor, 1.445e-3 RATTLE).

* The barrier family is matched at finite density: the three members agree
  within the seed-to-seed scatter of about `+-0.6`.
* RATTLE agrees with MC. The rotor is lower by `1.9 +- 0.9` (2 sigma) and its
  dissociation rate is higher (`k_d = 1.77e-3` against `1.44e-3`). Both sample
  the same Boltzmann distribution in principle, so this is either a statistical
  fluctuation or a rotor timestep effect. The `V_rotor` and `V_rattle` groups of
  the campaign (16 replicas each) decide it. Production uses RATTLE.

At `rho = 0.02`, `N = 256`: MC seeds give 12.25 and 12.41 dimers (0.048 per
molecule); MD with `N = 2048` gives 97.3 (0.0475 per molecule).

*Provenance.* MC at rho = 0.02: provenance unknown (code version, cycles and
inputs not recorded). MD: `runs/density/density/B7_Density0.02_r0`, see §3.

## 3. Homogeneity: density screen

`N = 2048`, B7, 1500 tau under CSVR, RATTLE. `S(k_min)` is the structure factor
at the smallest wave vectors of the box; an ideal gas gives 1, growth with time
signals clustering.

| `rho` | dimers | `K` | pressure | `S(k_min)` |
|---|---|---|---|---|
| 0.01 | 50.6 | 2.73 | 0.00934 | about 1.2, steady |
| 0.02 | 97.3 | 2.90 | 0.01731 | 1.2-1.5, steady |
| 0.03 | 113.8 | 2.34 | 0.0244 | 1.35-1.9, fluctuating |
| 0.05 | | | | grows from 2.9 to 25 (clustering) |

*Provenance.* `runs/density/density/B7_Density<rho>_r0` (campaign
`density`, inputs written at `0d86f31-dirty`, binary git
`c8b4884bb4f8-dirty`; B7 family row, N = 2048, RATTLE, `Dt = 2.5e-4`, CSVR
tau = 1, 1500 tau, 50 tau Langevin at `Dt = 1.25e-4`, default sampling).
Dimers, `K` and pressure are `nd_geom`, `K_geom_ratio_of_means` and
`pressure` of `summary.json` (e.g. rho = 0.02: 97.306, 2.9007, 0.017306).
`S(k_min)`: from the structure section of `python3 -I tools/analyse.py`
(whole run, first and second half; at `8777d79` it gives about 1.05-1.27 for
rho = 0.01, 1.27-1.36 for 0.02 and 1.48-1.65 for 0.03 at the three smallest
wave numbers); how the quoted ranges and the time dependence were obtained
(including "2.9 to 25" for rho = 0.05, a run stopped at 686 tau):
provenance unknown.

The dilute equilibrium constant is `K(T = 1) = 2.69`.

At `rho = 0.03` the large system behaves differently from `N = 256`
(`K = 2.34` against about 3.1), and two MC runs at `N = 2048` from different
seeds disagree after 4000 cycles (116 and 135 dimers, energies per molecule
`-0.76` and `-0.84`). (Provenance: the N = 256 value is not attributed to a
run; `runs/mdmc/n256_rattle_2.5e-4`, git `e93013284c21-dirty`, 10000 tau,
gives `K_geom_ratio_of_means = 3.106`. The N = 2048 MC runs: provenance
unknown.) Both point to slowly relaxing clusters near the
vapour-liquid coexistence, which would make transport averages unreliable.

**Decision:** the primary state point is `rho = 0.02`, `T = 1`. `rho = 0.01` and
`rho = 0.03` remain in the campaign only as density-dependence points.

## 4. Short transport check

A 50 tau smoke run (`rho = 0.03`, B7) gave `h_ED / (Delta H / 2) = 0.97`,
`lambda_R = 0.233` against the Butler-Brokaw value 0.245, and `lambda_0 = 0.33`.
The run is far too short to rely on; it only shows that the estimators run and
give numbers of the expected size.

*Provenance unknown.* The only 50 tau, rho = 0.03 run found is `runs/smoke`
(git `9941eb2849e5-dirty`, `Params::default()`, N = 300, rotor,
`dt = 1.25e-4`, NVE). Re-analysed at `8777d79` with
`python3 -I tools/analyse.py runs/smoke/out --dH -9.68` (default window 5-20)
it gives `h_ED / (Delta H / 2) = 1.05`, `lambda_R = 0.766`, Butler-Brokaw
`0.689` and `lambda_0 = 0.562`, not the numbers above; the analysis version,
window and run behind them are not recorded.

## 5. Pending

Sections still to be filled from the running pilots:

* Rate constants `k_d`, `k_a` and the chemical relaxation time for B6.5-B11
  (`runs/pilot1/rates`).
* Green-Kubo transport at `rho = 0.02` for B7 and B20 (`runs/pilot2/emd02`).
* HEX conductivity at `Lz = 120` and `240` for B7 and B20 (`runs/pilot2/hex*`),
  compared with `tools/brokaw.py`.
