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
| rotor | `2.5e-4` | 2000 tau | `3.4e-3` | `-1.6e-3` |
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
`3.4e-3` and `-1.6e-3` are those of `long_rotor_2.5e-4.txt`, a 2000 tau
run (8000000 steps); the 200 tau run in `rotor_a.txt` gives `rms dE` `4.3e-4`
and drift `-4.5e-3`. (The row first said 200 tau; corrected.)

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
| rotor, 8 x 5000 tau, `dt = 2.5e-4` | `-8.6819 +- 0.0024` |
| RATTLE, 8 x 5000 tau, `dt = 2.5e-4` | `-8.6813 +- 0.0015` |
| `dt` scan, 1500 tau each | `-8.683` to `-8.701` |

*Provenance.* `geom_pair_energy_mean` of `summary.json`, mean and standard
error over replicas. Rows 1-2: `runs/integ/{rotor,rattle}/B7_r0..r7`
(campaign `integ`, inputs written at `0d86f31`, binary git
`c8b4884bb4f8-dirty`; B7 from `data/family_geometry.json`, N = 256,
rho = 0.03, T = 1, CSVR tau = 1, 5000 tau, 50 tau Langevin at `dt = 1.25e-4`).
The rotor runs of `runs/integ/rotor` have `Dt = 2.5e-4` in their
`input.json` (the row first said `1.25e-4`; corrected). Row 3: `runs/dtbias/Rattle_{6.25e-5,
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

*Provenance.* MC: `reference/mc_runs/{n256,B10_n256,B20_n256}_s11..13`
(inputs, code patches and per-cycle output; see its README), 27,000
production cycles per seed, block means from `block_averages.txt`. MD: `nd_geom` of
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
  fluctuation or a rotor timestep effect. The rotor runs used `dt = 2.5e-4`,
  where §1 shows the rotor's energy error is 5x RATTLE's and drifts, which
  makes a timestep effect the more likely explanation. The `V_rotor` and `V_rattle` groups of
  the campaign (16 replicas each) decide it. Production uses RATTLE.

At `rho = 0.02`, `N = 256`: MC seeds give 12.25 and 12.41 dimers (0.048 per
molecule); MD with `N = 2048` gives 97.3 (0.0475 per molecule).

At `rho = 0.02` the third MC seed gives 11.21; the three seeds average 11.95.

*Provenance.* MC at rho = 0.02: `reference/mc_runs/n256r02_s31..33`, 36,000
production cycles each. MD: `runs/density/density/B7_Density0.02_r0`, see §3.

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
seeds disagreed after 4000 cycles (116 and 135 dimers, energies per molecule
`-0.76` and `-0.84`); after 47,600 cycles they give 134 and 142, and the
means of eight consecutive parts of each run wander between 119 and 158. (Provenance: the N = 256 value is not attributed to a
run; `runs/mdmc/n256_rattle_2.5e-4`, git `e93013284c21-dirty`, 10000 tau,
gives `K_geom_ratio_of_means = 3.106`. The N = 2048 MC runs: `reference/mc_runs/n2048_s21`, `n2048_s22`.) Both point to slowly relaxing clusters near the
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

## 5. Reaction rates against barrier height

`N = 1024`, `rho = 0.03`, `T = 1`, CSVR (tau 1), RATTLE `dt = 2.5e-4`,
5000 tau, one run per member. `k_d` is dissociations per bound dimer per unit
time and `k_a` associations per pair of free molecules per unit volume per unit
time (`tools/analyse.py`, kinetics section, Poisson errors).

| member | dimers | `K_geom` | `k_d` | `k_a` | dissociations |
|---|---|---|---|---|---|
| B6.5 | 69.1 | 3.00 | `2.57e-3` | `7.69e-3` | 887 |
| B7 | 71.4 | 3.14 | `1.47e-3` | `4.70e-3` | 526 |
| B8 | 61.4 | 2.58 | `6.38e-4` | `1.60e-3` | 196 |
| B9 | 60.4 | 2.53 | `2.12e-4` | `5.36e-4` | 64 |
| B10 | 66.5 | 2.86 | `6.9e-5 +- 1.5e-5` | `2.5e-4` | 21 |
| B11 | 61.7 | 2.59 | `3.5e-5 +- 1.1e-5` | `7.2e-5` | 10 |

A weighted fit of `ln k_d` against the barrier label gives a slope of
`-0.98 +- 0.03` (weights: number of dissociations): the rate falls by a factor
`e` per unit of barrier at `T = 1`, as for an activated process whose barrier is
the label. Extrapolated, `k_d(B20) ~ 5e-9`: a B20 run of 20,000 tau with about
60 dimers expects 0.006 dissociations, so B20 is chemically frozen on the time
scale of the campaign, as intended for the frozen control.

The equilibrium constants scatter between 2.5 and 3.1 with no trend in the
barrier, beyond their block errors. At this density the dimer count of one
run wanders by 10-20% between tenths of the run (e.g. B6.5: 59.5 to 78.9), the
same slow cluster fluctuation that the MC shows at `N = 2048` (§3). This is a
further reason for `rho = 0.02` as the primary state point; at `rho = 0.03` the
statics need runs much longer than 5000 tau.

*Provenance.* `runs/pilot1/rates/<member>_r0` (campaign `pilot1`, written by
`hpc/make_campaign.py` at `266b38b`; binary `runs/rfmd_dtbias`, git `c8b4884bb4f8-dirty`), analysed at
`e5e5929` with `python3 -I tools/analyse.py runs/pilot1/rates/<member>_r0/out`.
The fit: `numpy` weighted least squares of `ln k_d` on the barrier label.

## 6. HEX pilot at rho = 0.02

Members B7 (reactive) and B20 (frozen), `Lz = 120` (`N = 346`, flux `1e-3`)
and `Lz = 240` (`N = 691`, flux `5e-4`), 20 slabs, 6000 tau including the
transient, one run each. `tools/hex.py` with its defaults (automatic skip,
margin of one mean free path, 11.3 at this density).

| run | `<T>` | `lambda_interior` | `lambda_e2e_slab` | `x_bound` cold / hot |
|---|---|---|---|---|
| B7, `Lz = 120` | 1.028 | `0.32 +- 0.03` | `0.33 +- 0.02` | 0.086 / 0.071 |
| B20, `Lz = 120` | 1.012 | `0.45 +- 0.07` | `0.35 +- 0.02` | 0.091 / 0.074 |
| B7, `Lz = 240` | 1.015 | `0.41 +- 0.07` | `0.44 +- 0.08` | 0.118 / 0.073 |
| B20, `Lz = 240` | 1.004 | `0.59 +- 0.15` | `0.51 +- 0.09` | 0.090 / 0.085 |

* The statistical errors of single 6000 tau runs are 10-25%, larger than the
  reactive enhancement expected at these box lengths. The campaign has two
  replicas of 20,000 tau per box (errors about 2x smaller); whether that
  resolves `lambda_R` at `Lz <= 240` is the open question the pilot cannot
  answer yet.
* Only the reactive B7 at `Lz = 240` builds a significant composition gradient
  (cold side richer in dimers, slope `3.1e-4 +- 0.95e-4` per sigma), the
  signature of the reaction carrying heat. B20 shows none, as a frozen control
  should.
* The mean temperatures are above 1 by up to 3% (B7 `Lz = 120`: 1.023 in
  `summary.json`). The preparation sets the kinetic energy exactly to its
  canonical mean before NVE, and the heat exchange conserves energy, so the
  offset must come from the potential energy relaxing after the preparation
  (composition, or the inhomogeneous HEX state). We have not traced it. The
  campaign's `EquilibrationTime` removes the transient from the averages but
  not the offset; the analysis uses the measured temperature.

*Provenance.* `runs/pilot2/hex{120,240}/{B7,B20}_r0` (campaign `pilot2`, inputs
written at `95472c2`, binary `runs/rfmd_dtbias`, git `c8b4884bb4f8-dirty`), analysed at `e5e5929` with
`python3 -I tools/hex.py runs/pilot2/hex*/*/out`.

## 7. Pending

* Green-Kubo transport at `rho = 0.02` for B7 and B20 (`runs/pilot2/emd02`),
  then the finite-rate prediction for the HEX boxes from `tools/brokaw.py`.
