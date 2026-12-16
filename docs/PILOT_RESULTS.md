# Pilot results (December 2026)

All numbers below come from runs executed in the development container
(4 cores, x86-64) with the code at the commit noted in each section. Errors are
one standard error from block averages unless stated otherwise. Reduced units:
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

The fluctuation is set by the steep angular wall at the patch edge (`theta_max`
with width `Delta theta = 3 degrees`). Both models have the same mass
distribution (`I = 1/4`), so the difference comes from the splitting: the rotor
applies torques as kicks around an exact free rotation, RATTLE moves the two
sites in Cartesian space and projects back onto the bond. We have not analysed
why the second is more accurate here; the measured numbers decide.

**Choice:** RATTLE dumbbells, `dt = 2.5e-4`. Cost with production sampling
0.08-0.10 microseconds per molecule-step (rotor 0.067-0.071).

Both integrators are time reversible to rounding error
(`tests/integrators.rs::integrators_are_time_reversible`: position error
`3.5e-14`, orientation `7.5e-14` for RATTLE after 2000 steps forward and back).

### Timestep bias in the bonded-pair energy

Mean energy of geometric dimer pairs (`r < 0.8`). The exact dilute value from
the pair integral is `-8.6784` with variance `0.666`.

| run | `<u_pair>` |
|---|---|
| rotor, 8 x 5000 tau, `dt = 1.25e-4` | `-8.6819 +- 0.0024` |
| RATTLE, 8 x 5000 tau, `dt = 2.5e-4` | `-8.6813 +- 0.0015` |
| `dt` scan, 1500 tau each | `-8.683` to `-8.701` |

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

* The barrier family is matched at finite density: the three members agree
  within the seed-to-seed scatter of about `+-0.6`.
* RATTLE agrees with MC. The rotor is lower by `1.9 +- 0.9` (2 sigma) and its
  dissociation rate is higher (`k_d = 1.77e-3` against `1.44e-3`). Both sample
  the same Boltzmann distribution in principle, so this is either a statistical
  fluctuation or a rotor timestep effect. The `V_rotor` and `V_rattle` groups of
  the campaign (16 replicas each) decide it. Production uses RATTLE.

At `rho = 0.02`, `N = 256`: MC seeds give 12.25 and 12.41 dimers (0.048 per
molecule); MD with `N = 2048` gives 97.3 (0.0475 per molecule).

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

The dilute equilibrium constant is `K(T = 1) = 2.69`.

At `rho = 0.03` the large system behaves differently from `N = 256`
(`K = 2.34` against about 3.1), and two MC runs at `N = 2048` from different
seeds disagree after 4000 cycles (116 and 135 dimers, energies per molecule
`-0.76` and `-0.84`). Both point to slowly relaxing clusters near the
vapour-liquid coexistence, which would make transport averages unreliable.

**Decision:** the primary state point is `rho = 0.02`, `T = 1`. `rho = 0.01` and
`rho = 0.03` remain in the campaign only as density-dependence points.

## 4. Short transport check

A 50 tau smoke run (`rho = 0.03`, B7) gave `h_ED / (Delta H / 2) = 0.97`,
`lambda_R = 0.233` against the Butler-Brokaw value 0.245, and `lambda_0 = 0.33`.
The run is far too short to rely on; it only shows that the estimators run and
give numbers of the expected size.

## 5. Pending

Sections still to be filled from the running pilots:

* Rate constants `k_d`, `k_a` and the chemical relaxation time for B6.5-B11
  (`runs/pilot1/rates`).
* Green-Kubo transport at `rho = 0.02` for B7 and B20 (`runs/pilot2/emd02`).
* HEX conductivity at `Lz = 120` and `240` for B7 and B20 (`runs/pilot2/hex*`),
  compared with `tools/brokaw.py`.
