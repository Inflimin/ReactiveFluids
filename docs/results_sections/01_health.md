## 1. Run health and validity checks

This section asks whether the 256 runs of `christmas2026` can be trusted
before we look at any physics. We check five things: that the integrator
conserved what it should (energy, momentum, bond lengths), that the
temperature is the one we asked for, how fast the code ran and what the
campaign really cost, whether the runs started at their equilibrium
composition, and whether the fluid stayed a homogeneous gas. At the end we
compare the two integrators (rotor and RATTLE) and two timesteps.

Every number below comes from `python3 tools/report/health.py`, which reads
only `results/christmas2026/` and `data/`. Every number is also stored, with
its error and source file, in `results/christmas2026_report/01_health.json`.
Errors are one standard error. "Over replicas" means the standard deviation
of the per-run values divided by sqrt(n). "Jackknife" means the pooled error
from `tools/aggregate.py` (files `pooled/`). When we compare two values, the
significance is z = (difference) / sqrt(e1^2 + e2^2), so |z| < 2 means they
agree within errors. Units are reduced Lennard-Jones units.

Each claim carries a tag: **[measured]** (a number with an error from the
data), **[verified identity]** (an exact relation checked against the data),
**[observation]** (a pattern that is not yet established) and
**[hypothesis]** (a possible explanation that has not been tested).

### 1.1 Inventory and conservation

| check | result | source |
|---|---|---|
| runs with a summary | 256 (A_thermo 90, B_emd 42, B_emd_density 24, B_emd_size 4, B_emd_size256 32, C_hex120 8, C_hex240 8, C_hex240_flux2 4, C_hex480 6, C_hex960 2, V_dt 4, V_rattle 16, V_rotor 16) | `summaries/*/*.json` |
| `finished = true`, steps = Time/Dt | 256 / 256, 256 / 256 | `summaries`, `inputs` |
| binary version | all runs `git 7963d6c60c10`, the same commit `campaign.json` records (`dirty: false`) | `summaries`, `campaign.json` |
| NVE runs with restores = Time/100 | 134 / 134; the 122 CSVR runs have 0 restores | `summaries: energy_restores` |
| NVE identity T = 2(E_target - N<u>)/(5N - 3) | max deviation 4.7e-5 | `summaries` |
| change of E_target across the equilibration | at most 2.8e-11 | `summaries: preparation` |
| max abs total momentum, all runs | 1.5e-10 | `summaries: max_abs_momentum` |
| max bond error (RATTLE, 240 runs) / max rotor-norm error | 3.3e-16 / 2.2e-16 | `summaries` |
| max rotor-norm error (rotor, 16 runs) | 2.2e-16 | `summaries` |
| bonding conflicts | 0 | `summaries: conflicts` |
| HEX energy added / (2 F A t) | 0.99996 to 1.0000000 (28 runs) | `summaries: hex_energy_added`, `inputs` |

* **[verified identity]** In every NVE run the mean kinetic temperature
  equals 2(E_target - N<u>)/(5N - 3) to 5e-5. The energy restore holds the
  total energy at its target, and the target does not change when the
  sampling starts.
* **[measured]** Momentum stays at round-off (1.5e-10, while one molecule's
  thermal momentum is about 1). The RATTLE bond constraint and the unit
  orientation vectors hold to machine precision. No bonding conflicts
  occurred. The HEX runs added the nominal energy (ratio 1 to 4e-5).

**Energy restores** (source `summaries/<group>/*.json:
mean_abs_restore_factor_minus_1`). Every 100 time units the velocities of an
NVE run are scaled by a factor f to put the energy back at its target. The
energy error corrected per restore is about 2|f - 1| K/N per molecule.

| group | N | runs | mean abs(f - 1) | max abs(f - 1) | energy error per molecule |
|---|---|---|---|---|---|
| B_emd | 1024 | 42 | 5.73e-5 +- 0.05e-5 | 6.5e-5 | 2.9e-4 |
| B_emd_density | 1024 | 24 | 5.33e-5 +- 0.27e-5 | 6.8e-5 | 2.7e-4 |
| B_emd_size | 4096 | 4 | 3.23e-5 +- 0.07e-5 | 3.4e-5 | 1.6e-4 |
| B_emd_size256 | 256 | 32 | 1.148e-4 +- 0.012e-4 | 1.26e-4 | 5.7e-4 |
| C_hex120 | 346 | 8 | 9.54e-5 +- 0.18e-5 | 1.02e-4 | 4.8e-4 |
| C_hex240 | 691 | 8 | 7.33e-5 +- 0.21e-5 | 8.3e-5 | 3.7e-4 |
| C_hex240_flux2 | 691 | 4 | 7.46e-5 +- 0.30e-5 | 8.1e-5 | 3.7e-4 |
| C_hex480 | 1382 | 6 | 5.07e-5 +- 0.12e-5 | 5.4e-5 | 2.5e-4 |
| C_hex960 | 2765 | 2 | 3.53e-5 +- 0.06e-5 | 3.6e-5 | 1.8e-4 |
| V_dt (dt = 1.25e-4) | 1024 | 4 | 7.36e-6 +- 0.14e-6 | 7.7e-6 | 3.7e-5 |

* **[measured]** The mean abs(f - 1) per group is 7.4e-6 (V_dt) and
  3.2e-5 to 1.15e-4 (production dt); the largest single value is 1.26e-4
  (B_emd_size256). DERIVATIONS §6 estimates that the HEX contribution
  alone gives abs(f - 1) of about 1e-4 at most for C_hex120 (N = 346).
  C_hex120 measures 9.5e-5 (max 1.02e-4), the size of that estimate. The
  §6 number is an estimate for that one case, not a bound for all runs.
* **[observation]** abs(f - 1) falls as about 1/sqrt(N): 1.15e-4, 5.7e-5
  and 3.2e-5 at N = 256, 1024 and 4096. That fits energy errors that are
  incoherent between molecules. Both a bounded fluctuation of the total
  energy and a random-walk drift whose sign changes between runs (the kind
  §6 reports between seeds) scale this way, and these data cannot tell them
  apart.
* **[measured]** Halving the timestep lowers abs(f - 1) by a factor of
  7.75 +- 0.19 (5.70e-5 for B_emd B7 against 7.36e-6 for V_dt). That
  corresponds to abs(f - 1) ~ dt^(2.95 +- 0.04), not the factor 4 (dt^2)
  of a bounded shadow-Hamiltonian fluctuation. **[hypothesis]** Part of the
  error may come from the force jump at r_c (DERIVATIONS §5), which does not
  scale as dt^2.

### 1.2 Temperature

Source: `runs/<group>/<cell>_r*.json: T_measured`. The table gives the mean
over replicas +- SE, the standard deviation (SD) of the replicas, and z
against the nominal T.

| group / cell | ensemble | n | T nominal | T measured | SD | z |
|---|---|---|---|---|---|---|
| A_thermo, the other 14 cells | CSVR | 6 each | 0.9-1.1 | within 3e-4 of nominal | 1.5e-4 to 4.3e-4 | -1.4 to +2.6 |
| A_thermo B6.5 T = 0.9 | CSVR | 6 | 0.90 | 0.90034 +- 0.00006 | 0.00015 | +5.6 |
| V_rotor / V_rattle | CSVR | 16 | 1.00 | 1.00006 +- 0.00013 / 0.99994 +- 0.00021 | 0.0005 / 0.0009 | +0.5 / -0.3 |
| B_emd B6.5 | NVE | 7 | 1.00 | 1.0011 +- 0.0043 | 0.011 | +0.3 |
| B_emd B7 | NVE | 7 | 1.00 | 0.9974 +- 0.0027 | 0.007 | -1.0 |
| B_emd B8 | NVE | 7 | 1.00 | 0.9987 +- 0.0024 | 0.006 | -0.5 |
| B_emd B9 | NVE | 7 | 1.00 | 1.0015 +- 0.0029 | 0.008 | +0.5 |
| B_emd B10 | NVE | 7 | 1.00 | 0.9956 +- 0.0033 | 0.009 | -1.3 |
| B_emd B20 | NVE | 7 | 1.00 | 1.0000 +- 0.0020 | 0.005 | +0.0 |
| B_emd_density B7 rho 0.01 / 0.03 | NVE | 6 | 1.00 | 1.0059 +- 0.0026 / 1.0114 +- 0.0021 | 0.006 / 0.005 | +2.3 / +5.5 |
| B_emd_density B20 rho 0.01 / 0.03 | NVE | 6 | 1.00 | 1.0006 +- 0.0016 / 1.0024 +- 0.0023 | 0.004 / 0.006 | +0.4 / +1.0 |
| B_emd_size B7 / B20 (N = 4096) | NVE | 2 | 1.00 | 1.0063 +- 0.0042 / 0.9998 +- 0.0022 | | +1.5 / -0.1 |
| B_emd_size256 B7 / B20 | NVE | 16 | 1.00 | 0.9954 +- 0.0021 / 1.0026 +- 0.0020 | 0.008 / 0.008 | -2.2 / +1.3 |
| V_dt B7 | NVE | 4 | 1.00 | 1.0039 +- 0.0028 | 0.006 | +1.4 |
| C_hex* (13 cells of 2 runs, 2 single runs) | NVE | 1-2 | 1.00 | 0.989 to 1.015 | up to 0.023 | -18 to +7 (2-replica SE) |

* **[measured]** The CSVR runs sit at their nominal temperature to better
  than 4e-4 (0.04%). The one cell with z = 5.6 (B6.5, T = 0.9, which
  clusters, see 1.5) is off by only 3.4e-4.
* **[measured]** In NVE the replicas scatter by SD 0.004-0.011 around
  T = 1. The group means agree with T = 1 within 1.3 SE for every B_emd
  member.

**Where the NVE scatter comes from.** At the end of the preparation the
code sets E_target = (5N - 3)/2 x T + U(t0) (`src/run.rs`), with U(t0) the
potential energy at that one instant. The table compares the replica SD of
T with the per-run SE of T and with 2 SD(E_target)/(5N - 3). Sources:
`runs/<group>/<cell>_r*.json: T_measured`, `summaries/<group>/<cell>_r*.json:
preparation.energy_target`.

| cell | n | SD of T over replicas | rms per-run SE of T | sqrt(SD^2 - SE^2) | 2 SD(E_target)/(5N - 3) | corr(E_target, T) |
|---|---|---|---|---|---|---|
| B_emd B20 | 7 | 0.0052 | 0.0001 | 0.0052 | 0.0057 | 1.00 |
| B_emd_density B20 rho 0.01 / 0.03 | 6 | 0.0040 / 0.0056 | 0.0001 | 0.0040 / 0.0056 | 0.0041 / 0.0062 | 1.00 / 1.00 |
| B_emd_size256 B20 | 16 | 0.0080 | 0.0002 | 0.0080 | 0.0085 | 1.00 |
| B_emd B6.5 / B7 / B8 / B9 / B10 | 7 | 0.0112 / 0.0072 / 0.0064 / 0.0076 / 0.0087 | 0.0031 / 0.0058 / 0.0056 / 0.0056 / 0.0045 | 0.0108 / 0.0043 / 0.0032 / 0.0051 / 0.0075 | 0.020 / 0.011 / 0.005 / 0.013 / 0.007 | 0.95 / 0.88 / 0.19 / 0.66 / 0.05 |
| B_emd B6.5-B10, within-member pooled | 35 | 0.0084 | 0.0050 | 0.0067 | | |
| B_emd_density B7 rho 0.01 / 0.03 | 6 | 0.0063 / 0.0051 | 0.0064 / 0.0035 | 0.0000 / 0.0037 | 0.009 / 0.011 | 0.80 / 0.91 |
| B_emd_size256 B7 | 16 | 0.0084 | 0.0095 | 0.0000 | 0.029 | 0.54 |
| V_dt B7 | 4 | 0.0057 | 0.0034 | 0.0045 | 0.019 | 0.89 |

* **[measured]** For the frozen B20 runs the replica spread of T is set by
  U(t0): corr(E_target, T) = 1.00 in all four B20 cells, and SD(T) equals
  2 SD(E_target)/(5N - 3) within 10% (0.0052 against 0.0057 for B_emd,
  0.0080 against 0.0085 at N = 256). The true per-replica temperature
  spread at N = 1024 is about 0.004-0.006.
* **[measured]** For the reactive members the per-run SE of T (0.003-0.0095)
  is about as large as the replica SD (0.005-0.011). Pooled over the five
  reactive B_emd members, SD = 0.0084 and rms SE = 0.0050, which leaves
  0.0067 for the true replica spread, close to B20's 0.0052.
  **[observation]** So a large part of the reactive scatter is the sampling
  error of each run's own mean T (which follows the slowly fluctuating
  composition through U), and the rest is about the same reset spread as
  in B20. In the reactive runs E_target itself scatters more (0.005-0.029),
  because U(t0) includes the instantaneous dimer count; **[hypothesis]**
  the composition then relaxes, which carries only part of that spread
  into T.
* A regression of T on <N_D> over the 39 reactive B_emd and V_dt runs gives
  a slope of (-0.3 +- 4.9)e-4 per dimer [measured]. At fixed energy a run
  that forms more dimers is hotter, +2|dU_vH|/(5N - 3) = +3.4e-3 per dimer
  (dU_vH of B7 from `data/family_geometry.json`). Van 't Hoff gives the
  opposite correlation (a hotter replica holds fewer dimers). The two
  effects are of similar size and largely cancel, so this slope does not
  test either; we do not use it as evidence.
* **[measured]** `analyse.py` uses each run's own T in that run; but
  `aggregate.py` uses the pooled T and composition in every jackknife sample
  (its docstring). The replica scatter enters the pooled transport
  coefficients only because the replicas sample slightly different state
  points (spread about 0.005-0.007 in T).
* **[observation]** B7 at rho = 0.03 is 1.1% hot (z = +5.5). It is also the
  cell whose composition moved most from its starting value (57 to 65.9
  dimers, section 1.4). Forming dimers at fixed energy raises T
  (+3.4e-3 per dimer), so the sign fits.
  **[hypothesis]** Part of that relaxation happened in NVE. If all of it
  had, the expected offset would be about 2 x 8.68 x 8.9 / 5117 = 0.03,
  three times the measured one.
* **[observation]** The HEX boxes (average over the whole box, which
  includes the hot and cold slabs) lie between 0.989 and 1.015. The z values
  from 2 replicas are not reliable. This matches the 1-3% HEX temperature
  offset of the pilot (PILOT_RESULTS §6) and belongs to the HEX section.

### 1.3 Speed and core-hours

Source: `summaries/<group>/*.json: us_per_molecule_step_production,
wall_seconds`; `packing.json`. The table gives the mean +- SD over runs.

| group | N | ensemble | runs | us per molecule-step | range | core-h used | core-h at 0.09 us |
|---|---|---|---|---|---|---|---|
| A_thermo | 1024 | CSVR | 90 | 0.127 +- 0.058 | 0.107-0.436 | 145.8 | 105.1 |
| B_emd | 1024 | NVE | 42 | 0.0920 +- 0.0005 | 0.0910-0.0934 | 94.5 | 92.0 |
| B_emd_density | 1024 | NVE | 24 | 0.092 +- 0.012 | 0.081-0.106 | 54.0 | 52.6 |
| B_emd_size | 4096 | NVE | 4 | 0.1046 +- 0.0008 | 0.1038-0.1056 | 21.9 | 18.7 |
| B_emd_size256 | 256 | NVE | 32 | 0.0898 +- 0.0008 | 0.0883-0.0914 | 17.6 | 17.5 |
| C_hex120 | 346 | NVE | 8 | 0.1084 +- 0.0004 | 0.1078-0.1090 | 7.1 | 5.9 |
| C_hex240 | 691 | NVE | 8 | 0.1080 +- 0.0006 | 0.1070-0.1087 | 14.2 | 11.8 |
| C_hex240_flux2 | 691 | NVE | 4 | 0.1083 +- 0.0005 | 0.1076-0.1086 | 7.1 | 5.9 |
| C_hex480 | 1382 | NVE | 6 | 0.1092 +- 0.0009 | 0.1079-0.1101 | 24.5 | 20.2 |
| C_hex960 | 2765 | NVE | 2 | 0.120 +- 0.002 | 0.1185-0.1218 | 28.9 | 21.8 |
| V_dt | 1024 | NVE | 4 | 0.0877 +- 0.0005 | 0.0871-0.0881 | 17.0 | 17.4 |
| V_rattle | 256 | CSVR | 16 | 0.1184 +- 0.0008 | 0.1173-0.1197 | 6.1 | 4.7 |
| V_rotor | 256 | CSVR | 16 | 0.0832 +- 0.0012 | 0.0815-0.0857 | 4.4 | 4.7 |
| **all** | | | 256 | median 0.107 | | **443.1** | **378.3** |

![Measured speed against N](figures/christmas2026/health_speed_vs_N.png)

* **[measured]** Plain NVE equilibrium runs at rho = 0.02 cost 0.090-0.092
  us per molecule-step at N = 256 and 1024, as the 0.09 us cost model
  assumed. At N = 4096 they cost 0.105.
* **[measured]** CSVR and HEX runs are 15-30% dearer (0.108-0.120).
  V_rattle (CSVR, 0.118) costs 1.32 times as much as B_emd_size256 (NVE,
  0.090) at the same N. **[hypothesis]** The CSVR thermostat step and the
  HEX exchange and profiles add per-step work. The density also differs
  (rho = 0.03 for V_rattle), so this comparison is not clean. The rotor
  (0.083) is 30% cheaper than RATTLE at the same state point.
* **[measured]** A_thermo at T = 0.9 is slow: B6.5 averages 0.27 and
  reaches 0.436 us. **[hypothesis]** These runs cluster (1.5), so each
  molecule has more neighbours in the force loop.
* **[measured]** The campaign used 443.1 core-hours of run time (sum of
  `wall_seconds`, preparation included). The 0.09 us model predicted 378.3
  (ratio 1.17). The longest runs were C_hex960 B7 (14.6 h) and B10
  (14.3 h), against 10.9 h predicted; both ran in array element 0 (job
  2202799). Each array element carries a single Slurm job id (element 0:
  2202799, 118 runs; element 1: 2203153, 138 runs), so there is no evidence
  of a resubmission (the summaries alone cannot exclude one).
  The charged core-hours (16 cores x element wall time) are not in the
  archive. Lower bound: 455 core-h. Element 0 cannot have run shorter than
  its 14.6 h run, and element 1 not shorter than 221 core-h / 16 = 13.8 h.
  Replaying the measured run times in longest-first order on 16 cores gives
  about 468 core-h (estimate), against 380 predicted by `packing.json`.
  Read the true figure from `sacct` on the cluster.

### 1.4 Equilibration: did the runs start at the equilibrium composition?

Source: `runs/<group>/<cell>_r*.json: statics.ND_geom,
statics.ND_bound_drift`; `inputs: Dimers`; `summaries:
preparation.equilibration.geometric` (the dimer count when sampling
starts). The drift is the mean N_D of the last quarter minus that of the
first quarter. The table gives the mean over replicas +- SE.

| group / cell | n | inserted | at start of sampling | measured <N_D> | (<N_D> - inserted)/SE | drift | drift z |
|---|---|---|---|---|---|---|---|
| B_emd B6.5 | 7 | 49 | 47.6 | 46.78 +- 0.98 | -2.3 | -0.33 +- 0.62 | -0.5 |
| B_emd B7 | 7 | 49 | 50.7 | 47.19 +- 0.62 | -2.9 | -1.85 +- 1.97 | -0.9 |
| B_emd B8 | 7 | 49 | 49.1 | 49.29 +- 0.83 | +0.3 | +0.37 +- 1.28 | +0.3 |
| B_emd B9 | 7 | 49 | 48.7 | 49.36 +- 1.05 | +0.3 | +1.74 +- 1.92 | +0.9 |
| B_emd B10 | 7 | 49 | 48.9 | 48.19 +- 1.19 | -0.7 | -1.66 +- 1.43 | -1.2 |
| B_emd B20 | 7 | 49 | 49.0 | 49.00 (exact) | - | 0 (exact) | - |
| B_emd, reactive B6.5-B10 | 35 | 49 | | 48.16 +- 0.44 | -1.9 | | |
| B_emd_density B7 rho 0.01 | 6 | 25 | 25.2 | 23.58 +- 0.63 | -2.3 | -0.56 +- 2.24 | -0.3 |
| B_emd_density B7 rho 0.03 | 6 | 57 | 65.0 | 65.87 +- 0.75 | **+11.9** | +0.02 +- 1.02 | +0.0 |
| B_emd_density B20 rho 0.01 / 0.03 | 6 | 25 / 57 | 25 / 57 | 25 / 57 (exact) | - | 0 | - |
| B_emd_size B7 (N = 4096) | 2 | 195 | 198.0 | 196.8 +- 3.2 | +0.6 | -9.4 +- 8.0 | -1.2 |
| B_emd_size256 B7 | 16 | 12 | 12.2 | 12.34 +- 0.45 | +0.8 | -0.29 +- 0.45 | -0.6 |
| A_thermo B6.5 / B7 / B8, T = 1 | 6 | 49 | 45.5 / 47.3 / 48.3 | 48.4 +- 1.0 / 48.5 +- 1.2 / 49.8 +- 0.9 | -0.6 / -0.4 / +0.8 | +1.9 / +3.1 / +2.4 (SE 3.4 / 3.4 / 1.8) | +0.6 / +0.9 / +1.3 |
| A_thermo B6.5 T = 0.9 | 6 | 100 | 102.7 | 158 +- 21 | +2.9 | **+111 +- 35** | +3.2 |
| A_thermo B7 / B8, T = 0.9 | 6 | 101 | 101.8 / 102.0 | 110 +- 7 / 117 +- 9 | +1.3 / +1.7 | +17 +- 15 / +29 +- 18 | +1.2 / +1.6 |
| V_dt B7 | 4 | 49 | 47.8 | 48.4 +- 2.0 | -0.3 | -1.13 +- 0.87 | -1.3 |
| V_rattle / V_rotor B7 | 16 | 18 | 19.0 / 18.2 | 17.48 +- 0.39 / 16.84 +- 0.46 | -1.3 / -2.5 | -1.3 +- 1.2 / +1.5 +- 0.8 | -1.1 / +1.8 |
| C_hex960 B10 / B7 (1 run each) | 1 | 131 | 115 / 159 | 115.4 / 141.3 | - | +2.4 / -7.1 | - |

The A_thermo cells at T = 0.95, 1.05 and 1.1 and the HEX cells are in
`01_health.json` (`ND_geom_mean_*`, `ND_drift_*`). Their drift z is between
-1.6 and +1.6, except C_hex120 B10 (+3.6) and C_hex240 B6.5 (+4.1), which
have 2 replicas each. Their mean <N_D> is within 1.1 SE of the inserted
value, except:

| cell | n | inserted | measured <N_D> | (<N_D> - inserted)/SE |
|---|---|---|---|---|
| A_thermo B8, T = 1.1 | 6 | 24 | 26.52 +- 0.79 | +3.2 |
| C_hex240 B10 | 2 | 33 | 35.55 +- 0.64 | +4.0 |
| C_hex240 B7 | 2 | 33 | 31.70 +- 0.36 | -3.6 |
| C_hex120 B6.5 | 2 | 16 | 14.01 +- 0.69 | -2.9 |
| C_hex480 B10 | 2 | 66 | 62.78 +- 1.33 | -2.4 |

**[observation]** With 2 replicas the SE has one degree of freedom, so the
HEX z values are rough; the HEX boxes are also not at uniform T. A_thermo
B8 at T = 1.1 had already moved to 27.3 dimers at the start of sampling
(`summaries: preparation.equilibration.geometric`), so the offset is in the
starting value, not a drift.

![Composition drift per run](figures/christmas2026/health_drift_z.png)

* **[measured]** In the main state point (B_emd, T = 1, rho = 0.02,
  N = 1024) no member shows a drift that is significant over replicas (all
  |z| <= 1.2). The reactive members together hold 48.16 +- 0.44 dimers,
  1.7% (1.9 SE) below the 49 inserted (the finite-density start value).
  B6.5 and B7 alone are 2.3 and 2.9 SE below 49. **[observation]** So the
  start value was close but probably slightly high; the runs do not drift
  during sampling.
* **[measured]** B20 does not react at all. Its dimer count stays exactly at
  the inserted value in every run (49, 25, 57, 195, 12, ...), so its drift,
  its K error and its k_d are exactly 0. The frozen control therefore holds
  49 dimers, against 48.16 +- 0.44 for the reactive members at
  rho = 0.02: 1.7% more, about 1.9 SE.
* **[measured]** At rho = 0.03 the starting composition was clearly wrong.
  B7 relaxed from 57 to 65.9 +- 0.75 dimers (z = +11.9), most of it before
  sampling began (65.0 at the start). B20 stays at 57. **At rho = 0.03 the
  frozen control has 13% fewer dimers than the reactive B7.** The
  density-dependence section must take this into account. The starting
  value came from the uncertain N = 2048 entry of
  `data/finite_density_K.json`.
* **[measured]** A_thermo at T = 0.9 is not in equilibrium. B6.5 gains
  111 +- 35 dimers between the first and last quarter, and the dimer count
  rises in all three members. Together with S(k_min) (1.5), this shows
  that the T = 0.9 state clusters or condenses [observation]. **K(T = 0.9), and the
  rates measured there, should not enter the van 't Hoff and Arrhenius
  fits without this caveat.**
* **[measured]** 29 of the 211 runs that react have a per-run drift beyond
  3 SE (`WARNING ND_bound drifts`): 18 in A_thermo (5 of them at T = 0.9),
  4 in B_emd, 2 in B_emd_density, 3 in V_rattle, 1 in V_rotor, 1 in
  C_hex480. The signs are mixed (12 positive, 17 negative).
  **[observation]** For a normal distribution 0.6 such runs would be
  expected. The ratio SD(over replicas) / rms(per-run SE), over the 20
  reactive cells with n > 2 outside T = 0.9 (`drift_SD_over_SE_*` and
  `ND_SD_over_SE_*` in `01_health.json`), is 0.53-2.55 (median 1.45) for
  the drift and 0.53-3.47 (median 1.36) for <N_D> itself. Examples:
  B_emd 0.53-2.09 (drift), B_emd_size256 0.94, B_emd_density 0.92 and
  1.79, V_rotor 1.19, V_rattle 1.74; for <N_D>, B6.5 2.71, B10 2.69,
  B_emd_size256 B7 2.59, V_dt 3.47 (4 replicas). With 4-16 replicas the SD
  itself is uncertain by 20-40%, so single cells scatter on both sides of
  1. **[hypothesis]** On average the per-run SEs of the composition are
  too small by about 1.4, varying from cell to cell. Each quarter (5000 tau
  of a 20000 tau run, 2500 tau of a 10000 tau run) holds only about 3-5
  times tau_int(N_D) of about 900, so the
  error of the error is large. Outside T = 0.9, the flagged runs do not
  point to a systematic drift.
* Not done: the handover asks to compare the default analysis with
  `analyse.py --skip 2000` on a sample. That needs the raw `series.bin` on
  the cluster. The group-level drift above is the substitute available
  here.

### 1.5 Homogeneity: S(k_min)

Source: `runs/<group>/<cell>_r*.json: structure` (S at the smallest wave
number, for the whole run and its first and second half). The table gives
the mean over replicas +- SE. For HEX boxes we use the smallest transverse
wave number 2 pi / Lx = 0.524. The smallest k along z carries the imposed
temperature and density profile (see below).

Two reference values:

* **Ideal mixture of monomers and dimers** with the measured N_D:
  S = [N_M + 2 N_D (1 + sin(kd)/(kd))] / N, with d the mean bond length
  (`geom_pair_r_mean`). This is close to (N_M + 4 N_D)/N, which is 1.09 at
  rho = 0.02. A gas of independent monomers gives 1. Each dimer carries two
  molecules that move together, which raises S. This reference ignores
  every interaction except the bond.
* **Second-virial estimate** S(0) = 1/(1 + 2 B2 rho), with the member's
  total B2_T1 (about -6.86, including the bonding) from
  `data/family_geometry.json`. It is available at T = 1 only. It gives 1.38
  at rho = 0.02, 1.16 at 0.01 and 1.70 at 0.03.

| group / cell | n | k_min | S whole | S 1st half | S 2nd half | growth (2nd - 1st) | z | ideal mixture | virial |
|---|---|---|---|---|---|---|---|---|---|
| B_emd B6.5 | 7 | 0.169 | 1.348 +- 0.011 | 1.343 +- 0.009 | 1.353 +- 0.012 | +0.010 +- 0.006 | +1.6 | 1.091 | 1.379 |
| B_emd B7 | 7 | 0.169 | 1.358 +- 0.013 | 1.368 +- 0.019 | 1.348 +- 0.014 | -0.021 +- 0.020 | -1.0 | 1.092 | 1.379 |
| B_emd B8 | 7 | 0.169 | 1.375 +- 0.010 | 1.379 +- 0.011 | 1.372 +- 0.016 | -0.006 +- 0.017 | -0.4 | 1.096 | 1.379 |
| B_emd B9 | 7 | 0.169 | 1.356 +- 0.009 | 1.371 +- 0.012 | 1.341 +- 0.011 | -0.030 +- 0.013 | -2.3 | 1.096 | 1.378 |
| B_emd B10 | 7 | 0.169 | 1.363 +- 0.006 | 1.361 +- 0.015 | 1.364 +- 0.008 | +0.003 +- 0.021 | +0.2 | 1.094 | 1.378 |
| B_emd B20 | 7 | 0.169 | 1.351 +- 0.004 | 1.338 +- 0.008 | 1.364 +- 0.007 | +0.026 +- 0.013 | +2.0 | 1.096 | 1.378 |
| V_dt B7 | 4 | 0.169 | 1.358 +- 0.011 | 1.363 +- 0.016 | 1.353 +- 0.014 | -0.010 +- 0.019 | -0.5 | 1.094 | 1.379 |
| B_emd_size256 B7 / B20 | 16 | 0.269 | 1.348 +- 0.006 / 1.339 +- 0.003 | | | -0.005 +- 0.006 / +0.021 +- 0.009 | -0.8 / +2.4 | 1.096 / 1.093 | 1.379 |
| B_emd_size B7 / B20 | 2 | 0.107 | 1.346 +- 0.027 / 1.366 +- 0.017 | | | -0.059 +- 0.018 / -0.007 +- 0.071 | -3.3 / -0.1 | 1.096 / 1.095 | 1.379 |
| B_emd_density B7 / B20, rho 0.01 | 6 | 0.134 | 1.156 +- 0.005 / 1.151 +- 0.007 | | | -0.011 +- 0.010 / +0.028 +- 0.013 | -1.1 / +2.2 | 1.046 / 1.049 | 1.159 |
| B_emd_density B7 / B20, rho 0.03 | 6 | 0.194 | 1.617 +- 0.016 / 1.592 +- 0.008 | | | -0.007 +- 0.018 / -0.024 +- 0.017 | -0.4 / -1.4 | 1.128 / 1.111 | 1.70 |
| V_rattle / V_rotor (rho 0.03, N = 256) | 16 | 0.308 | 1.628 +- 0.013 / 1.613 +- 0.015 | | | -0.020 +- 0.027 / +0.029 +- 0.020 | -0.8 / +1.4 | 1.136 / 1.131 | 1.70 |
| A_thermo B6.5 / B7 / B8, T = 1.0 | 6 | 0.169 | 1.344 / 1.357 / 1.383 (SE 0.006-0.014) | | | -0.013 / -0.027 / -0.010 (SE 0.02-0.03) | -0.5 / -1.3 / -0.3 | 1.09-1.10 | 1.379 |
| A_thermo, T = 0.95 (3 members) | 6 | 0.169 | 1.48-1.50 | | | -0.035 to +0.021 | -1.5 to +1.3 | 1.14 | - |
| A_thermo, T = 1.05 / 1.1 | 6 | 0.169 | 1.26-1.29 / 1.20-1.25 | | | | abs(z) <= 0.8 | 1.05-1.07 | - |
| **A_thermo B6.5, T = 0.9** | 6 | 0.169 | **95 +- 36** | 28.5 +- 15.4 | 161 +- 57 | **+133 +- 44** | +3.0 | 1.31 | - |
| **A_thermo B7, T = 0.9** | 6 | 0.169 | **12.1 +- 9.6** | 2.07 +- 0.26 | 22 +- 19 | +20 +- 19 | +1.1 | 1.21 | - |
| **A_thermo B8, T = 0.9** | 6 | 0.169 | **28 +- 18** | 11.2 +- 7.8 | 44 +- 28 | +33 +- 21 | +1.6 | 1.23 | - |
| C_hex (all 15 cells), transverse k | 1-2 | 0.524 | 1.288-1.349 | | | -0.011 to +0.042 | see text | 1.08-1.10 | 1.378 |

![S(k_min) by group](figures/christmas2026/health_S_kmin.png)

* **[measured]** At T = 0.9 all three members cluster. S(k_min) reaches
  204 in one B6.5 run (60 for B7, 105 for B8), and it grows from the first
  to the second half. For B6.5 the growth is +133 +- 44 (z = 3.0). These 18
  runs describe a condensing system, not a homogeneous gas. Every quantity
  from A_thermo at T = 0.9 (K, k_d, k_a) needs this caveat. The pilot
  density screen (PILOT_RESULTS §3) only looked at T = 1.
* **[measured]** Every other cell is a homogeneous gas. S(k_min) is
  1.15-1.16 at rho = 0.01, 1.34-1.38 at rho = 0.02 and 1.59-1.63 at
  rho = 0.03. Nothing grows significantly, apart from four cells at
  2.0-2.4 SE (B_emd B20 +0.026, B_emd B9 -0.030, B_emd_size256 B20
  +0.021, B_emd_density B20 rho 0.01 +0.028) and the 2-replica cells
  discussed below. These are changes of about 2% in S, of both signs. They
  are not clustering.
* **[observation]** S(k_min) lies well above the ideal mixture (1.09 at
  rho = 0.02). The dimers alone explain only about a quarter of the excess
  over 1. It lies slightly below the second-virial estimate: 1.35-1.38
  against 1.38 at rho = 0.02, 1.59-1.63 against 1.70 at rho = 0.03, and
  1.15-1.16 against 1.16 at rho = 0.01. **[hypothesis]** The rest of the
  excess comes from the non-bonded attraction between molecules, and the
  shortfall against 1/(1 + 2 B2 rho) at rho = 0.03 comes from third-virial
  terms and from k_min not being 0.
* **[observation]** Three 2-replica cells have large z: B_emd_size B7
  (-0.059 +- 0.018, z = -3.3, S *decreasing*), C_hex240 B10
  (+0.042 +- 0.015, z = +2.9) and C_hex480 B20 (+0.003 +- 0.0004,
  z = +6.9, a 0.2% change). With 2 replicas the SE is
  itself very uncertain, and neither shift points towards clustering.
* **[measured]** In the HEX boxes, S at the smallest k along z
  (0.0065-0.052) is 1.65-3.4 (3.8 with the doubled flux), well above the
  transverse value of about 1.32. **[observation]** This is the imposed
  density profile, not clustering. When the flux doubles (C_hex240_flux2),
  the excess S(k_z) - S(k_transverse) grows from 0.476 +- 0.038 to
  2.43 +- 0.23 for B7 (ratio 5.1 +- 0.6) and from 0.601 +- 0.029 to
  2.47 +- 0.09 for B20 (ratio 4.1 +- 0.25) [measured]. A density modulation
  whose amplitude is proportional to the flux gives a ratio of 4.
  **[observation]** B20 agrees (0.5 SE); B7 is 1.8 SE above, which is
  neither a confirmation nor a contradiction. Each cell has 2 replicas, so
  each SE has one degree of freedom, and the errors were combined in
  quadrature without pairing; this is a rough scaling check, not a
  verified identity.

### 1.6 FLAG and WARNING census

Source: `runs/*/*.txt` (lines containing `FLAG` or `WARNING:`),
`hex/*/*.txt`, `pooled/*/*.json`.

| kind | count | groups |
|---|---|---|
| `FLAG tau_int > T/40` on ND_geom / K_geom | 198 / 198 | every group that reacts. These are 198 of the 211 runs that react; B20 never is |
| on ND_bound / K_bound | 197 / 197 | same |
| on U_per_N | 189 | same |
| on T_meas (and the "T measured" header line) | 73 (+73) | NVE only: B_emd 29, B_emd_size256 15, B_emd_density 9, C_hex 16, V_dt 2, B_emd_size 2 |
| on T_trans / T_rot | 25 / 8 | NVE groups |
| on P | 5 | A_thermo, T = 0.9 (clustered) |
| **total FLAG lines** | **1163 in 198 runs** (1090 FLAGs on quantities plus the 73 repeated "T measured" header lines) | |
| `WARNING ND_bound drifts (> 3 SE)` | 29 | A_thermo 18, B_emd 4, B_emd_density 2, V_rattle 3, V_rotor 1, C_hex480 1 (see 1.4) |
| `WARNING zeta_full: lags capped at T_run/10` | 83 | every NVE group. zeta_full misses part of the chemical contribution (the transport section discusses it) |
| `WARNING tau_int > T_run/40` | one per FLAG above | |
| `x_D +- nan` in the run output | 134 | every NVE run. x_D has no per-run error |
| hex.py: `no significant transient in the interior slope; nothing skipped` | 26 | 26 of the 28 HEX runs |
| hex.py failures | 2 | `C_hex240/B6.5_r0`: "only 2 blocks start after skip 19526.2"; `C_hex960/B7_r0`: "only 0 blocks start after skip 43438.3" |
| pooled entries with zero or missing error | 82 | x_D in all 30 pooled cells that have it (0 or 1.7e-17); K_bound and k_d of all 9 B20 cells (B20 never reacts); every quantity of the 2 single-replica C_hex960 cells (se = null) |

* **[measured]** The FLAGs mark statistics whose tau_int exceeds 1/40 of the
  run: the composition, and quantities that follow it (U, K, and T in NVE).
  tau_int(N_D) is 800-1000 here, against a threshold of T/40 = 500 for
  the 20000 tau runs and 250 for the 10000 tau runs (A_thermo, V_rotor,
  V_rattle, B_emd_size). **[observation]** For these quantities the per-run
  error is uncertain by tens of percent, and the replica scatter in 1.4 is
  0.5-3.5 times the per-run SE (median about 1.4). Quote composition
  errors from the spread over replicas (the pooled jackknife), not from
  single runs.
* **[measured]** The zero errors are not results: x_D's error is 0 because
  `aggregate.py` uses the pooled composition in every jackknife sample. Its
  docstring says so. Use the error of K or N_D instead. B20's K and k_d
  errors are 0 because its composition is exactly constant. The C_hex960
  cells have no error because each has one run. Their HEX errors come from
  the blocks in `hex.py`.
* **[measured]** The two hex.py failures happened because `--skip auto`
  placed the start of the stationary interval at 19526, near the end of
  a 20000 tau run, and at 43438, beyond the end of the C_hex960 run
  (24000 tau sampled after 15000 tau of equilibration). These failures belong to the
  HEX section and the hex.py fix of ANALYSIS_HANDOVER §2. Both runs were reanalysed with
  the fixed hex.py and are now in section 4 (4.6: B7 at Lz = 960 is borderline
  stationary).

### 1.7 Integrator check: V_rotor against V_rattle

B7, rho = 0.03, N = 256, CSVR at T = 1, 10000 tau, 16 replicas each.
Sources: `pooled/V_rotor/V_rotor__B7.json` and
`pooled/V_rattle/V_rattle__B7.json` (jackknife; K_bound, k_d, T);
`runs/V_ro*/*.json` and `summaries/V_ro*/*.json` (mean over replicas +- SE;
the rest); MC reference: `data/finite_density_K.json` (Vlugt MC, N = 256,
rho = 0.03; the seeds 17.31, 18.18 and 17.89 listed in the file give
17.79 +- 0.26 dimers, and K = 3.125 +- 0.059 with the error propagated
through dlnK/dlnN_D = 1 + 4N_D/(N - 2N_D) = 1.32).

| quantity | rotor | RATTLE | z (rotor - RATTLE) |
|---|---|---|---|
| K_bound | 2.909 +- 0.103 | 3.053 +- 0.090 | -1.1 |
| N_D (geometric) | 16.84 +- 0.46 | 17.48 +- 0.39 | -1.1 |
| k_d | (1.626 +- 0.062)e-3 | (1.547 +- 0.046)e-3 | +1.0 |
| T | 1.00006 +- 0.00013 | 0.99994 +- 0.00021 | +0.5 |
| U per molecule | -0.837 +- 0.016 | -0.860 +- 0.014 | +1.1 |
| mean pair energy of dimers | -8.6808 +- 0.0008 | -8.6837 +- 0.0012 | +2.0 |
| pressure | 0.02399 +- 0.00007 | 0.02390 +- 0.00006 | +1.0 |
| S(k_min = 0.308) | 1.613 +- 0.015 | 1.628 +- 0.013 | -0.8 |
| K against MC (3.125 +- 0.059), MD and MC errors | z = -1.8 | z = -0.7 | |
| N_D against MC (17.79 +- 0.26), MD and MC errors | z = -1.8 | z = -0.7 | |

![Rotor against RATTLE](figures/christmas2026/health_rotor_vs_rattle.png)

* **[measured]** Rotor and RATTLE agree within errors in K, N_D, k_d, U, P,
  S and T (|z| <= 1.1). The mean bonded-pair energy differs by
  0.0029 +- 0.0014 (z = 2.0, 0.03%). This is a borderline difference in a
  quantity that is very precise.
* **[observation]** As in the pilot (PILOT_RESULTS §2), the rotor lies
  below the MC dimer count (z = -1.8 with the MC seed error included), and
  RATTLE agrees with MC (z = -0.7). The rotor-RATTLE difference itself is
  only 1.1 SE, so the campaign does not establish a rotor bias. It does not
  rule one out either: the rotor's K is 4.7% +- 4.5% lower, and its k_d is
  5% +- 5% higher. The MC SE comes from only 3 seeds.
* **[measured]** Production uses RATTLE, which is consistent with the MC
  reference at this state point.

### 1.8 Timestep check: V_dt (dt = 1.25e-4) against B_emd B7 (dt = 2.5e-4)

B7, T = 1, rho = 0.02, N = 1024, NVE, 4 replicas (V_dt) against 7 (B_emd).
Sources: `pooled/V_dt/V_dt__B7.json`, `pooled/B_emd/B_emd__B7.json`
(jackknife). The ratio error adds the relative errors in quadrature.

| quantity | V_dt (dt 1.25e-4) | B_emd B7 (dt 2.5e-4) | ratio V_dt / B_emd | z |
|---|---|---|---|---|
| lambda_0 | 0.573 +- 0.015 | 0.566 +- 0.016 | 1.011 +- 0.040 | +0.3 |
| lambda_eq | 1.015 +- 0.022 | 1.008 +- 0.019 | 1.007 +- 0.029 | +0.2 |
| lambda_R | 0.442 +- 0.024 | 0.442 +- 0.011 | 1.001 +- 0.059 | +0.0 |
| eta | 0.1190 +- 0.0052 | 0.1231 +- 0.0039 | 0.967 +- 0.052 | -0.6 |
| D_12 | 5.14 +- 0.16 | 5.42 +- 0.17 | 0.949 +- 0.042 | -1.2 |
| K_bound | 2.88 +- 0.14 | 2.796 +- 0.044 | 1.030 +- 0.054 | +0.6 |
| k_d | (1.609 +- 0.087)e-3 | (1.627 +- 0.028)e-3 | 0.989 +- 0.056 | -0.2 |
| T | 1.0039 +- 0.0028 | 0.9974 +- 0.0027 | 1.0065 +- 0.0040 | +1.7 |
| L_EE / L_DD / L_ED | 1.023 / 0.01675 / -0.0864 | 1.003 / 0.01730 / -0.0872 | 1.020 / 0.968 / 0.991 | +0.7 / -0.7 / +0.3 |

![V_dt against B_emd B7](figures/christmas2026/health_Vdt_vs_Bemd.png)

* **[measured]** Halving the timestep changes none of the transport or
  kinetic quantities beyond 1.2 SE. If the timestep error goes as dt^2,
  the relative bias at the production dt is (4/3)(1 - ratio). This gives
  (1 SE; 95% interval = +- 2 SE):

| quantity | bias at dt = 2.5e-4 | approx. 95% interval |
|---|---|---|
| lambda_0 | -1.4 +- 5.3% | -12% to +9% |
| lambda_eq | -0.9 +- 3.9% | -9% to +7% |
| lambda_R | -0.2 +- 7.8% | -16% to +16% |
| eta | +4.4 +- 7.0% | -10% to +18% |
| D_12 | +6.9 +- 5.6% | -4% to +18% |
| K_bound | -4.0 +- 7.2% | -18% to +10% |
| k_d | +1.4 +- 7.5% | -14% to +16% |

  (source: `pooled/V_dt/V_dt__B7.json`, `pooled/B_emd/B_emd__B7.json`;
  `dt_bias_production_*` in `01_health.json`). **[observation]** The
  jackknife errors rest on 4 (V_dt) and 7 (B_emd) replicas, so these
  intervals are themselves rough. The test excludes timestep biases of
  about 10-20% but not of a few percent. The production timestep
  dt = 2.5e-4 is adequate at the present precision; a bias of up to
  about 18% in D_12 or eta is not excluded at 2 SE.
* **[observation]** The pooled temperatures differ by 0.0065 +- 0.0039
  (z = 1.7). That is the replica scatter of NVE temperatures (1.2), not a
  timestep effect. The transport coefficients are not corrected to a
  common T.
* **[observation]** D_12 is the largest difference (5% lower at the
  smaller dt, z = -1.2). It is not significant. A V_dt with more replicas
  would be needed to resolve a bias of a few percent.

### 1.9 Summary and open issues

* The integrator is healthy. Energy is restored with a mean abs(f - 1) of
  3e-5 to 1.15e-4 per group at the production dt (max 1.26e-4); it falls
  as about 1/sqrt(N), consistent with incoherent per-molecule errors
  (fluctuation or random-walk drift, not separable here), and as
  dt^(2.95 +- 0.04) [measured / observation]. Momentum, constraints and
  orientations hold at round-off, and there are no bonding conflicts
  [measured].
* CSVR temperatures are exact to 4e-4. NVE replicas scatter by SD
  0.004-0.011 around T = 1; no B_emd group mean differs from 1 beyond
  1.3 SE [measured]. For B20 the spread is set by U at the reset instant
  (corr(E_target, T) = 1.00) [measured]; for the reactive members about
  half of the variance is each run's own sampling error, and the rest
  (0.0067 pooled) is close to B20's 0.0052 [observation].
* Cost: 443 core-h of run time against 378 predicted (1.17x). The
  C_hex960 runs took 14.6 h. The charged core-h is at least 455 (not in
  the archive; check `sacct`) [measured / estimate].
* The main state point shows no significant composition drift. Its mean
  is 1.7% (1.9 SE) below the finite-density start value of 49; B7 alone
  is 2.9 SE below [measured]. **Open:** at rho = 0.03 the inserted
  composition was 13% low, so the frozen B20 control has 57 dimers against
  65.9 for B7.
* **Open (major):** the A_thermo runs at T = 0.9 cluster (S(k_min) up to
  204, growing; N_D rising by up to 111 dimers per run). The state is
  phase-separating or condensing at rho = 0.02 [observation]; these data
  cannot tell nucleation from spinodal decomposition. Data at T = 0.9
  should be excluded from, or flagged in, the van 't Hoff and Arrhenius
  analysis.
* Integrator and timestep checks pass at the 1-1.2 SE level. The rotor is
  1.8 SE below MC (MC seed error included; pilot: similar), but only
  1.1 SE from RATTLE; RATTLE is 0.7 SE from MC [measured]. The timestep
  test excludes biases of 10-20% but not a few percent (D_12:
  +6.9 +- 5.6% at production dt if the error goes as dt^2) [measured].
* **Open:** per-run composition errors (tau_int > T/40 in 198 runs) differ
  from the replica scatter by a factor 0.5-3.5 between cells (median about
  1.4). Use the replica-pooled errors.
* **Open:** the `--skip 2000` comparison of the handover needs the raw data
  on the cluster. hex.py failed on 2 runs in the archive; both were reanalysed with the
  fixed tool (section 4.6).
