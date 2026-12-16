# rfmd input and output reference

This file describes the input file and the output files of `rfmd` as
implemented in `src/run.rs`, `src/kinetics.rs`, `src/nemd.rs`,
`src/potential.rs`, `src/engine.rs` and `src/bin/rfmd.rs` at commit `8777d79`
(main, including the merges of the run-core and HPC work packages). Where
this file and the code disagree, the code is right; please correct this
file.

Reduced units throughout: `sigma_0 = epsilon_0 = k_B = 1`, molecule mass
`M = 1`, time `tau = sigma_0 (M / epsilon_0)^(1/2)`. "time" below means
reduced time, "steps" production time steps of length `Dt`.

## Running

```bash
rfmd INPUT.json
```

`rfmd` reads one JSON file, runs (or continues) the simulation and writes
into the directory `Output`, resolved **relative to the directory that
contains the input file** (not the current directory). Example:
`rfmd examples/inputs/smoke.json` with `"Output": "out"` writes to
`examples/inputs/out/`. Nothing is printed to stdout; warnings and errors go
to stderr.

### Exit codes (`src/bin/rfmd.rs`)

| code | meaning |
|---|---|
| 0 | finished: production complete (also when the checkpoint already shows a finished run, in which case nothing is done) |
| 1 | error during the run (invalid combination of inputs, I/O error, checkpoint of another input, damaged output); message on stderr |
| 2 | usage error, input file unreadable or not valid input JSON (unknown field, missing field, wrong type) |
| 3 | stopped by SIGTERM, SIGINT or SIGUSR1 before the end; a checkpoint was written (or, if the signal came during the preparation, nothing was written and the rerun repeats the deterministic preparation). Rerun the same input to continue. `hpc/run_tasks.sh` resubmits on 3 |

### Restart and extension

Rerunning the same input continues from `checkpoint.json` bit for bit. The
checkpoint stores a hash of the input; it ignores `Label`, `Output`,
`CheckpointEvery` and `Production.Time`, and leaves out zero values of
`Production.EquilibrationTime` and `Sampling.SegmentTime`. Any other change
is refused (exit 1). Raising `Production.Time` extends a finished or
interrupted run; lowering it below the steps already done is an error. To
start over, delete `checkpoint.json` and `checkpoint.prev.json` or the whole
output directory.

## Input

JSON object. All structures reject unknown fields (`deny_unknown_fields`), so
a misspelt name is an error rather than silently ignored. Names are
PascalCase except inside `Potential`, whose names are snake_case. "required"
means there is no default.

### Top level (`Input`, src/run.rs)

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `Label` | string | `""` | free text, copied to `summary.json` | - |
| `Potential` | object | required | pair potential parameters, see below | - |
| `Offset` | number | `0.5` | site offset `a`: the interaction site is `s = X - a u` | length |
| `Inertia` | number | `0.25` | moment of inertia `I` (dumbbell of two `M/2` atoms: `a^2`) | `M sigma^2` |
| `Integrator` | `"Rotor"`, `"Rattle"` or `{"Lincs": k}` | `"Rotor"` | production integrator: rigid rotor, RATTLE dumbbell, or LINCS dumbbell with `k` iterations of the lengthening correction | - |
| `N` | integer | required | number of molecules | - |
| `Density` | number | required | number density `N / V` of molecules | `sigma^-3` |
| `BoxShape` | `[x, y, z]` | cube | relative edge lengths, scaled to the density (e.g. `[1, 1, 8]` for HEX) | - |
| `Temperature` | number | required | temperature of the preparation, of the CSVR thermostat, and of the initial kinetic energy | `epsilon / k_B` |
| `Dimers` | integer | required | dimers inserted in the initial random gas (with Boltzmann-distributed internal coordinates) | - |
| `Seed` | integer (u64) | required | seed of the Xoshiro256++ generator (initial state, Langevin and CSVR noise) | - |
| `Dt` | number | required | production time step | `tau` |
| `Skin` | number | `0.5` | Verlet-list skin; the list radius is `r_cut + Skin` | length |
| `Preparation` | object | required | see below | - |
| `Production` | object | required | see below | - |
| `Sampling` | object | see below | sampling intervals; if given, all its fields except `SegmentTime` must be given | - |
| `Kinetics` | object | see below | radii of the dimer definitions | - |
| `Hex` | object or absent | absent | heat-exchange NEMD along `z` (needs NVE) | - |
| `Output` | string | `"out"` | output directory, relative to the input file's directory | - |
| `CheckpointEvery` | number | `1800` | wall-clock seconds between checkpoints (one is also written at the end and on a stop signal) | s |

### `Potential` (`Params`, src/potential.rs)

Copy these from a row of `data/family_geometry.json` (`rows[k].params`);
do not edit them by hand. See docs/DERIVATIONS.md §1 for their meaning.

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `eps_b` | number | required | depth of the inner (bonded) well, `Ub(r_b) = -eps_b` | `epsilon` |
| `sigma_b` | number | required | inner LJ diameter; bond length `r_b = 2^(1/6) sigma_b` | length |
| `r_h` | number | required | position of the barrier top | length |
| `u_h` | number | required | energy of the barrier top (aligned patches); also the threshold of the "bound" definition | `epsilon` |
| `theta_max_deg` | number | required | patch half-angle at the middle of the smooth edge | degrees |
| `dtheta_deg` | number | required | half-width of the smooth patch edge | degrees |
| `r_cut` | number | required | LJ cut-off | length |
| `lj_only` | bool | `false` | plain truncated-shifted LJ everywhere (the `Llj` switch of the MC code) | - |

### `Preparation` (src/run.rs)

The preparation always uses the rigid-rotor integrator with Langevin BAOAB,
whatever `Integrator` says; at its end the kinetic energy is set to its
canonical mean `(5N - 3) T / 2` (zero total momentum), which defines the
NVE energy.

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `LangevinTime` | number | required | length of the Langevin preparation | `tau` |
| `Friction` | number | `1.0` | Langevin friction coefficient | `tau^-1` |
| `Dt` | number | production `Dt` | time step of the preparation | `tau` |

### `Production` (src/run.rs)

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `Time` | number | required | sampled production time (extendable, see Restart) | `tau` |
| `Ensemble` | `"Nve"` or `{"Csvr": tau_T}` | required | NVE, or stochastic velocity rescaling with coupling time `tau_T` | `tau` |
| `RestoreEvery` | number | `100` | NVE: every this many time units the velocities are scaled so that the total energy equals its target exactly (removes slow numerical drift; factor `1 +- O(1e-5)`) | `tau` |
| `EquilibrationTime` | number | `0` | production dynamics run after the preparation and before sampling starts, on top of `Time`; nothing is sampled or written, the output clock runs at `t < 0`; at its end all statistics restart and the NVE energy target becomes the current total energy | `tau` |

### `Sampling` (src/run.rs)

Intervals are converted to whole numbers of steps (`round(x / Dt)`, at least
1). `SeriesStride` and `ModesStride` must be multiples of `ObserveStride`.

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `ObserveStride` | number | `0.01` | interval of the observed force pass: fluxes, correlators, flux integrals, averages | `tau` |
| `SeriesStride` | number | `0.5` | interval of the rows of `series.bin` | `tau` |
| `KineticsStride` | number | `0.002` | interval of the chemical-state updates (also done on every observed step); sets the time resolution of `events.csv` | `tau` |
| `MsdStride` | number | `0.1` | interval of the MSD samples | `tau` |
| `ModesStride` | number | `0.25` | interval of the rows of `modes.bin` | `tau` |
| `Modes` | list of integers | `[1, 2, 3]` | wave numbers `2 pi m / L_k` along each axis for each `m` | - |
| `Correlator` | `[p, m, levels]` | `[16, 2, 24]` | multi-tau correlator: `p` lags per level, averaging factor `m`, number of levels | - |
| `SegmentTime` | number | `0` (off) | interval of snapshots of the cumulative correlators and flux integrals in `correlators_segments.bin`; a multiple of `ObserveStride` | `tau` |

### `Kinetics` (`KineticsConfig`, src/kinetics.rs)

Radii are site-site distances. See docs/DERIVATIONS.md §4.

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `RGeom` | number | `0.8` | geometric dimer: `r < RGeom`, orientation ignored (the MC convention; defines `K`) | length |
| `RCore` | number | `0.7` | core: `r < RCore` with both patches aligned (`g_i g_j > 0`); a free pair in the core whose radial energy is below `u_h` becomes bound | length |
| `RFree` | number | `1.0` | a bound pair dissociates when `r > RFree` (hysteresis) | length |

### `Hex` (src/nemd.rs)

Heat-exchange NEMD along `z`; needs `"Ensemble": "Nve"`. Slab 0 is cooled,
slab `Slabs/2` heated, every `Period` steps by `dQ = 2 Flux A Dt Period`
(`A = L_x L_y`). `ProfileStride` must be a multiple of `ObserveStride`,
`BlockTime` a multiple of `ProfileStride`.

| name | type | default | meaning | unit |
|---|---|---|---|---|
| `Slabs` | integer | required | number of slabs, even and >= 2 | - |
| `Flux` | number | required | heat flux through each half of the box | `epsilon / (sigma^2 tau)` |
| `Period` | integer | `1` | steps between exchanges (>= 1) | steps |
| `Bins` | integer | required | profile bins along `z`, a multiple of `Slabs` | - |
| `ProfileStride` | number | `0.1` | interval of the profile samples | `tau` |
| `BlockTime` | number | `100` | length of one profile block (one row of `profiles.bin`) | `tau` |

### Example

`examples/inputs/smoke.json` is a complete input: member B7 (parameters
copied verbatim from `data/family_geometry.json`), `N = 256`,
`rho = 0.02`, `T = 1`, RATTLE, `Dt = 2.5e-4`, NVE. `Dimers = 11` is the
ideal-mixture equilibrium count `N_D = K (N - 2 N_D)^2 / V` for
`K = K_T1` of B7 (11.43, rounded), the same rule as `"Dimers": "auto"` in
`hpc/make_campaign.py`. Preparation 20 time units at `Dt = 1.25e-4`,
production 200 time units: about 30 s of wall time on one core. JSON has no
comments, so this explanation lives here.

## Output

All files are in the directory `Output`. Binary files are raw little-endian
float64 (`<f8`) rows without header; each has a JSON companion with the
layout. The output clock `t` starts at 0 at the beginning of the sampled
production.

### `series.bin` + `series.json`

One row every `SeriesStride`. `series.json`: `columns` (the names below),
`dtype`, `stride` (time between rows), `volume`, `n`.

Columns (`SERIES_COLUMNS`):

| column(s) | meaning |
|---|---|
| `t` | time |
| `U` | total potential energy |
| `Ktr` | translational kinetic energy |
| `Krot` | rotational kinetic energy |
| `ND_geom` | number of geometric dimers at the last chemical update |
| `ND_bound` | number of bound (committed) dimers |
| `Pxx`, `Pxy`, `Pxz`, `Pyx`, `Pyy`, `Pyz`, `Pzx`, `Pzy`, `Pzz` | instantaneous molecular pressure tensor **times volume**, `P V` (row-major, not symmetric), energy units |
| `IJx`, `IJy`, `IJz` | time integral from 0 to `t` of the energy current `J` (the extensive current, `J = d/dt sum_i e_i X_i`) |
| `IPxx`, `IPxy`, `IPxz`, `IPyx`, `IPyy`, `IPyz`, `IPzx`, `IPzy`, `IPzz` | time integral of `P V` |
| `IJDx`, `IJDy`, `IJDz` | time integral of the bound-dimer mass flux `J_D = sum_{i bound} V_i` |
| `IJGx`, `IJGy`, `IJGz` | time integral of the geometric-dimer mass flux (same sum over molecules in geometric dimers) |

The integrals use the trapezoidal rule at `ObserveStride`. Einstein-Helfand
transport coefficients follow from their increments over any lag.

### `correlators.json`

Multi-tau autocorrelations `<x(0) x(t)>` of the channels below, averaged
over time origins and **not** mean-subtracted. Keys: `channels`,
`lags_and_values` (list of `[lag time, [value per channel]]`, shortest lag
first), `means` (time average of each channel), `samples`, `volume`,
`temperature`.

Channels (`CORRELATOR_CHANNELS`), all extensive (no division by `V`):

| channel(s) | meaning |
|---|---|
| `Jx`, `Jy`, `Jz` | energy current `J` |
| `Pxy`, `Pxz`, `Pyz` | symmetric off-diagonal stress `((PV)_ab + (PV)_ba)/2` |
| `Nxy`, `Nyz`, `Nzx` | normal stress differences `((PV)_xx-(PV)_yy)/2`, `((PV)_yy-(PV)_zz)/2`, `((PV)_zz-(PV)_xx)/2` |
| `Ptr` | `tr(P V)/3` (bulk viscosity: subtract the squared mean) |
| `JDx`, `JDy`, `JDz` | bound-dimer mass flux `J_D` |
| `JpJDx`, `JpJDy`, `JpJDz` | `J + J_D` (its autocorrelation gives the cross term `L_ED`) |
| `Axy`, `Axz`, `Ayz` | antisymmetric stress `((PV)_ab - (PV)_ba)/2` (rotational viscosity) |

### `correlators_segments.bin` + `correlators_segments.json` (only with `SegmentTime > 0`)

One row every `SegmentTime`: snapshots of the cumulative correlator
accumulators and flux integrals, all counted from the start of the
sampling, so the difference of two rows is the contribution of the segment
between them (independent Green-Kubo estimates, hence error bars from one
run). Row layout: `step`, `t`, `samples`; the 18 flux integrals (`IJ` 3,
`IPV` 9, `IJD` bound 3, `IJD` geometric 3, as in `series.bin`); the 19
channel sums (mean = sum / samples); then for each lag of `lags`: the count
and the 19 correlation sums (correlation = sums / count). The JSON gives
`dtype`, `columns` (row length), `layout`, `channels`, `lags` (lag times),
`segment_time`, `volume`, `temperature`.

### `modes.bin` + `modes.json`

One row every `ModesStride`. `modes.json`: `wave_vectors` (list of
`[qx, qy, qz]`; for each `m` of `Modes`, the axes x, y, z in that order),
`dtype`, `stride`, `layout`. Row: `t`, then per wave vector 8 values,
the real and imaginary parts (`sum cos(q.X_i)`, `sum sin(q.X_i)` with the
weights below) of

1. density (weight 1),
2. energy (weight `e_i = V_i^2/2 + I w_i^2/2 + phi_i`),
3. bound-dimer density (weight 1 if `i` is bound),
4. longitudinal momentum (weight `q.V_i / |q|`).

Row length `1 + 8 x (number of wave vectors)`.

### `profiles.bin` + `profiles.json` (HEX runs only)

One row per block of `BlockTime`. Row: `t` (end of the block), `exchanged`
(energy added to the hot slab since the start of the sampling), then for
each of the `Bins` bins along `z` (bin `b` covers
`[b, b+1) L_z / Bins` of the wrapped centre of mass) the columns
`BIN_COLUMNS`:

| column | meaning |
|---|---|
| `n` | mean number of molecules in the bin per sample |
| `T_trans` | `<V^2>/3` of the molecules in the bin (translational temperature, `M = 1`) |
| `T_rot` | `<I w^2>/2` (rotational temperature, two degrees of freedom) |
| `x_bound` | fraction of the bin's molecules in a bound dimer |
| `x_geom` | fraction in a geometric dimer |
| `phi` | mean potential energy per molecule, `phi_i = 1/2 sum_j u_ij` |

Row length `2 + 6 x Bins`. `profiles.json`: `dtype`, `bins`, `lz`, `area`,
`flux`, `slabs`, `block_time`, `layout`, `bin_columns`. The analysis is
`tools/hex.py`.

### `events.csv`

Header `t,kind,i,j,energy,lifetime`; one line per association or
dissociation of the bound definition.

| column | meaning |
|---|---|
| `t` | time of the chemical update at which the event was detected (resolution `KineticsStride`) |
| `kind` | `1` association, `-1` dissociation |
| `i`, `j` | molecule indices (0-based) |
| `energy` | association: radial pair energy `mu/2 (v_rel . r_hat)^2 + u_ij` (`mu = 1/2`) at the event; dissociation: written as `0` |
| `lifetime` | dissociation: time the bond existed; association: `0` |

Known issue: the doc comment of `Event::energy` (src/kinetics.rs:62-63) says
a dissociation records "the pair energy at the last update before leaving",
but the code (src/kinetics.rs:193) writes `0.0`. This is being fixed
elsewhere; until then the `energy` of dissociation lines carries no
information.

### `censored.csv`

Header `i,j,age`: the bonds still alive at the last checkpoint and their age,
for censored lifetime statistics.

### `msd.json`

`{"lag_msd": [[lag time, msd], ...]}`: mean squared displacement of the
(unwrapped) centres of mass per molecule, from the order-n algorithm with
samples every `MsdStride` (10 lags per block level; the number of levels
follows from the first `Production.Time`).

### `summary.json`

Averages are over the observed samples of the sampled production.

| key | meaning |
|---|---|
| `label` | `Label` of the input |
| `version` | crate version (`Cargo.toml`) |
| `git` | `git describe --always --dirty --abbrev=12` of the source tree at build time (`"unknown"` outside git) |
| `input_hash` | hash of the input as used for restarts (hex) |
| `steps`, `time` | production steps done and the corresponding time |
| `finished` | `steps` reached `Production.Time` |
| `volume` | box volume |
| `samples` | number of observed samples |
| `potential_per_molecule` | `<U> / N` |
| `temperature` | `2 <K> / (5N - 3)` |
| `temperature_trans` | `2 <K_tr> / (3N - 3)` |
| `temperature_rot` | `<K_rot> / N` |
| `pressure` | `<tr(P V)/3> / V` |
| `nd_geom`, `nm_geom` | mean numbers of geometric dimers and of monomers (`N - 2 N_D`) |
| `K_geom_ratio_of_means` | `V <N_D> / <N_M>^2` (geometric definition) |
| `nd_bound` | mean number of bound dimers |
| `geom_pair_energy_mean`, `geom_pair_energy_var`, `geom_pair_r_mean`, `geom_pair_samples` | statistics of the pair energy and distance over geometric dimer pairs (`r < RGeom`) |
| `associations`, `dissociations` | events of the bound definition |
| `core_entries` | entries of aligned pairs into the core, including short collision complexes |
| `conflicts` | second bonding candidates of an already bonded molecule (ignored; should be 0) |
| `bonds_alive` | bound pairs at the last checkpoint |
| `energy_restores`, `mean_abs_restore_factor_minus_1` | NVE energy restorations and their mean `|f - 1|` |
| `max_bond_error`, `max_rotor_norm_error` | largest relative bond-length error of the dumbbells `||b|/l - 1|` (0 for rotors) and largest `||u| - 1|` |
| `list_builds` | neighbour-list builds of the production engine |
| `wall_seconds` | wall time including the preparation |
| `us_per_molecule_step` | `wall_seconds` per molecule and production step, in microseconds |
| `preparation` | object: `langevin_steps`, `dt`, `seconds`, `dimers_inserted`, `energy_target`, `list_builds`, `equilibration_steps`, `equilibration_time`; after an equilibration also `equilibration` (`time`, `energy_target`, `bound`, `geometric`) |
| `hex_energy_added` | HEX: energy added to the hot slab (`null` otherwise) |
| `equilibration_steps`, `equilibration_time`, `equilibration_wall_seconds` | the equilibration done (`EquilibrationTime`) and its wall time |
| `production_wall_seconds` | wall time of the sampled production only |
| `us_per_molecule_step_production` | `production_wall_seconds` per molecule and step, in microseconds (the number for `hpc/cost.py --us`) |
| `max_abs_momentum` | largest `|sum_i V_i|` seen at the series rows; should stay at round-off level |
| `host` | host name of the machine |
| `slurm_job_id`, `slurm_array_task_id` | from the environment (`null` outside Slurm) |

### `input.used.json`

The input as parsed, with every default filled in (written at each
checkpoint).

### `checkpoint.json`, `checkpoint.prev.json`, `checkpoint.tmp`

`checkpoint.json` holds the complete state (molecules, dumbbells, random
generator, chemical state, all accumulators, row counts of the output
files, timings). Keys: `input_hash`, `step`, `mol`, `dumbbells`, `rng`,
`kinetics`, `sampler`, `energy_target`, `restores`, `restore_sum`,
`wall_seconds`, `prep`, `profiles`, `events_bytes`, `equilibration_step`,
`production_time`, `equilibration_wall_seconds`, `production_wall_seconds`,
`max_abs_momentum`. It is written every `CheckpointEvery` seconds, at the end
and on a stop signal: first to `checkpoint.tmp`, then the old checkpoint is
renamed to `checkpoint.prev.json` and the new one into place. On restart the
binary and CSV outputs are cut back to the lengths the checkpoint counts. A
damaged `checkpoint.json`, or a missing one next to a `checkpoint.tmp`, makes
`rfmd` continue from `checkpoint.prev.json` with a warning on stderr.

## Pending merge

Names announced by parallel work packages that are not in the code at
`8777d79`. Their behaviour is not described here; the integrator should add
them to the sections above after the merge.

* `tools/analyse.py`: options `--skip`, `--dH auto`; output `lambda_eq`
* `tools/hex.py`: `--skip auto`, `--margin-length`
* `tools/aggregate.py`

Already merged at `8777d79` and documented above: `Production.EquilibrationTime`,
`Sampling.SegmentTime`, the summary keys `production_wall_seconds`,
`us_per_molecule_step_production`, `max_abs_momentum`, `host`,
`slurm_job_id`, `slurm_array_task_id`, the files `correlators_segments.bin`,
`correlators_segments.json` and `checkpoint.prev.json`, and the scripts
`hpc/pack.py` and `hpc/resubmit.sh` (see docs/CAMPAIGN.md).
