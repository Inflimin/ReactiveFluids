# Running a campaign on DelftBlue

All runs are independent single-core `rfmd` processes. `hpc/pack.py` packs
them into Slurm array elements of C cores (default 16); an element works
through its list longest run first as a queue, so a core takes the next run
as soon as it frees up. Runs checkpoint (atomically) every 30 minutes and on
the wall-time warning, and the batch script resubmits interrupted elements,
so a long campaign survives the wall-time limit.

## Once per machine

```bash
git clone https://github.com/Inflimin/ReactiveFluids.git && cd ReactiveFluids
```

```bash
hpc/build.sh
```

`hpc/build.sh` needs Rust >= 1.88 (its header shows how to install a user
toolchain). It refuses a working tree with uncommitted changes
(`RF_ALLOW_DIRTY=1` overrides, for tests only) and writes
`hpc/bin/rfmd-<cpu>.provenance.json` (git describe, `rustc -V`, RUSTFLAGS,
date, host, sha256 of the binary). Every launch of a run records the same
sha256 in the run's `launches.jsonl`, so each trajectory can be traced to the
exact binary.

Then edit the cluster-specific lines at the top of `hpc/delftblue.sbatch`:
`--account` (from `sacctmgr show assoc user=$USER format=account`),
`--partition` and, if needed, `--time`. Not verified from outside the
cluster, so check once:

- the partition's wall-time limit (`sinfo -o "%P %l"`);
- whether `sbatch` works from a compute node (the batch script resubmits
  itself from there; if not, use `hpc/resubmit.sh` from a login node);
- `bash --version` on a compute node: the worker uses `wait -n -p` with
  bash >= 5.1 patch 10 and polls its runs once a second on older bash (RHEL 9
  has 5.1.8, whose `wait -n` breaks after a trapped signal: the worker would
  spin forever after a stop; it now polls there, and falls back to polling if
  `wait -n` misbehaves anyway);
- that `flock` locks on the campaign file system are seen by all nodes
  (a Lustre client mounted with `localflock` would make them node-local).

The worker scripts have an end-to-end test (2-4 minutes, at most 3 small
runs at a time):

```bash
RFMD=hpc/bin/rfmd hpc/test_worker.sh $HOME/scratch/test_worker
```

## A campaign

```bash
python3 -I hpc/make_campaign.py campaigns/christmas2026.json $HOME/scratch/xmas
```

```bash
python3 -I hpc/pack.py $HOME/scratch/xmas --cores 16
```

```bash
python3 -I hpc/cost.py $HOME/scratch/xmas
```

`pack.py` writes `elements/<k>.txt` (`tasks.txt` stays the master list) and
`packing.json`. It chooses the smallest number of elements whose predicted
wall time stays below the `--time` limit minus 20% (`--margin`); `--elements
E` overrides. `cost.py` prints the work, the core-hours Slurm charges
(C x the wall time of each element) and the predicted wall time per element.
At the default 0.09 us per molecule-step `christmas2026` is 378 core-h of
work (256 runs, preparation, equilibration and production counted); packed
onto 2 elements of 16 cores it is charged 380 core-h (11.8-11.9 h per
element), against 624 core-h for 16 consecutive blocks of 16 runs. More
elements finish sooner but cost more, because one core of some element still
holds the longest run (a `C_hex960` run, 10.9 h).

Measure the speed on the cluster before submitting everything: submit only
element 0 as a pilot, wait for the first checkpoint (30 min), read
`us_per_molecule_step` in a run's `out/summary.json` and rerun `cost.py --us
<value>`. To pack with the measured speed, repack (`pack.py --force --us
<value>`) and submit only before any element is queued; with the pilot
running, keep the packing: a slower speed only lengthens the elements, and an
element that reaches the time limit is checkpointed and resubmitted.

```bash
hpc/submit.sh $HOME/scratch/xmas 16 --array=0 --account=research-FACULTY-DEPARTMENT
```

```bash
hpc/submit.sh $HOME/scratch/xmas 16 --array=1-$(( $(ls $HOME/scratch/xmas/elements/*.txt | wc -l) - 1 ))
```

`submit.sh CAMPAIGN [CORES] [sbatch options]` packs the campaign if
`elements/` is missing, sets `--array` to all element files unless given, and
saves the other sbatch options (here `--account`) in `CAMPAIGN/sbatch_opts`;
every resubmission reuses them. Submitting element 0 again while the pilot
still runs is harmless: its runs are locked and the second worker skips them.

Progress:

```bash
python3 -I hpc/status.py $HOME/scratch/xmas
```

It counts runs as `done`, `partial` (checkpointed), `pending`, `FAILED` and
`locked` (being run now, or its worker was killed hard) and writes
`status.csv`. In each run directory:

- `DONE`: the run finished (rfmd exit 0);
- `FAILED`: rfmd exited with an error; the file holds the exit code, date
  and host, and `stderr.log` the message (after the last
  `=== launch TIME HOST ===` line). The next launch retries the run and
  removes `FAILED`;
- `.lock`: the `flock` lock a worker holds while it runs the directory;
  the file itself stays and means nothing when no one holds it;
- `launches.jsonl`: one launch and one exit record per launch (time, host,
  Slurm job and array ids, sha256 of rfmd, exit code, outcome).

An element whose runs were stopped at the wall-time limit exits 3 and
resubmits itself (at most `MAX_RESUBMIT` = 12 times), even if another of its
runs failed. Resubmit by hand, after fixing failed runs or when the automatic
resubmission did not happen, with

```bash
hpc/resubmit.sh $HOME/scratch/xmas
```

which submits exactly the elements that `status.py --unfinished-elements`
lists (those holding a run that is neither `DONE` nor `FAILED`), with the
saved options. Check `squeue -u $USER` first: an element still queued would
be submitted twice (harmless for the results, but charged).

## Analysis

Equilibrium runs (groups `A_*`, `B_*`, `V_*`), one or several runs at once:

```bash
python3 -I tools/analyse.py RUN/out [RUN/out ...] --json result.json
```

```bash
python3 -I tools/analyse.py RUN/out --skip 2000 --json result_skip2000.json
```

The sampled time starts after `Production.EquilibrationTime`, so the
default analysis uses all of it. The second command discards a further
2000 tau of the statics, the kinetics and the Einstein-Helfand integrals;
the results must agree within their errors (a check that the run started at
its equilibrium composition, see below). The reaction enthalpy per dimer
for the Butler-Brokaw comparison, `--dH auto` (the default), is the
member's `dH_vH_T1` from `data/family_geometry.json` (from -9.663 for B6.5
to -9.867 for B20); do not pass a fixed value. The Green-Kubo plateau
window is chosen automatically; `--window A B` overrides it. The output
names are `lambda_0` (frozen), `lambda_eq` (local chemical equilibrium,
`L_EE/T^2`; `lambda_EE` is an alias), `lambda_R = lambda_eq - lambda_0`,
`D_12` and the Butler-Brokaw `lambda_R(BB) = (dH/2)^2 L_DD / T^2`.

`tools/aggregate.py` pools the per-run results by group and member and
gives jackknife errors over the replicas (`python3 -I tools/aggregate.py
--help` for its arguments).

HEX runs (groups `C_*`):

```bash
python3 -I tools/hex.py RUN/out --json hex.json
```

`--skip auto` (the default) detects where the temperature profile has
become stationary; the flux is taken from the exchanged-energy column and
`--margin-length` (in sigma) sets the region next to the slabs left out of
the fit. The finite-rate (Brokaw 1961) prediction of `lambda*(Lz)` takes
its inputs from the `B_emd` runs of the same member:

```bash
python3 -I tools/brokaw.py --lf LAMBDA_0 --lr LAMBDA_R --D12 D12 --kd K_D --xD X_D --ns N_S --Lz 120 240 480 960
```

## Campaign `christmas2026`

State point `T = 1`, `rho = 0.02` (homogeneous vapour; at `rho = 0.03` large
systems show slowly relaxing clusters, see the density screen in
`docs/PILOT_RESULTS.md` §3), RATTLE dumbbells, `dt = 2.5e-4`, NVE production
after 200 tau of Langevin preparation unless stated. The research question:
how the barrier height, at a fixed equilibrium constant (the B family,
`K(T = 1) = 2.691658` for every member), changes the thermal conductivity
(frozen `lambda_0`, equilibrium `lambda_eq`, reactive `lambda_R` against
Butler-Brokaw, finite-rate `lambda*(Lz)` from HEX), the viscosities and
`D_12`.

### Provenance

The spec pins `family_sha256`, the SHA-256 of `data/family_geometry.json`
(`4a1bfd75...c3c0f777`, computed with `python3 -I`). `make_campaign.py`
refuses to write anything if the family file has another hash or the git
tree has uncommitted changes (override: `--allow-dirty`, recorded as
`"dirty": true`). `campaign.json` records the git commit, both hashes, the
hash of `data/finite_density_K.json` and, per run, the initial dimer count
and its source (`run_records[].dimers_source`).

### Initial composition

Every run starts with the equilibrium number of geometric dimers
(`r < 0.8`) of its state point:

    K(T, rho) = K_T1 exp(-dU_vH_T1 (1/T - 1)) c(rho, N),
    Dimers    = ideal_dimers(K, N, rho)  (N_D = K (N - 2 N_D)^2 / V),

with the member's own `K_T1` and `dU_vH_T1` from the family file and the
finite-density factor `c = K_eff / K_dilute` measured at `T = 1` with B7
(`data/finite_density_K.json`, from `docs/PILOT_RESULTS.md` §2-3):

| `rho` | `N` | `K_eff` | `c` | source |
|---|---|---|---|---|
| 0.01 | any | 2.734 | 1.016 | MD, `N = 2048` |
| 0.02 | any but 256 | 2.901 | 1.078 | MD, `N = 2048` (0.0475 dimers per molecule) |
| 0.02 | 256 | 2.949 | 1.096 | MC, `N = 256` |
| 0.03 | any but 256 | 2.344 | 0.871 | MD, `N = 2048`; uncertain (clusters, `N` dependent) |
| 0.03 | 256 | 3.125 | 1.161 | MC B7, `N = 256` |

The family is matched at finite density (B7, B10 and B20 agree in MC within
the seed scatter, PILOT_RESULTS §2), so the same `c` applies to every
member; its temperature dependence is not measured and is assumed to be
nil on `T = 0.9-1.1`. At `T = 1`, `rho = 0.02`, `N = 1024` all members
start with 49 dimers (`round(0.0475 x 1024) = 49` as well); the dilute
estimate used before gave 46. At `T = 0.9` the van 't Hoff factor is about
2.6, so `A_thermo` starts B7 at 101 dimers instead of 46.

This matters most for the members that cannot relax. The chemical
relaxation time of `2A <-> A2` is `tau_chem = 1 / (k_d (1 + 4 K n_M))`.
With `k_d = 1.44e-3` of B7 (RATTLE, PILOT_RESULTS §2), `K = 2.90`,
`n_M = 0.0181` and, as an estimate, `k_d` scaling as `exp(-dW)` along the
family:

| member | B6.5 | B7 | B8 | B9 | B10 | B20 |
|---|---|---|---|---|---|---|
| `tau_chem` (estimate) | 350 | 570 | 1.6e3 | 4.2e3 | 1.2e4 | 2.5e8 |

B9 and B10 relax over a large part of a 20000 tau run and B20 never, so they
must start at the measured composition; otherwise the frozen control would
describe a different mixture than the reactive members. The measured rate
constants (pending, `runs/pilot1/rates`) replace these estimates.

### Equilibration

`Production.EquilibrationTime = 1000` for the equilibrium groups: the
production dynamics runs 1000 tau (about 1.7 `tau_chem` of B7 and 3 of
B6.5, estimate) before the sampling starts, which removes the transient of
the inserted dimers and of the switch from Langevin to NVE. The slow
members do not relax in this time and rely on the correct initial
composition; `analyse.py --skip` is the check. The equilibration is extra
to `Production.Time` and costs 5% of an EMD run.

HEX boxes relax their temperature profile with the slowest mode,
`tau_1 = Lz^2 / (4 pi^2 kappa)`, with the thermal diffusivity `kappa ~ 5`
(estimate; no HEX pilot has finished yet). Rule: `EquilibrationTime >= 3
tau_1` (at least 1000) and `Time >= max(20000, 5 tau_1)`, both rounded up to
1000 tau. The remaining mean bias of the profile is then at most `(8/pi^2)
exp(-3) tau_1 / Time`, below 1%. `hex.py --skip auto` checks it.

| box `Lz` | `N` | `Flux` | `Flux Lz` | `tau_1` (estimate) | `EquilibrationTime` | `Time` |
|---|---|---|---|---|---|---|
| 120 | 346 | 0.001 | 0.12 | 73 | 1000 | 20000 |
| 240 | 691 | 0.0005 | 0.12 | 292 | 1000 | 20000 |
| 480 | 1382 | 0.00025 | 0.12 | 1167 | 4000 | 20000 |
| 960 | 2765 | 0.000125 | 0.12 | 4669 | 15000 | 24000 |
| 240 (`flux2`) | 691 | 0.001 | 0.24 | 292 | 1000 | 20000 |
| 1920 (dropped) | 5530 | 6.25e-5 | 0.12 | 18676 | 57000 | 94000 |

`Flux Lz = 0.12` keeps the temperature difference between the slabs the
same in every box. In a reactive mixture the effective diffusivity
`lambda_eq / (n c_p,eq)` may be smaller than 5, which lengthens `tau_1`;
runs can be extended by raising `Production.Time` and resubmitting.

### Groups

| group | members | runs | what it answers | choice and reason |
|---|---|---|---|---|
| `A_thermo` | B6.5, B7, B8 | 5 T x 6 = 90, 10000 tau CSVR | `K(T)` and van 't Hoff `Delta H` at finite density, `k_a`, `k_d` and their activation energies | B9/B10 left out of the T grid: their `K(T)` equals the others' by construction (family `K_over_Kref_minus_1` < 1%) and their slow kinetics give few events; their time goes into 6 instead of 4 replicas |
| `B_emd` | B6.5, B7, B8, B9, B10, B20 | 6 x 7 = 42, 20000 tau | Green-Kubo `lambda_0`, `lambda_eq`, `lambda_R` against Butler-Brokaw, shear and bulk viscosity, `D_12`, `k_d` at `T = 1`, all against barrier height; B20 is the frozen control | B6.5 added (largest `k_d`, needed for the Brokaw comparison of its HEX runs); 7 instead of 8 replicas to pay for it; covers B9/B10 at `T = 1` |
| `B_emd_density` | B7, B20 | 2 rho x 6 = 24 | density dependence at `rho = 0.01` and `0.03` (ideal-gas assumption of Butler-Brokaw) | unchanged; at `rho = 0.03`, `N = 1024` the starting `c` is uncertain, B7 relaxes from it, B20 keeps it: compare the measured compositions |
| `B_emd_size` | B7, B20 | 2 x 2, `N = 4096`, 10000 tau | finite-size effect on the transport coefficients, large box (edge 58.9 against 37.1 for `N = 1024`; mean free path about 11) | runs unchanged (same names, same seeds); its sampled time per member (2 x 10000 tau) is 1/7 of `B_emd`'s (7 x 20000 tau), but its molecule-time `N t` = 4096 x 2 x 10000 = 8.19e7 is 0.57 of `B_emd`'s (1024 x 7 x 20000 = 1.43e8), and GK errors scale as `1/sqrt(N t)` (estimate): errors about sqrt(1/0.57) = 1.32 x those of `B_emd` |
| `B_emd_size256` | B7, B20 | 2 x 16, `N = 256`, 20000 tau | the same, small box (edge 23.4, two mean free paths) | new: the small side of the size comparison, with the same `N t` and so the same cost and a similar error as `B_emd_size`; finite-size effects grow as the box shrinks, so `N = 256`, 1024, 4096 bracket the production size |
| `C_hex120`, `C_hex240` | B6.5, B7, B10, B20 | 4 x 2 each | `lambda*(Lz)` in the short boxes, where the finite-rate effect is largest | B6.5 added: largest `k_d`, shortest penetration length `sqrt(D_12 tau_chem)` (about 40 with `D_12 ~ 5`, estimate) and cheapest boxes |
| `C_hex480` | B7, B10, B20 | 3 x 2 | `lambda*(Lz)` crossover | equilibration 4000 tau from the rule above |
| `C_hex960` | B7, B10 | 2 x 1, 15000 + 24000 tau | approach to `lambda_eq` for the slow member B10 (penetration length about 240, estimate) and B7 as a check against GK `lambda_eq` | B20 left out (frozen: its `lambda*` does not depend on `Lz`, shown by 120-480); one long run per member instead of two short ones, because every replica pays the 15000 tau relaxation; the error comes from the HEX blocks |
| `C_hex1920` | - | dropped | - | `tau_1` about 1.9e4 (estimate) equals the old 20000 tau run, so the profile would never be stationary; the steady-state rule needs 1.5e5 tau, 83 core-h per run. The `Lz -> infinity` limit is `lambda_eq` from `B_emd` |
| `C_hex240_flux2` | B7, B20 | 2 x 2 | linear response: double flux (`Flux Lz = 0.24`) | 2 replicas, so the flux comparison has an error bar |
| `V_rotor`, `V_rattle` | B7 | 16 + 16, `rho = 0.03`, `N = 256`, 10000 tau CSVR | rotor against RATTLE composition and `k_d`, at the state of the MC reference where the rotor was 2 sigma low (PILOT_RESULTS §2) | moved from `rho = 0.02`, which tested a case without a reference |
| `V_dt` | B7 | 4, `dt = 1.25e-4` | timestep bias of the transport coefficients against `B_emd` B7 | unchanged |

Work at the cost model of `hpc/cost.py` (0.09 us per molecule-step):
378.3 core-h including the equilibration, against 371.1 core-h for the
previous version of the campaign, which had no equilibration. The longest run
is a `C_hex960` run, 10.9 h with its equilibration.
