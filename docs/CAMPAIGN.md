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

`hpc/build.sh` needs Rust >= 1.87 (its header shows how to install a user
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
  bash >= 5.1 and falls back to polling its runs once a second on older
  bash (RHEL 8 has 4.4), which works but is slower to notice a finished run;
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
At the default 0.09 us per molecule-step `christmas2026` is 371 core-h of
work; packed onto 2 elements of 16 cores it is charged 373 core-h (11.6-11.8 h
per element), against 645 core-h for the old layout of 15 consecutive blocks
of 16 runs. More elements finish sooner but cost more, because one core of
some element still holds the longest run (`C_hex1920`, 11.3 h).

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
hpc/submit.sh $HOME/scratch/xmas 16 --array=1-LAST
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

```bash
python3 tools/analyse.py RUN/out [RUN/out ...] --window 5 40 --dH -9.68 --json result.json
```

```bash
python3 tools/hex.py RUN/out --skip 4000
```

`--dH` is the reaction enthalpy per dimer, `dU_vH_T1 - 1` of the member in
`data/family_geometry.json` (dilute limit) or the van 't Hoff value of stage A.

## Campaign `christmas2026`

State point `T = 1`, `rho = 0.02` (homogeneous vapour; at `rho = 0.03` large systems
show slowly relaxing clusters, see the density screen in `docs/PILOT_RESULTS.md`), RATTLE dumbbells, `dt = 2.5e-4`.

| group | purpose |
|---|---|
| `A_thermo` | `K(T)`, van 't Hoff `Delta H` at finite density, rate constants `k_a`, `k_d` and their activation energies, five reactive members, five temperatures (CSVR) |
| `B_emd` | Green-Kubo transport: shear and bulk viscosity, `lambda_0` (frozen), `lambda_eq`, `lambda_R`, `D_12`, Butler-Brokaw comparison, five members including the frozen control B20 (NVE) |
| `B_emd_density` | density dependence of the above at `rho = 0.01` and `0.03` (ideal-gas assumption of Butler-Brokaw) |
| `B_emd_size` | finite-size check, `N = 4096` |
| `C_hex*` | HEX NEMD at box lengths 120-1920 (`N = 2.88 Lz`, flux `0.1/Lz`): the crossover from frozen to equilibrium conductivity as the box length passes the reaction penetration length `sqrt(D_12 tau_chem)` |
| `C_hex240_flux2` | linear response: double flux |
| `V_*` | validation: rotor vs RATTLE sampling (16 + 16 replicas), timestep `1.25e-4` |
