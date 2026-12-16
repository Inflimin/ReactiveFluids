# Running a campaign on DelftBlue

All runs are independent single-core `rfmd` processes; a Slurm array element
packs `RUNS_PER_JOB` of them on as many cores. Runs checkpoint (atomically) every
30 minutes and on the wall-time warning, and the batch script resubmits
interrupted elements, so a long campaign survives the wall-time limit.

## Once per machine

```bash
git clone https://github.com/Inflimin/ReactiveFluids.git && cd ReactiveFluids
```

```bash
hpc/build.sh
```

`hpc/build.sh` needs Rust >= 1.87 (its header shows how to install a user
toolchain). Then edit the three cluster-specific lines at the top of
`hpc/delftblue.sbatch`: `--account` (from `sacctmgr show assoc user=$USER
format=account`), `--partition` and, if needed, `--time`.

## A campaign

```bash
python3 hpc/make_campaign.py campaigns/christmas2026.json $HOME/scratch/xmas
```

```bash
python3 hpc/cost.py $HOME/scratch/xmas
```

Measure the speed on the cluster before submitting everything: submit only the
first array element (16 runs), wait a few minutes, read `us_per_molecule_step`
in a run's `out/summary.json` (written at the first checkpoint, after 30 min) and
rerun `hpc/cost.py --us <value>`.

```bash
hpc/submit.sh $HOME/scratch/xmas 16 --array=0
```

```bash
hpc/submit.sh $HOME/scratch/xmas 16
```

Progress:

```bash
python3 hpc/status.py $HOME/scratch/xmas
```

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
