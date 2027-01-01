# Proposal: HEX runs to confirm the finite-box result

Status: **finished 1 January 2027; results in section 4.6d of docs/RESULTS_christmas2026.md.** Submitted 31 December 2026: runs 2–4 as Slurm job 2548177 (array element 0, 4 cores), run 1 as job 2551000. Written 31 December 2026 after the
diagnostic of `C_hex960/B7_r0` (`docs/results_sections/04_hex.md`, §4.6b).

## Why

The christmas2026 HEX runs (finite boxes with a heat flux) suggest that the
reacting fluid conducts **less heat than the Brokaw finite-rate theory
predicts**, while its **composition gradient matches the theory**:

| box | member | measured gain over B20 | predicted gain | z | runs |
|---|---|---|---|---|---|
| Lz = 240 | B6.5 | +0.04 ± 0.07 | +0.23 | −2.6 | 2 |
| Lz = 480 | B7 | +0.10 ± 0.09 | +0.32 | −2.4 | 2 |
| Lz = 960 | B7 (steady second half) | +0.13 ± 0.04 | +0.41 | −5.7 (−2.9 with a cautious error) | 1 |

("Gain" is the interior conductivity minus that of the frozen B20, whose value
of 0.550 ± 0.026 is the same in every box. Source: section 4 of
`docs/RESULTS_christmas2026.md`.)

Each point is 2–3 sigma, the 960 point rests on one run, and its error is
uncertain by a factor of about 2. That isn't enough to claim a failure of the
theory. The runs below are meant to make the result decisive in either
direction.

## What to run

| # | runs | what it tests | core-h |
|---|---|---|---|
| 1 | Extend `C_hex960/B7_r0` from 24 000 to 68 000 time units | 4.7× more steady data on the existing 960 run, no new warm-up needed | 16.5 |
| 2 | `D_hex960/B7_r0`: a new, independent replica at Lz = 960, warm-up 30 000, production 30 000 | whether the 960 result repeats in an independent run | 22.6 |
| 3 | `D_hex480/B7_r0, r1`: two more replicas at Lz = 480, warm-up 8 000, production 30 000 | brings B7 at 480 from 2 to 4 replicas | 14.4 |
| 4 | `D_hex960/B6.5_r0` and `D_hex480/B6.5_r0, r1` | the faster-reacting member in long boxes: does the gap depend on the rate? | 37.0 |
| | **total** | | **≈ 91 work, ≈ 107 charged** |

Runs 2–4 are in `campaigns/hexconfirm2027.json`; run 1 is a separate job (commands
below). Their costs come from `hpc/cost.py` at the speed measured on DelftBlue
for these box sizes (0.122 µs per molecule-step for Lz = 960, from
`summaries/C_hex960/B7_r0.json`; the Lz = 480 runs measured 0.110, so their cost is
slightly overestimated). "Charged" includes the idle cores of a 4-core element
whose longest run takes 22.6 h. For comparison, christmas2026 used 443 core-h.

**Optional, not included:** a frozen B20 run at Lz = 960 (about 13 core-h). B20
gives the same value in every box from 120 to 480, so the 960 comparison uses
their mean; a B20 run in the same box would remove that assumption.

**Design choices:**
- **Warm-up.** The 960 box needed about 27 000 time units from the start to
  become steady (15 000 of warm-up plus 12 000 of production), so new 960 runs
  get 30 000. The relaxation time grows with the box length squared, so 480
  boxes need about a quarter of that; they get 8 000 (the original ones had
  4 000). `tools/hex.py --skip auto` removes any remaining transient.
- **New seeds.** The groups are named `D_hex480` and `D_hex960`, not
  `C_hex…`. Seeds are derived from the group and run name, so a group named
  `C_hex960` would repeat the existing run bit for bit.
- **Same model and binary.** The physical settings are identical to
  christmas2026 (same family file, checksum, density, flux and timestep). The
  engine source hasn't changed since the campaign binary was built (`git diff
  7963d6c -- src Cargo.toml Cargo.lock` is empty), so the existing
  `hpc/bin/rfmd` on DelftBlue can be used.

## What the outcome would mean

Predicted precision, scaled from the existing runs by the amount of steady data
(an estimate, not a measurement):

- **B7 at Lz = 960** (two runs): gain error about 0.03–0.045, against a
  predicted gain of 0.41.
- **B7 at Lz = 480** (four runs): gain error about 0.045, against 0.32.

If the measured gains stay where they are now (0.10–0.13), both boxes would be
4–7 sigma below the theory: a clear result that the reactive heat flux in the
box is smaller than Brokaw's expression gives, while the composition gradient
agrees. The next step would then be to find the missing heat (the enthalpy
carried per transported dimer, or the effective D₁₂ in the gradient). That
part needs analysis, not more runs.

If the new runs come out higher and agree with the theory, the original runs
were low by chance or because of incomplete warm-up, and the report will say
so.

B6.5 reacts about 1.6× faster than B7. If the relative gap is the same for
both members, the reaction rate is not the cause; if it differs, it points to
the rate (for example re-binding).

## Commands (DelftBlue; as submitted)

Connect eduVPN first. From a login node:

```bash
cd /scratch/yizewu/ReactiveFluids && git pull && module load 2026 cpu python py-numpy
```

**Runs 2–4** (one array element of 4 cores, about 23 h):

```bash
python3 -I hpc/make_campaign.py campaigns/hexconfirm2027.json /scratch/yizewu/hexconf
```

```bash
RF_US=0.122 hpc/submit.sh /scratch/yizewu/hexconf 4 --account=education-eemcs-courses-tw3740tu --partition=compute-p1 --mem-per-cpu=2G --time=24:00:00
```

**Run 1** (extension of the existing run, 1 core, about 16.5 h). This is the
procedure of §4.6 of the report, which keeps a copy of the 24 000 state:

```bash
cd /scratch/yizewu/xmas/C_hex960/B7_r0 && cp -a out out_t24000 && cp input.json input_t24000.json
```

```bash
python3 -c "import json; d = json.load(open('input.json')); d['Production']['Time'] = 68000.0; json.dump(d, open('input.json', 'w'), indent=1)"
```

```bash
sbatch --account=education-eemcs-courses-tw3740tu --partition=compute-p1 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=2G --time=24:00:00 --job-name=hex960_B7_ext --chdir=/scratch/yizewu/xmas/C_hex960/B7_r0 --wrap "/scratch/yizewu/ReactiveFluids/hpc/bin/rfmd input.json >> stdout.log 2>> stderr.log"
```

Afterwards, `hpc/analyse_campaign.sh /scratch/yizewu/hexconf` analyses runs 2–4,
and `tools/hex.py` with `--skip 12000` reanalyses run 1.

## Free alternative first

One question needs no new runs: why the composition relaxes about 1.5–2× more
slowly than the counted reaction events suggest (§2 and §3 of the report). That
needs an analysis of the raw `series.bin` and `events.csv` files already on
DelftBlue, and it may explain part of the gap.
