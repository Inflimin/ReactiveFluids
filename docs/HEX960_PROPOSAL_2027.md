# Proposal: why do the Lz = 960 HEX runs disagree?

Status: **stage 1 submitted 2 January 2027** as Slurm job 2560857 (one 4-core element, campaign `/scratch/yizewu/hex960`, binary sha256 426e0a9a…, the same as all earlier runs; engine source unchanged since 7963d6c). Step 0 done (below). Written 2 January 2027 after the
follow-up runs (section 4.6d of `docs/RESULTS_christmas2026.md`).

## Why

In the longest HEX box (Lz = 960), the two B7 runs give very different
conductivity gains over the frozen B20:

| run | gain over B20 | data used |
|---|---|---|
| `C_hex960/B7_r0` | +0.148 ± 0.040 | 56 000 time units (first 12 000 skipped) |
| `D_hex960/B7_r0` | +0.556 ± 0.135 | 30 000 time units |

They are 2.9 sigma apart. The Brokaw prediction lies between them: +0.295 with
the committed reaction rate, +0.411 with the counted one.

Within the long run the scatter is smaller. Its segments of 8 600 time units
after the transient give 0.56–0.88, and the run-average error of 0.04 agrees
with that scatter. So **the runs differ from each other more than each run
fluctuates inside itself**. Something set at the start of a run, or something
slower than 60 000 time units, changes the result.

Two explanations fit, and they need different cures:

1. **Chemical.** A slow composition mode along the 960 box, with a relaxation
   time of order L² / D_chem, keeps a run in one state for longer than the run
   lasts. If so, only B7 (and other reacting members) should scatter.
2. **Not chemical.** A slow mode of the long, thin box itself (aspect ratio
   80), such as a long-wavelength density or temperature pattern. Then the
   frozen B20 should scatter too, and the 960 box is a poor measuring cell
   whatever the chemistry.

No frozen B20 run has ever been made at Lz = 960. The 960 comparisons so far
subtract the B20 mean of the 120–480 boxes.

## What to do

### Step 0: free, no new runs

Run the 8-segment stationarity diagnostic on the two new 960 runs
(`D_hex960/B7_r0`, `D_hex960/B6.5_r0`), as was done for the extended run, and
compare the segment scatter with the run-to-run difference. Also compare the
mean density and composition profiles of the two B7 runs: if one has a
density or composition pattern that the other lacks, that points at the cause.
This runs on the login node in a few minutes.

```bash
cd /scratch/yizewu/ReactiveFluids && module load 2026 cpu python py-numpy
```

```bash
python3 -P tools/hex.py /scratch/yizewu/hexconf/D_hex960/B7_r0/out /scratch/yizewu/hexconf/D_hex960/B6.5_r0/out --stationarity --segments 8
```

**Step 0 result (2 January 2027,
`results/hexconfirm2027/diagnostics/D_hex960_stationarity8.txt`)** [measured]:
- `D_hex960/B7_r0` reads high in all eight segments of 3 800 time units
  (lambda_interior 0.81–1.70; the errors of single segments are 0.2–0.9). The
  extended `C_hex960/B7_r0` read low in every segment after its transient
  (0.56–0.88). So the two runs differ over their whole length, not in a few
  segments: **the state a run settles into persists for at least 30 000–56 000
  time units.** This supports "set at the start of a run, or slower than the
  run".
- `D_hex960/B6.5_r0` drifts upward through the whole run (0.65 → 1.83,
  split-half z = +3.85): it has not settled after 30 000 time units of warm-up.
- The composition difference x_cold − x_hot of the segments shows no
  matching pattern; its segment errors (0.014–0.025) are too large to tell.
- **Density profiles** (`tools/report/density_profiles.py`, output in
  `results/hexconfirm2027/diagnostics/density_profiles_960.txt`). The periodic
  HEX box has two halves between the slabs that should be mirror images. The
  script fits each half separately (error from 8 segments) and measures the
  density pattern that breaks the mirror symmetry (its sine part at
  wavelength Lz):

  | run | lambda, half A | lambda, half B | mean n/<n>, A / B | mirror-breaking density |
  |---|---|---|---|---|
  | `C_hex960/B7_r0` (skip 12 000) | 0.659 ± 0.063 | 0.733 ± 0.069 | 0.999 / 1.001 | −0.0023 ± 0.0054 |
  | `D_hex960/B7_r0` | 0.909 ± 0.129 | **1.417 ± 0.190** | 1.007 / 0.993 | +0.0083 ± 0.0041 |
  | `D_hex960/B6.5_r0` | 0.948 ± 0.133 | 0.967 ± 0.169 | 0.996 / 1.004 | −0.0085 ± 0.0053 |
  | `C_hex960/B10_r0` | 0.549 ± 0.057 | 0.502 ± 0.046 | 1.000 / 1.000 | −0.0019 ± 0.0064 |
  | `C_hex480/B20_r0` (frozen) | 0.656 ± 0.133 | 0.652 ± 0.142 | 1.004 / 0.996 | +0.0016 ± 0.0054 |
  | `C_hex480/B20_r1` (frozen) | 0.502 ± 0.058 | 0.638 ± 0.072 | 1.014 / 0.986 | **+0.0207 ± 0.0067** |

  What this shows [measured; the interpretation is a hypothesis]:
  - The high value of `D_hex960/B7_r0` comes mostly from one half (1.42),
    2.2 sigma above its other half; that run also has a weak density
    imbalance between the halves (2.0 sigma).
  - **A frozen run has the same kind of state:** `C_hex480/B20_r1` carries a
    mirror-breaking density pattern at 3.1 sigma, with halves of 0.50 and
    0.64. So long-lived, asymmetric states exist without any chemistry. This
    leans towards explanation 2 (a slow mode of the box), at least in part.
  - In both asymmetric runs the less dense half has the flatter temperature
    profile (higher apparent conductivity). Two runs are not enough to call
    that a rule.
  - The asymmetry does not explain everything: half A of `D_hex960/B7_r0`
    (0.91 ± 0.13) is still above both halves of the long run (0.66–0.73).
  - Stage 1 decides it: if the two B20 runs at 960 also show unequal halves
    or differ from each other, the scatter is a property of the long box.

### Stage 1: four runs at Lz = 960 (90 core-h)

`campaigns/hex960scatter2027.json`, group `E_hex960`:

| runs | what it tests |
|---|---|
| 2 × B20 (frozen) | does the frozen fluid scatter between runs at 960? It also gives the first B20 value measured in this box |
| 2 × B7 | brings B7 at 960 to four independent runs, so the run-to-run scatter can be measured instead of guessed from two values |

Settings are identical to `D_hex960`: N = 2765, box 1 × 1 × 80, flux
0.000125, 320 bins, warm-up 30 000, production 30 000, same model file and
binary. The group name `E_hex960` gives new seeds.

**Cost.** `hpc/cost.py --us 0.1216 --cores 4`: **90.3 core-h**, one 4-core
element of about 22.6 h. The speed is the one measured for `D_hex960`, whose
runs took 22.3 h each. That is about a fifth of the Christmas campaign (443
core-h).

**How to read the outcome:**
- **B20 runs agree with each other and with 0.550** (the 120–480 value),
  while the four B7 runs scatter: the scatter is chemical (explanation 1).
  Then the B7 gain at 960 is the mean of the four runs, with its error taken
  from their scatter. Go to stage 2 only if that error is still too large.
- **B20 also scatters** (the two runs differ by much more than their errors):
  the 960 box itself is the problem (explanation 2). More 960 runs would not
  help. The finite-rate test would then rest on the 480 box and on the
  composition profiles, and the report would say so.

### Stage 2: only if stage 1 points at chemistry (about 90 core-h per 4 runs)

More B7 runs at 960, four at a time, with the same settings and new replica
numbers. How many depends on the scatter stage 1 measures.

**What conductivity can and cannot decide.** With a run-to-run scatter of
about 0.29 (the spread of the two existing values, itself very uncertain),
telling the committed prediction (+0.295) from the counted one (+0.411) at 3
sigma would take about 55 runs (error 0.29 / sqrt(n) below 0.039). That is not worth the cost. The **composition
difference** decides it far more cheaply. Its scatter between runs is small,
and the two predictions differ by 0.009 (0.0301 committed against 0.0392
counted). With per-run errors of about 0.007, six B7 runs at 960 give a
mean error of about 0.003; with the B20 reference error (0.0025, smaller
once B20 is measured at 960) the two predictions would be about 2.5–3 sigma
apart. Stage 1 brings B7 at 960 to four runs, and the
composition of all of them enters the analysis.

## Submission commands (after approval)

```bash
cd /scratch/yizewu/ReactiveFluids && git pull && module load 2026 cpu python py-numpy
```

```bash
python3 -I hpc/make_campaign.py campaigns/hex960scatter2027.json /scratch/yizewu/hex960
```

```bash
RF_US=0.1216 hpc/submit.sh /scratch/yizewu/hex960 4 --account=education-eemcs-courses-tw3740tu --partition=compute-p1 --mem-per-cpu=2G --time=24:00:00
```

Afterwards: `hpc/analyse_campaign.sh /scratch/yizewu/hex960`, then add the runs
to `followup_2027` in `tools/report/hex_finite_rate.py` and rebuild the report.

## Checks made for this proposal

- `make_campaign.py` on the spec makes four runs (`E_hex960/B7_r0`, `B7_r1`,
  `B20_r0`, `B20_r1`), each with its own seed, N = 2765 and warm-up and
  production of 30 000. It was run locally with `--allow-dirty`; on DelftBlue
  the tree will be clean.
- `cost.py` as above: 90.3 core-h work, 90.3 charged, longest run 22.6 h,
  within the 24 h limit. A run that overruns continues from its checkpoint
  when the element resubmits itself.
