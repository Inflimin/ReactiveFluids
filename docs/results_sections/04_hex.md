## 4. HEX non-equilibrium conductivity and the finite-rate (Brokaw) theory

All numbers in this section are computed by `python3 tools/report/hex_finite_rate.py`
and stored, with error and source file, in `results/christmas2026_report/04_hex.json`.
Errors are one standard error. For a single HEX run they come from `tools/hex.py` (block
averages with Sokal's `tau_int`); for two replicas we take the plain mean and the error
`sqrt(se1^2 + se2^2)/2`; for a cell with one run (B7 and B10 at `Lz = 960`) the
`hex.py` error of that run; the Green-Kubo inputs are jackknife errors over 7 replicas
(`pooled/B_emd`). A comparison is quoted as `z` = (difference)/(combined error).

### 4.1 What is measured

In a HEX run (heat-exchange non-equilibrium MD) a box of length `Lz` has a hot slab and a
cold slab (20 slabs, width `Lz/20`); energy is pumped from the cold to the hot slab at a
fixed rate, so a heat flux `F` crosses each half of the box (`F Lz = 0.12` in every box, so
the temperature difference is about the same). `hex.py` folds the two halves onto one
coordinate `zeta` (0 = hot-slab centre, `Lz/2` = cold-slab centre) and reports three
conductivities, all `F` divided by a temperature gradient:

* `lambda_interior`: `F / |dT/dzeta|` from a straight-line fit to the interior, leaving out
  one mean free path (11.3) next to each slab. This removes the temperature jumps at the
  slabs (Knudsen layers), so for a non-reacting gas it should give the bulk conductivity.
* `lambda_e2e_edge`: `F (Lz/2 - w) / (T_edge,hot - T_edge,cold)`, the conductance of the
  whole region between the slab edges, jumps included.
* `lambda_e2e_slab`: the same with slab-mean temperatures and the slab-centre distance
  (biased by 15/14 even for pure conduction; kept for comparison).
* `jump fraction`: (slab-mean temperature minus the interior fit line extrapolated to the
  slab edge), summed over the hot and the cold slab, as a fraction of the slab-mean
  temperature difference. It is not a pure temperature jump: for pure conduction with
  uniform slab sources the parabolic profile inside the slab alone gives 0.0357 (1/28);
  anything above that is a Knudsen-layer jump at the slab edge or curvature of the profile
  next to the slab. A negative value means the slab means lie closer together than the
  extrapolated interior line, which pure conduction cannot produce.

The composition is the fraction of molecules bound in dimers, `x_bound`, in the hot and
the cold slab and its interior slope `dx_bound/dzeta`. A chemical contribution to the heat
transport needs dimers to form on the cold side and dissociate on the hot side, so it comes
with `x_cold > x_hot`.

The finite-rate prediction (`tools/brokaw.py`, DERIVATIONS §7) solves the linearised
reaction-diffusion-conduction equations on the same periodic cell with the same slab
sources and analyses the continuum profile with the very same `hex.py` estimators. Inputs
are taken from the equilibrium runs of the same member (`pooled/B_emd`): `lambda_0`,
`lambda_R` (Green-Kubo), `D_12`, `k_d`, `x_D`, and `n_s = rho/(1 + x_D)` with
`rho = 0.02` (`inputs/B_emd`). Input errors are propagated by drawing 400 sets of
independent normal inputs (seed fixed in the script); the bands are the 16-84 % range.
Two length scales describe the chemistry:

* chemical relaxation time `tau_chem = 1/(k_d (1 + 4 K n_M))` and the simple penetration
  length `ell_D = sqrt(D_12 tau_chem)`;
* Brokaw's penetration length `ell^2 = (lambda_0/lambda_eq) D_12 (1-x_D)/(k_d (1+x_D)^2)`,
  which is the length that enters the theory; `phi = (Lz/4)/ell` (each quarter of the box
  is one Brokaw cell) and the Damkohler number `Da = (Lz/4)^2/(D_12 tau_chem)`.

The reaction contributes when `phi >~ 1`: then dimers formed on the cold side cannot diffuse
back across the cell before they dissociate. For `phi << 1` the gas behaves as frozen
(`lambda -> lambda_0`), for `phi >> 1` as in local equilibrium (`lambda -> lambda_eq`).

### 4.2 Brokaw inputs and penetration lengths

Source: `results/christmas2026/pooled/B_emd/B_emd__<member>.json` (jackknife over 7
replicas); `x_D` error from the replica scatter in `results/christmas2026/runs/B_emd/*.json`
(see the flag below); `n_s` from `results/christmas2026/inputs/B_emd/<member>_r0.json`.
`tau_chem`, `ell_D` and `ell`: central value and standard deviation over the input samples.

**Table 4.1.** Brokaw inputs, chemical time and penetration lengths.

| member | lambda_0 | lambda_R | lambda_eq | D_12 | k_d (1e-3) | K | x_D | n_s | dH implied by lambda_R | tau_chem | ell_D = sqrt(D_12 tau_chem) | ell (Brokaw) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B6.5 | 0.600 ± 0.021 | 0.435 ± 0.028 | 1.035 ± 0.032 | 5.36 ± 0.09 | 2.6851 ± 0.0672 | 2.77 ± 0.07 | 0.0479 ± 0.0010 | 0.01909 | -10.12 | 310 ± 8 | 41 ± 1 | 32 ± 1 |
| B7 | 0.566 ± 0.016 | 0.442 ± 0.011 | 1.008 ± 0.019 | 5.42 ± 0.17 | 1.6268 ± 0.0277 | 2.80 ± 0.04 | 0.0483 ± 0.0007 | 0.01908 | -10.11 | 511 ± 9 | 53 ± 1 | 40 ± 1 |
| B10 | 0.593 ± 0.019 | 0.437 ± 0.057 | 1.030 ± 0.069 | 5.35 ± 0.28 | 0.0879 ± 0.0036 | 2.87 ± 0.09 | 0.0494 ± 0.0013 | 0.01906 | -10.02 | 9419 ± 383 | 225 ± 7 | 174 ± 8 |
| B20 | 0.566 ± 0.014 | 0.524 ± 0.025 | 1.090 ± 0.020 | 5.57 ± 0.16 | 0.0000 ± 0.0000 | 2.93 ± 0.00 | 0.0503 ± 0.0000 | 0.01904 | -10.68 | inf | inf | inf |

* [measured] Penetration lengths: B6.5 `ell = 32 ± 1` (`ell_D = 41 ± 1`), B7 `ell = 40 ± 1`
  (`ell_D = 53 ± 1`), B10 `ell = 174 ± 8` (`ell_D = 225 ± 7`); B20 is frozen (`k_d = 0`,
  no dissociation in any B_emd run), `ell` infinite. The order of magnitude matches the
  campaign planning estimates (about 40 for B6.5, about 240 for B10, CAMPAIGN.md).
* [measured] Damkohler numbers (Table 4.4): B6.5 `Da = 0.54` at `Lz = 120` and 2.2 at 240;
  B7 0.33, 1.3, 5.2 at 120, 240, 480; B10 0.02, 0.07, 0.29, 1.1 at 120 ... 960. So the
  campaign boxes should span the crossover from frozen to equilibrium for B6.5 and B7, but
  only reach its beginning for B10.
* [measured] The `dH` implied by Butler-Brokaw with the Green-Kubo `lambda_R` is about
  -10.0 to -10.1 for the reactive members, against the family value `dH_vH_T1 = -9.68` for B7.
  Since `lambda_R ~ dH^2`, this is a ratio `lambda_R / lambda_R(BB)` of 1.100 ± 0.074 (B6.5),
  1.084 ± 0.043 (B7), 1.048 ± 0.148 (B10) and 1.172 ± 0.066 (B20) (errors combined as if
  independent, an upper bound), i.e. `lambda_R` is 5-10 % larger than `lambda_R(BB)` for the
  reactive members (section 03). `brokaw.py` uses `lambda_R` as given; with `lambda_R(BB)`
  the predicted interior increment of B7 at `Lz = 480` would be 0.295 instead of 0.321
  (B6.5 at 240: 0.204 instead of 0.225), which does not change any conclusion below.
* [verified identity] `tau_chem` uses `4 K n_M = 4 x_D/(1 - x_D)` (exact, since
  `K n_M = n_D/n_M`), so its error comes from `k_d` and `x_D` only. Section 02 quotes
  `tau_chem(B10) = 9470 ± 400` from per-replica event-counted `k_a` instead of `K k_d`;
  the difference to 9419 ± 383 here is 0.1 of the error and comes from that choice of
  estimator.

### 4.3 HEX results per member and box

Source: `results/christmas2026/hex/<group>/<member>_r*.json` (the single runs are in
Table 4.6 at the end of this section). `n` = number of replicas; `z_rep` = difference of
the two replicas over their combined error; `z` in the last column = slope over its error.
All 28 HEX runs are analysed (the two runs that `hex.py` rejected in the campaign archive
were reanalysed with the fixed tool, section 4.6). A cell in which a replica was analysed
on its last third only (`hex.py` NOT STATIONARY) would be marked in the `Lz` column; there
is none. A run that reached the split-half fallback of `hex.py`, kept all its blocks, but
has a split-half `|z|` of 3 or more is marked "borderline stationary": this is
`C_hex960/B7_r0` (`z = -4.66`, section 4.6).

**Table 4.2.** Replica means per box and member.

| Lz | member | n | lambda_interior | z_rep | lambda_e2e_edge | z_rep | lambda_e2e_slab | z_rep | jump fraction | x_cold - x_hot | dx_bound/dzeta (1e-5) | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | B6.5 | 2 | 0.488 ± 0.028 | -0.5 | 0.390 ± 0.016 | +1.1 | 0.382 ± 0.012 | +1.4 | 0.30 ± 0.04 | 0.0050 ± 0.0048 | 11.7 ± 9.2 | +1.3 |
| 120 | B7 | 2 | 0.502 ± 0.041 | -0.3 | 0.373 ± 0.015 | -1.2 | 0.372 ± 0.011 | -0.7 | 0.33 ± 0.05 | 0.0030 ± 0.0049 | 2.6 ± 13.2 | +0.2 |
| 120 | B10 | 2 | 0.444 ± 0.027 | +1.6 | 0.367 ± 0.012 | +1.4 | 0.362 ± 0.010 | +1.4 | 0.26 ± 0.04 | 0.0034 ± 0.0045 | -1.0 ± 12.2 | -0.1 |
| 120 | B20 | 2 | 0.524 ± 0.037 | +0.8 | 0.384 ± 0.015 | +0.2 | 0.373 ± 0.012 | -0.1 | 0.36 ± 0.05 | 0.0114 ± 0.0044 | 30.1 ± 10.0 | +3.0 |
| 240 | B6.5 | 2 | 0.589 ± 0.047 | +1.3 | 0.563 ± 0.034 | +2.1 | 0.528 ± 0.029 | +1.9 | 0.19 ± 0.04 | 0.0112 ± 0.0060 | 5.9 ± 5.6 | +1.0 |
| 240 | B7 | 2 | 0.654 ± 0.038 | -0.0 | 0.586 ± 0.042 | -1.0 | 0.556 ± 0.036 | -0.8 | 0.24 ± 0.05 | 0.0065 ± 0.0042 | 2.0 ± 5.6 | +0.4 |
| 240 | B10 | 2 | 0.577 ± 0.053 | -1.5 | 0.504 ± 0.031 | -2.0 | 0.533 ± 0.031 | -1.9 | 0.17 ± 0.05 | 0.0124 ± 0.0053 | 11.7 ± 8.0 | +1.5 |
| 240 | B20 | 2 | 0.553 ± 0.044 | +1.0 | 0.515 ± 0.027 | +0.9 | 0.491 ± 0.026 | -0.2 | 0.19 ± 0.05 | 0.0023 ± 0.0043 | -0.8 ± 6.4 | -0.1 |
| 240 (flux2) | B7 | 2 | 0.603 ± 0.025 | -1.1 | 0.515 ± 0.019 | -0.6 | 0.511 ± 0.015 | -0.6 | 0.24 ± 0.02 | 0.0142 ± 0.0068 | 13.6 ± 4.5 | +3.0 |
| 240 (flux2) | B20 | 2 | 0.554 ± 0.022 | +0.8 | 0.506 ± 0.015 | -0.4 | 0.486 ± 0.012 | +1.3 | 0.21 ± 0.02 | 0.0068 ± 0.0036 | 3.8 ± 4.5 | +0.8 |
| 480 | B7 | 2 | 0.726 ± 0.057 | +0.6 | 0.691 ± 0.048 | -1.7 | 0.663 ± 0.038 | -1.0 | 0.17 ± 0.07 | 0.0296 ± 0.0055 | 12.0 ± 3.5 | +3.5 |
| 480 | B10 | 2 | 0.532 ± 0.049 | -1.7 | 0.534 ± 0.039 | -1.5 | 0.559 ± 0.022 | -2.0 | 0.04 ± 0.05 | 0.0129 ± 0.0064 | 7.9 ± 3.1 | +2.5 |
| 480 | B20 | 2 | 0.623 ± 0.064 | +1.1 | 0.587 ± 0.045 | -0.1 | 0.586 ± 0.037 | +0.9 | 0.15 ± 0.06 | 0.0096 ± 0.0044 | 2.3 ± 3.0 | +0.8 |
| 960 (borderline stationary, split-half z = -4.66) | B7 | 1 | 0.849 ± 0.140 |  | 0.792 ± 0.056 |  | 0.790 ± 0.080 |  | 0.16 ± 0.16 | 0.0373 ± 0.0071 | 8.4 ± 1.3 | +6.3 |
| 960 | B10 | 1 | 0.540 ± 0.065 |  | 0.626 ± 0.043 |  | 0.670 ± 0.054 |  | -0.12 ± 0.09 | 0.0017 ± 0.0071 | -1.1 ± 0.8 | -1.4 |


**Error bars.** [measured] Over the 13 replica pairs the rms of `z_rep` is 1.06
(`lambda_interior`), 1.26 (`lambda_e2e_edge`) and 1.24 (`lambda_e2e_slab`); about 1 is
expected if the `hex.py` errors are right. So the block errors are realistic on average
for the interior estimator and perhaps 25 % small for the end-to-end estimators. The new
pair (B6.5 at 240) has among the largest `z_rep` of the end-to-end estimators, `+2.1`
and `+1.9`.

**Frozen control B20.** [measured] `lambda_interior` of B20 does not depend on `Lz`: the
weighted mean over 120, 240, 480 is `0.550 ± 0.026` with `chi^2 = 1.8` for 2 degrees of
freedom, and agrees with the Green-Kubo `lambda_0 = 0.566 ± 0.014` of B20 (`z = -0.6`),
as expected for a chemically frozen gas. This alone does not validate the interior
estimator: [measured] B10, which is nearly frozen in these boxes too (`phi <= 0.7` and a
predicted increment `<= 0.047` up to `Lz = 480`, Table 4.4), has a weighted mean of
`0.484 ± 0.022` over 120, 240, 480 (`chi^2 = 6.2` for 2 dof), `z = -3.8` below its own
`lambda_0 = 0.593 ± 0.019`; against its cell prediction in the four boxes
`chi^2 = 34` for 4 dof. B10 minus B20 (weighted means over the same three boxes) is
`-0.066 ± 0.034` (`-1.9` sigma). At `Lz = 120` all four members lie below their own
`lambda_0`: `-0.112 ± 0.035` (B6.5), `-0.064 ± 0.044` (B7), `-0.149 ± 0.033` (B10),
`-0.043 ± 0.040` (B20). [observation] So the interior estimator in the short boxes is
probably biased low by a few hundredths to a tenth (Knudsen layers reaching beyond the
one-mean-free-path margin, or the input `lambda_0`), and the absolute comparison with
theory is not clean; only the increments over B20 in the same box (Table 4.5) test the
chemistry, and even they assume the bias is the same for every member, which B10 makes
doubtful at the 2-sigma level. [measured] The end-to-end estimators of B20 do depend on `Lz`
(`lambda_e2e_edge` 0.384 ± 0.015, 0.515 ± 0.027, 0.587 ± 0.045 at 120, 240, 480;
`chi^2 = 32` for 2 dof for a constant), and the jump fractions are 0.36 ± 0.05,
0.19 ± 0.05, 0.15 ± 0.06, far above the 0.036 of pure conduction. [observation] The jump
fraction falls with `Lz` for every member and is negative for B10 at 960
(`-0.12 ± 0.09`) and B10 at 480 (`-0.03 ± 0.05`, replica r0); both are compatible with
zero within 1.4 sigma, but a negative value cannot come from conduction with a
temperature jump and would mean curvature of the profile near the slabs or noise in the
extrapolated edge temperature (it is computed from 2 bins). [observation] With a mean
free path of 11.3 and a half box of 60 at `Lz = 120`, the temperature jumps at the slabs
(Knudsen layers) are a large part of the total temperature difference; the end-to-end
values are therefore not bulk conductivities, and only the interior estimator, or a
comparison with B20 in the same box, can be used for the chemistry.

**Reactive members.** [measured] B7 rises with `Lz`: `lambda_interior` = 0.502 ± 0.041,
0.654 ± 0.038, 0.726 ± 0.057 at 120, 240, 480. Compared with B20 in the same box
(Table 4.5) the increment is `-0.022 ± 0.056`, `+0.101 ± 0.059`, `+0.104 ± 0.085`
(1.7 and 1.2 standard errors above zero at 240 and 480). The single `Lz = 960` run gives
`lambda_interior = 0.849 ± 0.140`, `+0.299 ± 0.142` above the B20 weighted mean over
120-480 (there is no B20 run at 960; B20 is flat in `Lz`, see above); but this run is
borderline stationary and its two halves give 1.144 ± 0.121 and 0.675 ± 0.042 (section
4.6), so the 960 conductivity is not a firm point. [measured] B6.5 shows no increment over
B20 at 120 (`-0.036 ± 0.047`) and a small one at 240 (`+0.037 ± 0.065`, 0.6 sigma, now
from two replicas: r0 0.651 ± 0.086, r1 0.527 ± 0.038). [measured] B10 is compatible with
B20 in every box (within 1.7 sigma) (`-0.080 ± 0.046`, `+0.024 ± 0.069`, `-0.091 ± 0.080`
at 120, 240, 480) and its single `Lz = 960` run gives `lambda_interior = 0.540 ± 0.065`
(`-0.010 ± 0.070` against the B20 weighted mean), i.e. still frozen-like. [observation]
Only B7 shows a reactive increase with box length, at the 1-2 sigma level up to 480; with
two replicas per box the HEX errors (6-12 %) are as large as the effect at `Lz <= 240`.

**Composition.** [measured] The cold slab is richer in dimers in all 15 (member, Lz)
cells (Table 4.2, `x_cold - x_hot`). This sign test does not discriminate chemistry: the
frozen B20 is positive in every box as well, with a weighted mean over 120, 240, 480 of
`0.0077 ± 0.0025` (3.0 sigma; `chi^2 = 2.4` for 2 dof), and B6.5 and B10 are of the same
size. The test of chemistry is the member minus B20 in the same box: only B7 at
`Lz = 480` stands out, `+0.0200 ± 0.0070` (2.8 sigma); all other cells with a B20 run lie
within 1.5 sigma of B20 (`-0.008` to `+0.010`; JSON
`x_cold_minus_hot/<group>/<member>_minus_B20`). B7 at 480 has
`x_cold - x_hot = 0.0296 ± 0.0055` (5.4 sigma from zero) and an interior slope
`(12.0 ± 3.5) x 1e-5` (3.5 sigma). [measured] B7 at `Lz = 960` (one run) has the largest
composition signal of the campaign: `x_cold - x_hot = 0.0373 ± 0.0071` and an interior
slope `(8.4 ± 1.3) x 1e-5` (6.3 sigma, but with `tau_int(slope) = 6.0` blocks its error is
uncertain). There is no B20 run at 960; against the B20 weighted mean over 120-480
(`0.0077 ± 0.0025`, which is the right reference if the B20 excess is a Soret effect,
because `F Lz = 0.12` fixes the temperature difference) B7 at 960 is
`+0.0296 ± 0.0075` (3.9 sigma) above B20. Table 4.9 compares every cell with the Brokaw
cell. [hypothesis] In a frozen mixture a composition
difference can only come from thermal diffusion (Soret effect: the heavier dimers collect
on the cold side); this is not in the Brokaw model, which assumes
`J_D = -2 n_s D_12 x'/(1+x)` without a thermal-diffusion term. [measured, a weak test]
Because `F Lz = 0.12` fixes the temperature difference, a Soret effect predicts the same
`x_cold - x_hot` in every box (B20 is compatible with that, `chi^2 = 2.4`) and twice the
value at double flux: `0.0154 ± 0.0051` expected, `0.0068 ± 0.0036` measured for B20
at flux2 (`z = -1.4`). The data neither establish nor exclude the Soret explanation; a
Soret coefficient from the equilibrium runs would settle it. Figure: `hex_composition.png`.

**Table 4.9.** Slab composition difference against the Brokaw cell (the cell has no Soret
term). Source: `results/christmas2026/hex/<group>/<member>_r*.json`, prediction
`brokaw.hex_view` (slab means of the cell, `x_D` difference converted to `x_bound` with
`2/(1+x_D)^2`) with the inputs of Table 4.1. For `Lz = 960` the B20 reference is the
weighted mean over 120-480 (no B20 run at 960).

| Lz | member | HEX x_cold - x_hot | B20 reference | HEX - B20 | Brokaw cell | z (HEX - B20 vs cell) | z (HEX vs cell, no B20 subtracted) |
|---|---|---|---|---|---|---|---|
| 120 | B6.5 | 0.0050 ± 0.0048 | 0.0114 ± 0.0044 | -0.0064 ± 0.0066 | 0.0101 ± 0.0005 | -2.5 | -1.1 |
| 120 | B7 | 0.0030 ± 0.0049 | 0.0114 ± 0.0044 | -0.0084 ± 0.0066 | 0.0072 ± 0.0004 | -2.4 | -0.9 |
| 120 | B10 | 0.0034 ± 0.0045 | 0.0114 ± 0.0044 | -0.0080 ± 0.0064 | 0.0005 ± 0.0001 | -1.3 | +0.6 |
| 240 | B6.5 | 0.0112 ± 0.0060 | 0.0023 ± 0.0043 | +0.0089 ± 0.0074 | 0.0228 ± 0.0008 | -1.9 | -1.9 |
| 240 | B7 | 0.0065 ± 0.0042 | 0.0023 ± 0.0043 | +0.0042 ± 0.0060 | 0.0187 ± 0.0008 | -2.4 | -2.9 |
| 240 | B10 | 0.0124 ± 0.0053 | 0.0023 ± 0.0043 | +0.0101 ± 0.0069 | 0.0018 ± 0.0002 | +1.2 | +2.0 |
| 480 | B7 | 0.0296 ± 0.0055 | 0.0096 ± 0.0044 | +0.0200 ± 0.0070 | 0.0316 ± 0.0010 | -1.6 | -0.4 |
| 480 | B10 | 0.0129 ± 0.0064 | 0.0096 ± 0.0044 | +0.0033 ± 0.0077 | 0.0063 ± 0.0007 | -0.4 | +1.0 |
| 960 | B7 | 0.0373 ± 0.0071 | 0.0077 ± 0.0025 (weighted mean 120-480) | +0.0296 ± 0.0075 | 0.0392 ± 0.0010 | -1.3 | -0.3 |
| 960 | B10 | 0.0017 ± 0.0071 | 0.0077 ± 0.0025 (weighted mean 120-480) | -0.0060 ± 0.0075 | 0.0170 ± 0.0014 | -3.0 | -2.1 |

* [measured] B7 at 960 agrees with the Brokaw cell: `0.0373 ± 0.0071` against
  `0.0392 ± 0.0010` (`z = -0.3`), or `z = -1.3` after subtracting the B20 excess; its
  interior composition slope agrees too (`8.4 ± 1.3` against `9.6 ± 0.2` in 1e-5,
  `z = -0.9`, Table 4.4). B7 at 480 is also close (`z = -0.4`, or `-1.6` after
  subtracting B20). [observation] So at 480 and 960 the composition difference of B7 has
  the size the finite-rate theory predicts, while its conductivity increment at 480 is only
  a third of the prediction (Table 4.5); the composition responds as predicted, the heat
  flux carried by it apparently less. This is two cells and depends on the B20
  subtraction; it is not established. [measured] In the short boxes (120, 240) B6.5 and B7
  lie 1.9-2.5 sigma below the cell after subtracting B20 (B10: `-1.3` and `+1.2`), and B10 at 960 has no composition
  difference (`0.0017 ± 0.0071` against `0.0170 ± 0.0014`, `z = -2.1`).

![HEX composition](figures/christmas2026/hex_composition.png)

*Figure 4.1.* Left: interior composition slope against `Lz` with the Brokaw prediction
(lines and bands at the true `Lz`; same flux rule `F Lz = 0.12`; the data points are
shifted by up to ±4.5 % in `Lz` so that they do not overlap; the B20 prediction is 0,
thick dashed line). Middle: bound fraction in the cold minus
the hot slab, with the Brokaw cell (lines, no Soret term) and the B20 weighted mean over
120-480 (grey band, ± 1 standard error). Right: folded `x_bound(zeta)` profiles of the `Lz = 480` runs (single
replicas; `hex.py` gives no per-bin errors, so the scatter between replicas is the guide);
dotted lines mark the slab edges.

**Temperature.** [measured] Over the 28 HEX runs the molecule-averaged temperature `T_measured` (`runs/C_hex*/*.json`) has mean
`0.9997` (standard error 0.0020) and standard deviation 0.0107 (range 0.9756 to 1.0285).
The individual offsets from 1 are significant. The largest is `C_hex120/B6.5_r0`,
`1.0285 ± 0.0051`. Among the reactive runs the most significant is `C_hex240/B10_r0`,
`1.0116 ± 0.0011` (10.5 sigma); the B20 runs, whose errors are about `1e-4`, are offset by
up to 76 sigma (`C_hex120/B20_r0`, `0.98819 ± 0.00016`; also `C_hex240/B20_r1` +53 and
`C_hex120/B20_r1` +47 sigma). [measured] There is no common offset (mean `0.9997 ± 0.0020`),
unlike the +1 to +3 % of the pilot (PILOT_RESULTS §6). [hypothesis] The longer
equilibration removed the common offset, but each NVE run keeps its own energy, so
individual runs sit up to 3 % from `T = 1`. [measured] 16 of the 28 temperatures (all of
them reactive runs) carry the analyse.py flag `tau_int > T/40` (orange rings in
Figure 4.2); [hypothesis] the composition, and with it the kinetic energy, relaxes slowly
in NVE. **Effect on the prediction.** For the frozen part the temperature dependence is
weak (`lambda_0 ~ sqrt(T)`, 1.5 % for 3 %), but the reactive part is strongly
temperature dependent: at fixed density `d ln lambda_R / dT = -7.6` (van 't Hoff `x_D`
with the family `dU`, Butler-Brokaw scaling) and `d ln k_d / dT = E_a = 8.7` (B6.5), 9.3
(B7) from the A_thermo Arrhenius fit (B10: the B8 value 9.6 assumed). The two partly
cancel in the cell prediction, because a larger `k_d` shortens `ell` and lets more of
the smaller `lambda_R` act. Table 4.7 evaluates the predicted increment over B20 at the
measured mean temperature of each cell ([observation]: a sensitivity estimate with
assumed `sqrt(T)` scaling of `lambda_0` and `D_12`). For B6.5 at `Lz = 120`
(`T = 1.0148`) moving everything except `k_d` to the measured temperature lowers the
predicted increment from 0.090 to 0.083 (`lambda_R` alone falls by about 11 %); with
`k_d` moved too it is 0.092. With both moved no predicted increment
changes by more than 0.005 and no `z` by more than 0.1, so the temperature offsets do not
explain the over-prediction (section 4.5). The `hex.py` `<T>` (bin average of the folded
profile) lies 0.0017-0.0074 above `T_measured`, as expected for a bin average that gives the
thin hot region the same weight as the dense cold one. Figure: `hex_temperature.png`.

**Table 4.7.** Temperature sensitivity of the predicted interior increment over B20
(central inputs; source `results/christmas2026/runs/C_hex*/*.json` for `T`,
`pooled/B_emd`, `pooled/A_thermo/A_thermo__<member>__Temperature*.json` for `E_a`,
`data/family_geometry.json` for `dU`). The frozen reference is evaluated at the B20
temperature of the same box, `lambda_0 sqrt(T_B20)`; `z` uses the errors of Table 4.5.
`Lz = 960` has no B20 run and is left out.

| Lz | member | T (member, mean of replicas) | T (B20) | dln lambda_R/dT | dln k_d/dT | pred. increment at T = 1 | at measured T, k_d kept at T = 1 | pred. increment at measured T | HEX member - B20 | z (at measured T) |
|---|---|---|---|---|---|---|---|---|---|---|
| 120 | B6.5 | 1.0148 | 0.9981 | -7.6 | +8.7 | +0.090 | +0.083 | +0.092 | -0.036 ± 0.047 | -2.3 |
| 120 | B7 | 0.9944 | 0.9981 | -7.6 | +9.3 | +0.059 | +0.061 | +0.058 | -0.022 ± 0.056 | -1.3 |
| 120 | B10 | 0.9922 | 0.9981 | -7.6 | +9.6 | +0.004 | +0.002 | +0.002 | -0.080 ± 0.046 | -1.5 |
| 240 | B6.5 | 0.9941 | 1.0022 | -7.6 | +8.7 | +0.225 | +0.234 | +0.228 | +0.037 ± 0.065 | -2.6 |
| 240 | B7 | 0.9908 | 1.0022 | -7.6 | +9.3 | +0.168 | +0.179 | +0.168 | +0.101 ± 0.059 | -1.1 |
| 240 | B10 | 1.0100 | 1.0022 | -7.6 | +9.6 | +0.013 | +0.014 | +0.015 | +0.024 ± 0.069 | +0.1 |
| 480 | B7 | 1.0028 | 1.0030 | -7.6 | +9.3 | +0.321 | +0.314 | +0.316 | +0.104 ± 0.085 | -2.4 |
| 480 | B10 | 0.9932 | 1.0030 | -7.6 | +9.6 | +0.047 | +0.047 | +0.044 | -0.091 ± 0.080 | -1.6 |


![HEX temperatures](figures/christmas2026/hex_temperature.png)

*Figure 4.2.* Mean temperature of every HEX run: `T_measured` with its `tau_int` error
(circles, coloured by member; orange ring = analyse.py flag `tau_int > T/40`) and the
folded-profile `<T>` of `hex.py` (crosses).

### 4.4 Linear response: double flux

Source: `results/christmas2026/hex/C_hex240/{B7,B20}_r*.json` and
`results/christmas2026/hex/C_hex240_flux2/{B7,B20}_r*.json`. In linear response the
conductivities do not change when the flux is doubled and the composition differences
double; `z` is `(value at 1e-3 - expected multiple x value at 5e-4)` over the combined
error.

**Table 4.3.** Linear response, `Lz = 240`.

| member | quantity | F = 5e-4 | F = 1e-3 | ratio (expected 1 for lambda, 2 for gradients) | z of difference from linear |
|---|---|---|---|---|---|
| B7 | lambda_interior | 0.6539 ± 0.038 | 0.6028 ± 0.025 | 0.92 ± 0.07 | -1.1 |
| B7 | lambda_e2e_edge | 0.586 ± 0.042 | 0.5155 ± 0.019 | 0.88 ± 0.07 | -1.5 |
| B7 | lambda_e2e_slab | 0.5556 ± 0.036 | 0.5114 ± 0.015 | 0.92 ± 0.06 | -1.1 |
| B7 | dx_bound_dzeta (1e-5) | 1.97 ± 5.6 | 13.56 ± 4.5 | – (denominator compatible with 0) | +0.8 |
| B7 | x_cold_minus_hot | 0.006549 ± 0.0042 | 0.01419 ± 0.0068 | – (denominator compatible with 0) | +0.1 |
| B20 | lambda_interior | 0.5526 ± 0.044 | 0.5536 ± 0.022 | 1.00 ± 0.09 | +0.0 |
| B20 | lambda_e2e_edge | 0.5149 ± 0.027 | 0.5064 ± 0.015 | 0.98 ± 0.06 | -0.3 |
| B20 | lambda_e2e_slab | 0.4909 ± 0.026 | 0.4864 ± 0.012 | 0.99 ± 0.06 | -0.2 |
| B20 | dx_bound_dzeta (1e-5) | -0.7802 ± 6.4 | 3.785 ± 4.5 | – (denominator compatible with 0) | +0.4 |
| B20 | x_cold_minus_hot | 0.00232 ± 0.0043 | 0.006763 ± 0.0036 | – (denominator compatible with 0) | +0.2 |

* [measured] B20: all three conductivities agree between the two fluxes (ratios
  1.00 ± 0.09, 0.98 ± 0.06, 0.99 ± 0.06).
* [measured] B7: the double-flux conductivities are 8-12 % lower (ratios 0.92 ± 0.07,
  0.88 ± 0.07, 0.92 ± 0.06; `z = -1.1, -1.5, -1.1`), not significant. [observation] All
  three point the same way, but they come from the same profiles and are strongly
  correlated, so this is one 1-1.5 sigma deviation, not three. The composition responses
  are too noisy to test the doubling: the single-flux values are compatible with zero, so
  no ratio is quoted; the differences from exact doubling are `z = +0.8, +0.1` (B7) and
  `+0.4, +0.2` (B20).
* Conclusion [observation]: the data are consistent with linear response. At 2 sigma they
  exclude only departures larger than about 12-18 % for B20 (largest allowed
  `|1 - ratio| + 2 se`: 0.18, 0.14, 0.12) and about 21-26 % for B7 (0.21, 0.26, 0.21).
  A non-linearity of order 10 % at `F Lz = 0.12` therefore cannot be excluded with two
  replicas.

![HEX linear response](figures/christmas2026/hex_linear_response.png)

*Figure 4.3.* Conductivities at `Lz = 240` with flux `5e-4` (circles) and `1e-3` (squares),
replica means.

### 4.5 HEX against the Brokaw finite-rate theory

Source: prediction from `tools/brokaw.py` (`hex_view`) with the inputs of Table 4.1;
HEX values from Table 4.2. Predictions are central value ± standard deviation over the
input samples; `z` = (HEX - prediction)/(combined error). Lz = 1920 and 3840 are theory only.
The B7 row at 960 is one borderline-stationary run (section 4.6).

**Table 4.4.** Brokaw continuum cell against HEX.

| member | Lz | phi = (Lz/4)/ell | Da | lambda* two-plate | pred. interior | HEX interior | z | pred. e2e_edge | HEX e2e_edge | z | pred. dx_bound/dzeta (1e-5) | HEX dx_bound/dzeta (1e-5) | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B6.5 | 120 | 0.95 | 0.54 | 0.661 | 0.690 ± 0.022 | 0.488 ± 0.028 | -5.6 | 0.667 ± 0.021 | 0.390 ± 0.016 | -10.5 | 24.0 ± 1.2 | 11.7 ± 9.2 | -1.3 |
| B6.5 | 240 | 1.89 | 2.17 | 0.758 | 0.825 ± 0.026 | 0.589 ± 0.047 | -4.4 | 0.776 ± 0.024 | 0.563 ± 0.034 | -5.1 | 25.1 ± 0.9 | 5.9 ± 5.6 | -3.4 |
| B6.5 | 480 | 3.79 | 8.66 | 0.869 | 0.962 ± 0.032 | – |  | 0.901 ± 0.028 | – |  | 17.3 ± 0.5 | – |  |
| B6.5 | 960 | 7.58 | 34.66 | 0.945 | 1.019 ± 0.034 | – |  | 0.982 ± 0.032 | – |  | 9.5 ± 0.2 | – |  |
| B6.5 | 1920 | 15.15 | 138.63 | 0.988 | 1.033 ± 0.035 | – |  | 1.018 ± 0.034 | – |  | 4.8 ± 0.1 | – |  |
| B6.5 | 3840 | 30.31 | 554.52 | 1.011 | 1.035 ± 0.035 | – |  | 1.031 ± 0.035 | – |  | 2.4 ± 0.1 | – |  |
| B7 | 120 | 0.75 | 0.33 | 0.607 | 0.625 ± 0.017 | 0.502 ± 0.041 | -2.8 | 0.611 ± 0.017 | 0.373 ± 0.015 | -10.7 | 17.1 ± 0.9 | 2.6 ± 13.2 | -1.1 |
| B7 | 240 | 1.49 | 1.30 | 0.685 | 0.734 ± 0.017 | 0.654 ± 0.038 | -1.9 | 0.698 ± 0.017 | 0.586 ± 0.042 | -2.5 | 20.8 ± 0.9 | 2.0 ± 5.6 | -3.3 |
| B7 | 480 | 2.98 | 5.20 | 0.800 | 0.887 ± 0.019 | 0.726 ± 0.057 | -2.7 | 0.828 ± 0.018 | 0.691 ± 0.048 | -2.7 | 16.5 ± 0.5 | 12.0 ± 3.5 | -1.3 |
| B7 | 960 | 5.96 | 20.81 | 0.891 | 0.977 ± 0.020 | 0.849 ± 0.140 | -0.9 | 0.929 ± 0.019 | 0.792 ± 0.056 | -2.3 | 9.6 ± 0.2 | 8.4 ± 1.3 | -0.9 |
| B7 | 1920 | 11.92 | 83.23 | 0.946 | 1.003 ± 0.020 | – |  | 0.981 ± 0.020 | – |  | 5.0 ± 0.1 | – |  |
| B7 | 3840 | 23.85 | 332.92 | 0.976 | 1.007 ± 0.020 | – |  | 1.000 ± 0.020 | – |  | 2.5 ± 0.1 | – |  |
| B10 | 120 | 0.17 | 0.02 | 0.596 | 0.597 ± 0.018 | 0.444 ± 0.027 | -4.7 | 0.596 ± 0.018 | 0.367 ± 0.012 | -10.7 | 1.1 ± 0.1 | -1.0 ± 12.2 | -0.2 |
| B10 | 240 | 0.34 | 0.07 | 0.603 | 0.606 ± 0.018 | 0.577 ± 0.053 | -0.5 | 0.604 ± 0.018 | 0.504 ± 0.031 | -2.8 | 2.0 ± 0.2 | 11.7 ± 8.0 | +1.2 |
| B10 | 480 | 0.69 | 0.29 | 0.629 | 0.640 ± 0.019 | 0.532 ± 0.049 | -2.1 | 0.632 ± 0.019 | 0.534 ± 0.039 | -2.3 | 3.4 ± 0.4 | 7.9 ± 3.1 | +1.4 |
| B10 | 960 | 1.38 | 1.14 | 0.701 | 0.736 ± 0.028 | 0.540 ± 0.065 | -2.8 | 0.712 ± 0.025 | 0.626 ± 0.043 | -1.7 | 4.5 ± 0.4 | -1.1 ± 0.8 | -6.4 |
| B10 | 1920 | 2.76 | 4.57 | 0.814 | 0.887 ± 0.046 | – |  | 0.841 ± 0.039 | – |  | 3.9 ± 0.2 | – |  |
| B10 | 3840 | 5.52 | 18.27 | 0.909 | 0.989 ± 0.059 | – |  | 0.945 ± 0.052 | – |  | 2.3 ± 0.1 | – |  |
| B20 | 120 | 0.00 | 0.00 | 0.566 | 0.566 ± 0.013 | 0.524 ± 0.037 | -1.1 | 0.566 ± 0.013 | 0.384 ± 0.015 | -9.3 | -0.0 ± 0.0 | 30.1 ± 10.0 | +3.0 |
| B20 | 240 | 0.00 | 0.00 | 0.566 | 0.566 ± 0.013 | 0.553 ± 0.044 | -0.3 | 0.566 ± 0.013 | 0.515 ± 0.027 | -1.7 | -0.0 ± 0.0 | -0.8 ± 6.4 | -0.1 |
| B20 | 480 | 0.00 | 0.00 | 0.566 | 0.566 ± 0.013 | 0.623 ± 0.064 | +0.9 | 0.566 ± 0.013 | 0.587 ± 0.045 | +0.4 | 0.0 ± 0.0 | 2.3 ± 3.0 | +0.8 |
| B20 | 960 | 0.00 | 0.00 | 0.566 | 0.566 ± 0.013 | – |  | 0.566 ± 0.013 | – |  | 0.0 ± 0.0 | – |  |
| B20 | 1920 | 0.00 | 0.00 | 0.566 | 0.566 ± 0.013 | – |  | 0.566 ± 0.013 | – |  | 0.0 ± 0.0 | – |  |
| B20 | 3840 | 0.00 | 0.00 | 0.566 | 0.566 ± 0.013 | – |  | 0.566 ± 0.013 | – |  | -0.0 ± 0.0 | – |  |

The reactive increment over the frozen control in the same box removes most of the
Knudsen-layer effect, which the continuum theory does not contain (Table 4.5:
measured `lambda(member) - lambda(B20)`, predicted `lambda_cell(member) - lambda_0(member)`;
the predicted error adds the cell and `lambda_0` errors as if independent, which
overestimates it). At `Lz = 960` there is no B20 run: the rows marked so use the B20
weighted mean of `lambda_interior` over 120-480 (`0.550 ± 0.026`, flat in `Lz`), and only
the interior estimator, because the B20 end-to-end values change with `Lz`.

**Table 4.5.** Reactive increment over the frozen control B20 in the same box.

| Lz | member | estimator | HEX member - B20 | predicted cell - lambda_0 | z |
|---|---|---|---|---|---|
| 120 | B6.5 | lambda_interior | -0.036 ± 0.047 | +0.090 ± 0.030 | -2.2 |
| 120 | B6.5 | lambda_e2e_edge | +0.006 ± 0.021 | +0.067 ± 0.030 | -1.7 |
| 120 | B7 | lambda_interior | -0.022 ± 0.056 | +0.059 ± 0.023 | -1.3 |
| 120 | B7 | lambda_e2e_edge | -0.011 ± 0.021 | +0.044 ± 0.023 | -1.8 |
| 120 | B10 | lambda_interior | -0.080 ± 0.046 | +0.004 ± 0.026 | -1.6 |
| 120 | B10 | lambda_e2e_edge | -0.016 ± 0.019 | +0.003 ± 0.026 | -0.6 |
| 240 | B6.5 | lambda_interior | +0.037 ± 0.065 | +0.225 ± 0.033 | -2.6 |
| 240 | B6.5 | lambda_e2e_edge | +0.048 ± 0.044 | +0.176 ± 0.032 | -2.4 |
| 240 | B7 | lambda_interior | +0.101 ± 0.059 | +0.168 ± 0.024 | -1.0 |
| 240 | B7 | lambda_e2e_edge | +0.071 ± 0.050 | +0.131 ± 0.024 | -1.1 |
| 240 | B10 | lambda_interior | +0.024 ± 0.069 | +0.013 ± 0.026 | +0.2 |
| 240 | B10 | lambda_e2e_edge | -0.011 ± 0.041 | +0.011 ± 0.026 | -0.4 |
| 480 | B7 | lambda_interior | +0.104 ± 0.085 | +0.321 ± 0.025 | -2.4 |
| 480 | B7 | lambda_e2e_edge | +0.104 ± 0.065 | +0.262 ± 0.024 | -2.3 |
| 480 | B10 | lambda_interior | -0.091 ± 0.080 | +0.047 ± 0.027 | -1.6 |
| 480 | B10 | lambda_e2e_edge | -0.053 ± 0.059 | +0.039 ± 0.026 | -1.4 |
| 960 (B20: weighted mean 120-480) | B7 | lambda_interior | +0.299 ± 0.142 | +0.411 ± 0.025 | -0.8 |
| 960 (B20: weighted mean 120-480) | B10 | lambda_interior | -0.010 ± 0.070 | +0.142 ± 0.034 | -2.0 |

![HEX lambda vs Lz](figures/christmas2026/hex_lambda_vs_Lz.png)

*Figure 4.4.* HEX conductivity against box length per member (columns). Top: interior fit;
bottom: edge-to-edge. Filled squares: mean of two replicas; open diamonds: cells with one
run only (B7 and B10 at 960); faint circles: single replicas; open triangles next to the
B7 point at 960 (top): conductivity implied by the first (up) and second (down) half of
that borderline-stationary run (labelled with its split-half `z`; their error bars are
nominal, 2-3 times too small, Table 4.10); solid line and
band: Brokaw continuum cell analysed with the same estimator (16-84 % of the input
sampling); dotted: Brokaw's two-plate `lambda*(l = Lz/4)`; dashed and dash-dotted: Green-Kubo
`lambda_0` and `lambda_eq` of the member (grey bands: their errors; no `lambda_eq` for
the frozen B20, which cannot reach it).

* [verified identity] For B20 (`k_d = 0`) the cell gives exactly `lambda_0` for
  `lambda_interior` and `lambda_e2e_edge` in every box (Table 4.4); this is the
  frozen limit checked by `brokaw.py --selftest`.
* [measured] The frozen control agrees with the theory in the interior (`z = -1.1, -0.3,
  +0.9` at 120, 240, 480). The edge-to-edge values of every member lie 9-11 sigma below
  the cell at `Lz = 120` (Knudsen layers, see 4.3).
* [measured] In absolute terms all three reactive members lie below the prediction in the
  interior up to 480 (B6.5 `z = -5.6, -4.4`; B7 `-2.8, -1.9, -2.7`; B10 `-4.7, -0.5, -2.1,
  -2.8` including 960); the one B7 run at 960 is compatible (`-0.9`, interior;
  `-2.3`, edge-to-edge),
  but these absolute `z` are not evidence about the chemistry: the nearly frozen B10, whose
  predicted increment is at most 0.047 up to `Lz = 480`, is itself 0.11-0.15 below its
  `lambda_0` at 120 and `z = -3.8` below it over 120-480 (section 4.3), so a common
  estimator or Knudsen bias dominates them. The chemistry is tested by the increments over
  B20 in the same box (Table 4.5), which are also smaller than predicted: B6.5
  `z = -2.2` (120) and `-2.6` (240), B7 `-1.3, -1.0, -2.4` (120, 240, 480), B10 within
  1.6 sigma up to 480; at 960 (against the B20 mean over 120-480) B7 `-0.8` and B10
  `-2.0`. [measured] The predicted interior composition slopes are also larger than
  measured at `Lz = 240` (B6.5 `25.1 ± 0.9` vs `5.9 ± 5.6`, `z = -3.4`; B7 `20.8 ± 0.9` vs
  `2.0 ± 5.6`, `z = -3.3`, in units of 1e-5), but not for B7 at 480 (`z = -1.3`) and 960
  (`8.4 ± 1.3` vs `9.6 ± 0.2`, `z = -0.9`); the slab composition differences of B7 at 480
  and 960 agree with the cell as well (Table 4.9).
* [measured] B7 rises from `Lz = 120` to 480 by `0.224 ± 0.070` in `lambda_interior`
  (3.2 sigma), but B20 also changes by `+0.099 ± 0.074` between these boxes (1.3 sigma), so the
  rise attributable to chemistry is the increment of Table 4.5. [observation] The data
  follow the trend of theory for B7 but reach only a third to two thirds of the predicted
  reactive increment (0.10 against 0.17 at 240, 0.10 against 0.32 at 480); B6.5, which
  should show the largest effect, shows `0.04 ± 0.07` against 0.23 at 240. At 960 the
  whole B7 run gives `0.30 ± 0.14` against 0.41, compatible with the theory, but its first
  half alone would lie above and its second half below the prediction (section 4.6),
  so this point neither confirms nor refutes the theory. At `Lz <= 240` the composition
  gradients, which drive the reactive heat flux, are correspondingly smaller than
  predicted; at 480 and 960 the B7 composition matches the theory while the conductivity
  increment at 480 does not. The theory therefore over-predicts the finite-rate
  enhancement of the conductivity in the short, rarefied boxes (`Lz <= 480`).
* [hypothesis] Candidate reasons, none established here: (i) the continuum description fails
  when the penetration length (32-40 for B6.5/B7) is only 3-4 mean free paths: a
  dimer formed near the cold slab travels a mean free path before its next collision, so
  local chemical equilibrium and Fick's law do not hold on the scale of `ell`; (ii) the
  reaction inside the slabs and the slab boundary conditions (mapping limits (a), (b), (e)
  of DERIVATIONS §7); (iii) a Soret flux, which the model omits (see the B20 composition
  gradient); (iv) the HEX temperature differs from 1 by up to 3 % per run while the inputs
  are at `T = 1`: the sensitivity estimate of Table 4.7 shifts the predicted increments by
  at most 0.005, so this is unlikely to matter, although the estimate rests on assumed
  `sqrt(T)` scalings and, for B10, on the `E_a` of B8; (v) the `k_d` that relaxes the
  composition may be smaller than the counted `k_d`: section 02 (02_equilibrium_kinetics,
  2d) finds `tau_int(N_D)` 1.6 ± 0.3 (B6.5) and 2.0 ± 0.4 (B7) times the isothermal
  `tau_chem` in B_emd and names geminate re-association (a pair that dissociates and
  re-forms without relaxing the composition) as one possible cause, although it also calls
  these `tau_int` values unreliable (all flagged `> T/40`). Table 4.8 shows the effect of
  an effective `k_d / f` with these factors: for B7 `ell` grows from 40 to 57, `phi` at
  480 falls from 2.98 to 2.11, the two-plate `lambda*` from 0.800 to 0.741, and the
  predicted increment at 480 from 0.321 to 0.242 (at 240 from 0.168 to 0.100, which then
  matches the measured `0.101 ± 0.059`). With the B7 increment at 480 (`0.104 ± 0.085`)
  `z` would move from `-2.4` to about `-1.6`. So (v) could explain a third or more of the
  over-prediction for B7, but not the small increment of B6.5 at 240 (`0.037 ± 0.065`
  against 0.172 even with `k_d / f`). A larger `Lz` (where `ell` is many mean free paths)
  is the clean test: the `C_hex960` B7 run is the first such point; at 960 `k_d / f`
  lowers the predicted increment only from 0.411 to 0.374 (Table 4.8), so the two
  explanations cannot be told apart there with an error of 0.14, and the run is
  borderline stationary (4.6).
  (Tested in 2e, 31 December 2026: same-pair re-association is below 0.1 %; the slow relaxation comes from short-lived bonds, and the committed rate is f_long k_d. See 2e and 4.6c.)

**Table 4.8.** Sensitivity of the prediction to an effective `k_d / f`, with
`f = tau_int(N_D) / tau_chem` from `results/christmas2026/runs/B_emd/<member>_r*.json`
(mean ± SE over 7 replicas, every value flagged `tau_int > T/40`); central inputs
otherwise.

| member | f | Lz | ell | phi | lambda* two-plate | pred. interior increment (k_d) | pred. interior increment (k_d / f) |
|---|---|---|---|---|---|---|---|
| B6.5 | 1.56 ± 0.35 | 120 | 39.6 | 0.76 | 0.642 | +0.090 | +0.061 |
| B6.5 | 1.56 ± 0.35 | 240 | 39.6 | 1.51 | 0.722 | +0.225 | +0.172 |
| B6.5 | 1.56 ± 0.35 | 480 | 39.6 | 3.03 | 0.836 | +0.362 | +0.322 |
| B6.5 | 1.56 ± 0.35 | 960 | 39.6 | 6.06 | 0.924 | +0.419 | +0.407 |
| B7 | 2.00 ± 0.42 | 120 | 57.0 | 0.53 | 0.588 | +0.059 | +0.031 |
| B7 | 2.00 ± 0.42 | 240 | 57.0 | 1.05 | 0.638 | +0.168 | +0.100 |
| B7 | 2.00 ± 0.42 | 480 | 57.0 | 2.11 | 0.741 | +0.321 | +0.242 |
| B7 | 2.00 ± 0.42 | 960 | 57.0 | 4.21 | 0.851 | +0.411 | +0.374 |

* [observation] The B10 increments over B20 are compatible with the small predicted ones
  up to `Lz = 480` (`phi <= 0.7`, predicted increment `<= 0.047`, `z` within 1.6); in
  absolute terms, however, B10 lies 0.06-0.15 below `lambda_0(B10)` (section 4.3). At `Lz = 960`
  the theory predicts the start of the rise (`0.736 ± 0.028` interior, `phi = 1.4`), the
  single run gives `0.540 ± 0.065` (`z = -2.8`; increment over the B20 mean of 120-480
  `-0.010 ± 0.070` against `+0.142 ± 0.034`, `z = -2.0`) and a composition slope of
  `(-1.1 ± 0.8) x 1e-5` against `4.5 ± 0.4` predicted (`z = -6.4`). This run has
  `tau_int(slope) = 5.7` blocks out of 120 (FLAG: the slowest thermal mode of the long box
  is not short against the run), so its errors are, with those of the B7 run at 960
  (`tau_int(slope) = 6.0`), the least reliable of the campaign. Its relaxation fit was not
  significant (significance 4.2), so `hex.py` never applied the split-half test to it.

### 4.6 The two reanalysed runs; B7 at `Lz = 960` is borderline stationary

In the campaign archive `hex.py` rejected `C_hex240/B6.5_r0` ("only 2 blocks start after
skip 19526.2") and `C_hex960/B7_r0` ("only 0 blocks start after skip 43438.3"). The runs
themselves had finished normally (`analyse.py` gives `T_measured = 0.9936 ± 0.0072` and
`0.9946 ± 0.0025`). The tool was fixed (below) and both runs were reanalysed on DelftBlue
with the fixed `tools/hex.py` of this branch (`results/christmas2026/hex/C_hex240/B6.5_r0.{json,txt}`,
`results/christmas2026/hex/C_hex960/B7_r0.{json,txt}`). Both are now in every table of this
section.

**Outcome of the rerun.** [measured] Both runs again have a "significant" slow component
in the block series of the interior temperature slope, with `3 tau1` longer than two
thirds of the run, so both went to the split-half test. Both passed it (`|z| < 5`), so
`hex.py` kept all blocks (`skip 0`, `stationary: true`) and printed a warning. Table 4.10
lists the test and the conductivity implied by each half, `lambda_h = F / |slope_h|`
(computed by `hex_finite_rate.py` from the `split_half` record of the JSON).

**Table 4.10.** The two reruns: relaxation fit, split-half test and conductivity of each
half. Source: `results/christmas2026/hex/C_hex240/B6.5_r0.json`,
`results/christmas2026/hex/C_hex960/B7_r0.json` (`relaxation`, `split_half`,
`flux_measured`). The half errors are nominal: they use `tau_int = 0.89` (B7) / 0.66
(B6.5) blocks from the residuals of the whole series after removing a constant, a step and
a trend, not the 5.98 / 1.58 blocks of the raw series that set the whole-run error. They
are 2.98 (B7) / 1.63 (B6.5) times smaller than `sqrt(2)` times the whole-run slope error
of `hex.py`, and about 2-2.4 times too small according to the synthetic calibration below
(split-half `z` divided by these factors: `-1.56` and `-1.19`). "Fit asymptote" is
`F/|a|` of the fit `a + b exp(-t/tau1)` to the slope series, i.e. the conductivity the
fit extrapolates to for `t -> infinity`; it lies beyond the data and is not a measurement.

| run | blocks | tau1 | 3 tau1 / run | split-half z | lambda first half | lambda second half | second - first | second / first | lambda whole run | fit asymptote F/abs(a) |
|---|---|---|---|---|---|---|---|---|---|---|
| C_hex240/B6.5_r0 | 100 | 6509 | 0.98 | -1.94 | 0.774 ± 0.106 | 0.563 ± 0.056 | -0.211 ± 0.120 | 0.73 ± 0.12 | 0.651 ± 0.086 | 0.493 |
| C_hex960/B7_r0 | 120 | 14479 | 1.81 | -4.66 | 1.144 ± 0.121 | 0.675 ± 0.042 | -0.469 ± 0.128 | 0.59 ± 0.07 | 0.849 ± 0.140 | 0.547 |

* [measured] **B6.5, `Lz = 240`, r0**: `tau1 = 6509` (significance 10.4), `3 tau1` = 98 %
  of the 20000 run; halves `-6.46e-4 ± 0.88e-4` and `-8.89e-4 ± 0.88e-4` (`z = -1.94`).
  All 100 blocks used: `lambda_interior = 0.651 ± 0.086`, `lambda_e2e_edge = 0.635 ± 0.059`.
  It agrees with its replica r1 (`0.527 ± 0.038`, `z_rep = +1.3`). [verified on synthetic
  data] On the stationary generator of `tools/test_hex.py` (120 blocks; this run has 100), `|z| >= 1.94`
  occurs in 27 % (correlation 0.9 per block) to 39 % (0.95) of all seeds. So this run is
  an ordinary stationary run; it needs no extension. B6.5 at 240 now rests on two
  replicas.
* [measured] **B7, `Lz = 960`, r0**: `tau1 = 14479` (significance 19.8), `3 tau1 = 43438`
  = 1.81 times the 24000 run; halves `-1.093e-4 ± 0.115e-4` and `-1.853e-4 ± 0.115e-4`
  (`z = -4.66`, just inside `DRIFT_Z = 5`). The temperature gradient in the second half is
  1.7 times that of the first. In conductivity: first half `1.144 ± 0.121`, second half
  `0.675 ± 0.042`, a change of `-0.469 ± 0.128` (ratio `0.59 ± 0.07`); the whole run gives
  `0.849 ± 0.140`. With the nominal errors the first half lies `+1.4` sigma above the
  Brokaw cell (`0.977 ± 0.020`) and `+1.1` above `lambda_eq = 1.008 ± 0.019`; the second
  half lies `-6.5` sigma below the cell and `+2.4` above `lambda_0 = 0.566 ± 0.016`. With
  the half errors scaled by 2 (calibration) or 2.98 (whole-run error, Table 4.10) the
  second half lies `-3.5` or `-2.4` sigma below the cell and the first half `+0.7` or
  `+0.5` above it (the raw `tau_int` behind the factor 2.98 counts a real drift as noise,
  so 2.98 is an upper end). The
  fitted exponential extrapolates to `0.547`, close to `lambda_0`. [observation] The
  B6.5 fit also extrapolates downwards (to 0.493): in both reruns the gradient grew during
  the run.
* **How to read `z = -4.66`.** [verified on synthetic data] With only 10-20 correlation
  times per run the half errors are too small, so `z` is not a unit normal. On the
  stationary generator (1000 seeds, 120 blocks, seeds 1000-1999) the standard deviation of
  `z` is 1.91 (correlation 0.9 per block, median `tau_int(slope)` 3.6 blocks) and 2.41
  (0.95, 4.5 blocks); the real run has `tau_int(slope) = 6.0` blocks, slower than either.
  `|z| >= 4.66` occurs in 2.4 % and 5.8 % of all stationary seeds, and in 19 % (18 of 94)
  and 28 % (50 of 176) of the stationary seeds that, like this run, reach the fallback.
  [observation] So `z = -4.66` is not proof of a drift: a stationary run with a slow
  thermal fluctuation produces it in one case out of three to five among the runs that reach
  the test. Neither is it reassuring: the test has the same `z` for a real slow transient,
  and a 40 % drift of the profile amplitude is detected only in 16 of 20 synthetic seeds
  (calibration below). The generator's slow fluctuation (`amp_sd = 0.15`, correlation
  0.9-0.95 per block; the drift seeds of `tools/test_hex.py` use a weaker `amp_sd = 0.05`)
  is not matched to this run (its `tau_int(slope)` is 6.0 blocks against 3.6-4.5), so the
  19-28 % and the 16-of-20 power figure are only indicative for this run. The data cannot
  decide between the two. The run is
  **borderline stationary**, and it is marked so in Tables 4.2, 4.6 and Figure 4.4.
* **What it means for the 960 point.** [observation] The whole-run value
  `0.849 ± 0.140` is an average over a run in which the implied conductivity fell from
  about 1.14 to about 0.67. If the slope only fluctuated, the whole-run mean is the right
  estimate and agrees with the Brokaw cell (`z = -0.9`; increment over the B20 mean
  `+0.299 ± 0.142` against `+0.411 ± 0.025`, `z = -0.8`), so it is no evidence against
  the theory. If the gradient was still growing, the steady value lies nearer the second
  half or even the fit asymptote (0.55-0.67), i.e. B7 would be nearly frozen-like at 960,
  far below the theory, which would fit the over-prediction seen at 120-480. The 960
  conductivity is therefore not used as evidence for or against the theory. Its composition
  signal (`x_cold - x_hot = 0.0373 ± 0.0071`, Table 4.9) agrees with the Brokaw cell, but
  `hex.py` gives no composition per half, so its stationarity is unchecked too.
* **Recommendation.** [hypothesis, for the user to decide] (1) First run the stationarity
  diagnostics on the existing output (seconds, login node; command below): if the slab
  temperatures and `x_cold - x_hot` move in step with the slope over 6 segments, the run is
  drifting. (2) Then extend `C_hex960/B7_r0` from its checkpoint (`rfmd` extends a finished
  run when `Production.Time` is raised; the result is bit for bit that of the longer run,
  `src/run.rs`). `hex.py` skips `3 tau1` only when that leaves at least a third of the run,
  so with `tau1 = 14479` the run must reach `4.5 tau1 = 65157`, an extension of at least
  41157. We recommend `Production.Time = 68000` (extension 44000, `3 tau1` rounded up):
  after a `3 tau1` skip 24562 time units remain, as much as the present run. At the
  measured production speed of this run (32331 s for 24000 time units,
  `summaries/C_hex960/B7_r0.json`, 1.347 s per time unit) the extension takes about 16.5 h
  on one core. `hex.py` refits `tau1` on the longer series; if the fit then finds a longer
  `tau1` again, that points to a fluctuation, and the split-half test decides as before.
  B6.5 at 240 needs nothing.

**Commands for DelftBlue** (the user runs them; the extension is a Slurm job, not on the
login node; check that `hpc/bin/rfmd` is the binary of the original run, whose sha256 is in
the run's `launches.jsonl`):

```bash
ssh yizewu@login.delftblue.tudelft.nl
cd /scratch/yizewu/ReactiveFluids
module load 2026 cpu python py-numpy
# (1) diagnostics, no skip applied (seconds)
python3 tools/hex.py /scratch/yizewu/xmas/C_hex960/B7_r0/out --stationarity --segments 6
# (2) extension 24000 -> 68000 from the checkpoint
cd /scratch/yizewu/xmas/C_hex960/B7_r0
tail -n 1 launches.jsonl; sha256sum /scratch/yizewu/ReactiveFluids/hpc/bin/rfmd
cp -a out out_t24000 && cp input.json input_t24000.json
python3 -c "import json; d = json.load(open('input.json')); d['Production']['Time'] = 68000.0; json.dump(d, open('input.json', 'w'), indent=1)"
sbatch --account=education-eemcs-courses-tw3740tu --partition=compute-p1 --ntasks=1 --cpus-per-task=1 \
    --mem-per-cpu=2G --time=24:00:00 --job-name=hex960_B7_ext \
    --chdir=/scratch/yizewu/xmas/C_hex960/B7_r0 \
    --wrap "/scratch/yizewu/ReactiveFluids/hpc/bin/rfmd input.json >> stdout.log 2>> stderr.log"
# afterwards (seconds): reanalyse, copy the .json/.txt into results/christmas2026/hex/C_hex960/
python3 /scratch/yizewu/ReactiveFluids/tools/hex.py /scratch/yizewu/xmas/C_hex960/B7_r0/out \
    --json /scratch/yizewu/xmas/analysis/hex/C_hex960/B7_r0.json \
    > /scratch/yizewu/xmas/analysis/hex/C_hex960/B7_r0.txt 2>&1
```

If the job hits its time limit, the last 30-minute checkpoint remains and resubmitting
the same `sbatch` line continues from it.

The rest of this subsection documents the cause of the original failures and the fix.

**Cause.** [verified on the code] `--skip auto` fits
`a + b exp(-t/tau1)` to the block series of the interior slope, with `tau1` scanned up to
three run lengths, and drops the blocks before `3 tau1` whenever the fit "significance"
exceeds 9. The two runs got `tau1 = 6509` (100 blocks, run 20000) and `tau1 = 14479`
(120 blocks, run 24000), so `3 tau1` was 98 % and 181 % of the run. [hypothesis] The
equilibration before sampling was `>= 3 tau_1` of the slowest thermal mode (CAMPAIGN.md),
so such long transients are not expected and the fit most likely found a slow
fluctuation; but `tau1 = 14479` for the B7 run at 960 is several times the slowest
diffusive mode of that box, and a real slow drift (for example of the composition) is
still not excluded: the `--stationarity` output of that run has not been looked at yet
(recommendation above).
[verified on synthetic data] The mechanism works as follows. In a stationary run
the interior slope is correlated over the slowest thermal (and, for a reacting gas,
chemical) mode; with only a few correlation times per run the best-fit exponential then
removes a slow wiggle, the residual autocorrelation time (which normalises the
significance) drops, and the significance passes 9 by chance. With synthetic stationary
data whose profile amplitude fluctuates with a correlation time of 10 blocks (1/10 of
the run; the generator of `tools/test_hex.py`), the old code finds a "significant"
transient in 38 of 300 seeds and aborts in 8 (2.7 %), similar to the campaign rate (2 of
28 HEX runs). The old code had no fallback for a `tau1` that is long but not at the end of
the search range (that case only existed for `tau1` exactly at the grid edge). So the
abort is certainly a weakness of the tool. The reanalysis (above) found B6.5 at 240
stationary and B7 at 960 borderline.

**Fix** (`tools/hex.py`, function `choose_skip`, documented in the module docstring,
item 3). When `3 tau1` would leave less than 1/3 of the run, or `tau1` is at the upper end
of the search range, a split-half test decides: the mean interior slopes of the first
and second half of the run differ by `z` combined standard errors, the errors computed with
one variance and one `tau_int` from the residuals of the whole series after removing a
constant, a step between the halves and a linear trend (the `tau_int` of a half alone is
biased low; the raw whole series would count a drift as noise, and its `z` never exceeds 3
on 100 blocks however large the drift; removing only the half means leaves the drift
inside each half and caps `z` near 5). If `|z| < 5` the transient is treated as a
fluctuation and nothing is skipped (warning). Otherwise the run is flagged
`NOT STATIONARY` (`"stationary": false` in the JSON) and only the last third is used.
**Calibration** [verified on synthetic data]. With only 5-10 correlation times per run
the `tau_int` error underestimates the error of the half means, so `z` is not a unit
normal: on the stationary generator of `tools/test_hex.py` (300 seeds) its standard
deviation is 1.9 and `|z| > 3` in 11 % of the seeds, which is why the threshold is 5 and
not 3. Of the 300 stationary seeds 20 reach the fallback and 2 of them (0.7 % of all seeds,
10 % of those reaching the fallback) are flagged NOT STATIONARY. A linear drift of the
profile amplitude by 40 % over the run is flagged in 16 of 20 seeds, by 60 % or more in
20 of 20. (The first version of this fix, reviewed earlier, removed only the half means
and used `|z| < 3`; it flagged 8 of the 20 stationary seeds that reach the fallback and
detected a 40 % drift with `z = -3.42` only.) A flagged run loses two thirds of its data
but stays unbiased; an undetected drift biases it; the `--stationarity` output should be
looked at for every run that reaches the fallback. Every result now records `skip_reason`,
`stationary` and `split_half`. Runs that did not reach the fallback are unchanged (all 26
successful campaign HEX runs had significance below 9, and the four pilot runs in
`runs/pilot2` give identical results). A new option
`hex.py RUN/out --stationarity [--segments N]` prints the relaxation fit, the split-half
test and, for N consecutive parts of the run, the interior slope, `lambda_interior`,
the slab temperatures, `<T>` and `x_cold - x_hot`, without applying any skip. The error of
a segment mean uses the `tau_int` of the whole series (a segment of 10-30 blocks gives an
erratic, low Sokal `tau_int`) and is rough (factor about 1.5).

**Test** (`tools/test_hex.py`, `check_stationarity_fallback`; `python3 tools/test_hex.py`
passes in 1.3 s): split-half on white noise and on a step; a stationary synthetic run with
a slow amplitude fluctuation on which the old code aborted (`tau1 = 1.23e4`, significance
16.4, `z = -2.76`) now keeps all 100 blocks and recovers `lambda` within 2 SE; a run with a
60 % linear drift is flagged NOT STATIONARY (`z = -6.38`) and analysed on its last third;
60 stationary seeds never abort (0 flagged, at most 2 allowed). With 300 seeds none aborts
and 2 are flagged not stationary (the old code aborted on 8 seeds). On the pilot data with
the significance threshold set to 0 (to force the fallback), `hex120/B20` and `hex240/B20`
keep all blocks (`z = +0.99`, `+1.94`); the four pilot runs give the same conductivities
as before the change.

### 4.6b Diagnostic of C_hex960/B7_r0 (30 December 2026)

The `--stationarity --segments 6` diagnostic recommended above was run on
DelftBlue (output in `results/christmas2026/hex/C_hex960/diagnostics/B7_r0_stationarity.txt`).
It settles the question: the run was **not stationary in its first half, and
is stationary in its second half** [measured].

| segment (time units) | interior conductivity | x_cold - x_hot |
|---|---|---|
| 0-4000 | 1.58 ± 1.1 | 0.038 ± 0.018 |
| 4000-8000 | 1.22 ± 0.57 | 0.054 ± 0.017 |
| 8000-12000 | 0.86 ± 0.35 | 0.031 ± 0.015 |
| 12000-16000 | 0.66 ± 0.20 | 0.030 ± 0.012 |
| 16000-20000 | 0.68 ± 0.12 | 0.029 ± 0.012 |
| 20000-24000 | 0.69 ± 0.17 | 0.042 ± 0.010 |

The interior temperature gradient grows steadily over the first three
segments and is flat over the last three: a transient that ended near
t = 12000, not a slow fluctuation. (The segment errors use the whole-run
tau_int of 6 blocks, which the transient inflates, so they are too large.)
The 15000 time units of equilibration before sampling were not enough for
this box; the CAMPAIGN.md rule (3 tau_1 of the slowest thermal mode) does
not cover the slow chemical part of the transient [hypothesis].

**Second half only** (`--skip 12000`, 60 blocks; output in
`diagnostics/B7_r0_skip12000.txt`) [measured]:

| quantity | HEX, t > 12000 | Brokaw cell | z |
|---|---|---|---|
| lambda_interior | 0.675 ± 0.035 | 0.977 ± 0.020 | -7.6 (-3.3 with error 0.09) |
| lambda_e2e_edge | 0.788 ± 0.069 | 0.929 ± 0.019 | -2.0 |
| increment over B20 (interior; B20 mean over Lz 120-480, 0.550 ± 0.026) | +0.125 ± 0.043 | +0.411 ± 0.025 | -5.7 (-2.9 with error 0.09) |
| x_cold - x_hot | 0.034 ± 0.011 | 0.039 ± 0.001 | -0.5 |
| dx_bound/dzeta (1e-5) | 7.4 ± 2.4 | 9.6 ± 0.2 | -0.9 |

The error of lambda_interior over the second half is uncertain: hex.py gives
0.035 (tau_int of the slope 0.79 blocks), while the weighted mean of the
three steady segments, 0.677 ± 0.088, uses the drift-inflated tau_int. The
true error lies between the two, so the interior value is 3.3 to 7.6 sigma
below the Brokaw cell [measured]. The end-to-end value (0.79 ± 0.07) is
higher than the interior one and only 2 sigma below its prediction; the
difference between the two estimators in this box is not understood
[observation].

**Consequence.** The B7 point at Lz = 960 is now usable. Compared with the
counted-rate prediction above it looks like a large shortfall of heat at a
matching composition gradient; section 4.6c shows that this comparison used the
wrong reaction rate, and repeats it with the committed rate.

### 4.6c With the committed reaction rate the HEX results agree with the theory (31 December 2026)

Section 2e shows that about 80 % of the counted bonds live less than a few time
units and do not change the composition; the rate that relaxes the composition is
k_d,eff = f_long k_d, with f_long = 0.197 (B6.5), 0.208 (B7) and 0.251 (B10) for
bonds living at least 20. The Brokaw penetration length depends on that rate, so
every prediction of this section that used the counted k_d overstated the
chemical part in the finite boxes. Table 4.11 repeats the comparison with
k_d,eff (`tools/report/hex_finite_rate.py`, `committed_rate_comparison`; the
measured columns are those of Tables 4.4 and 4.9; the error of the committed
prediction adds the binomial error of f_long).

**Table 4.11.** Counted against committed k_d. Interior increment = HEX interior
conductivity minus B20; composition = x_cold - x_hot minus B20.

| member | f_long | Lz | ell counted / committed | interior increment: HEX | pred. counted | z | pred. committed | z | x_cold - x_hot minus B20: HEX | pred. counted | z | pred. committed | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B6.5 | 0.197 ± 0.003 | 120 | 32 / 71 | -0.036 ± 0.047 | +0.090 | -2.4 | +0.020 ± 0.022 | -1.1 | -0.0064 ± 0.0066 | 0.0101 | -2.5 | 0.0025 ± 0.0005 | -1.4 |
| B6.5 | 0.197 ± 0.003 | 240 | 32 / 71 | +0.037 ± 0.065 | +0.225 | -2.7 | +0.069 ± 0.026 | -0.5 | +0.0089 ± 0.0074 | 0.0228 | -1.9 | 0.0085 ± 0.0009 | +0.1 |
| B7 | 0.208 ± 0.004 | 120 | 40 / 88 | -0.022 ± 0.056 | +0.059 | -1.4 | +0.013 ± 0.017 | -0.6 | -0.0084 ± 0.0066 | 0.0072 | -2.4 | 0.0018 ± 0.0004 | -1.5 |
| B7 | 0.208 ± 0.004 | 240 | 40 / 88 | +0.101 ± 0.059 | +0.168 | -1.1 | +0.047 ± 0.017 | +0.9 | +0.0042 ± 0.0060 | 0.0187 | -2.4 | 0.0062 ± 0.0008 | -0.3 |
| B7 | 0.208 ± 0.004 | 480 | 40 / 88 | +0.104 ± 0.085 | +0.321 | -2.5 | +0.142 ± 0.019 | -0.4 | +0.0200 ± 0.0070 | 0.0316 | -1.6 | 0.0169 ± 0.0010 | +0.4 |
| B7 | 0.208 ± 0.004 | 960 | 40 / 88 | +0.299 ± 0.142 | +0.411 | -0.8 | +0.295 ± 0.020 | +0.0 | +0.0296 ± 0.0075 | 0.0392 | -1.3 | 0.0301 ± 0.0010 | -0.1 |
| B10 | 0.251 ± 0.018 | 120 | 174 / 347 | -0.080 ± 0.046 | +0.004 | -1.7 | +0.001 ± 0.018 | -1.6 | -0.0080 ± 0.0064 | 0.0005 | -1.3 | 0.0001 ± 0.0001 | -1.3 |
| B10 | 0.251 ± 0.018 | 240 | 174 / 347 | +0.024 ± 0.069 | +0.013 | +0.2 | +0.003 ± 0.018 | +0.3 | +0.0101 ± 0.0069 | 0.0018 | +1.2 | 0.0005 ± 0.0002 | +1.4 |
| B10 | 0.251 ± 0.018 | 480 | 174 / 347 | -0.091 ± 0.080 | +0.047 | -1.7 | +0.013 ± 0.019 | -1.2 | +0.0033 ± 0.0077 | 0.0063 | -0.4 | 0.0018 ± 0.0007 | +0.2 |
| B10 | 0.251 ± 0.018 | 960 | 174 / 347 | -0.010 ± 0.070 | +0.142 | -2.0 | +0.046 ± 0.028 | -0.7 | -0.0060 ± 0.0075 | 0.0170 | -3.0 | 0.0063 ± 0.0014 | -1.6 |

The B7 Lz = 960 row uses the whole run (`0.299 ± 0.142`). Its steady second half
(4.6b), `+0.125 ± 0.043` (or `± 0.09` with the cautious error), lies `-3.6` (or
`-1.8`) sigma below the committed prediction `+0.295 ± 0.020`; its composition
over the same half, `0.026 ± 0.011` after subtracting the B20 reference `0.0077 ± 0.0025`, agrees (`z = -0.3`)
[measured].

**Verdict** [measured; chi2 values approximate, because the members of one box
share the B20 subtraction]:
* **Interior conductivity:** with the counted rate the ten points give chi2 = 33
  for 10 points; with the committed rate chi2 = 7.6. No single point is beyond
  1.6 sigma, except the steady half of B7 at 960 (above).
* **Composition:** chi2 = 38 with the counted rate, 10.7 with the committed rate.
* So the apparent failure of the finite-rate theory in 4.5 and 4.6b was mostly a
  wrong input: the theory works once it is given the rate that actually relaxes
  the composition. The statement in 4.6b that the composition matches the theory
  while the heat does not compared the raw composition difference with the
  counted-rate prediction; after subtracting B20 both agree with the
  committed-rate prediction.
* **What remains:** the steady half of B7 at 960 (2-4 sigma low, one run). The
  follow-up runs (section 4.6d) do not confirm it: the second B7 run at 960 is
  high, and at 960 the run-to-run scatter exceeds the per-run errors. They tested it: a second B7
  replica at 960 and B6.5 at 480 and 960, where the committed predictions are
  `+0.295`, `+0.189` and `+0.335`.

### 4.6d Follow-up runs (January 2027): composition confirms the committed rate; at Lz = 960 the conductivity scatters between runs

The follow-up of `docs/HEX_PROPOSAL_2027.md` finished on 1 January 2027: two more B7 runs
and two B6.5 runs at Lz = 480, a second B7 run and a B6.5 run at Lz = 960 (30 000
time units of warm-up), and the extension of C_hex960/B7_r0 to 68 000 time units
(`results/hexconfirm2027/`, `results/christmas2026/hex/C_hex960/ext68000/`;
`followup_2027` in `tools/report/hex_finite_rate.py`). All runs pass `--skip auto`
as stationary; D_hex960/B6.5 is borderline (split-half z = +3.85, second half
flatter). The extended B7 run enters with the first 12 000 skipped, as in 4.6b.

**Table 4.12.** Single runs. Increments and composition against the B20 weighted
means over 120-480 (for 480 this differs slightly from Table 4.11, which subtracts
the B20 run of the same box).

B20 reference (weighted mean 120-480): lambda_interior 0.550 ± 0.026, x_cold - x_hot 0.0077 ± 0.0025

| member | Lz | run | split-half z | lambda_interior | increment over B20 | x_cold - x_hot minus B20 |
|---|---|---|---|---|---|---|
| B7 | 480 | C_hex480/B7_r0 |  | 0.759 ± 0.065 | +0.209 ± 0.065 | +0.0142 ± 0.0087 |
| B7 | 480 | C_hex480/B7_r1 |  | 0.694 ± 0.092 | +0.143 ± 0.092 | +0.0295 ± 0.0066 |
| B7 | 480 | D_hex480/B7_r0 | +1.92 | 0.641 ± 0.059 | +0.091 ± 0.059 | +0.0169 ± 0.0058 |
| B7 | 480 | D_hex480/B7_r1 | +0.22 | 0.645 ± 0.072 | +0.095 ± 0.072 | +0.0175 ± 0.0078 |
| B6.5 | 480 | D_hex480/B6.5_r0 | +0.22 | 1.047 ± 0.130 | +0.497 ± 0.130 | +0.0200 ± 0.0048 |
| B6.5 | 480 | D_hex480/B6.5_r1 | -0.90 | 0.896 ± 0.189 | +0.346 ± 0.189 | +0.0182 ± 0.0090 |
| B7 | 960 | C_hex960/B7_r0 (68000, skip 12000) | -2.42 | 0.698 ± 0.040 | +0.148 ± 0.040 | +0.0242 ± 0.0053 |
| B7 | 960 | D_hex960/B7_r0 | -0.27 | 1.106 ± 0.135 | +0.556 ± 0.135 | +0.0101 ± 0.0071 |
| B6.5 | 960 | D_hex960/B6.5_r0 | +3.85 | 1.031 ± 0.134 | +0.481 ± 0.134 | +0.0246 ± 0.0065 |

**Table 4.13.** Runs of one member and box pooled (plain mean; error the larger of
the propagated error and the replica standard error, plus the B20 reference
error), against the Brokaw cell with the counted and the committed k_d.

| member | Lz | runs | increment (pooled) | chi2_rep / dof | pred. counted | z | pred. committed | z | composition (pooled) | chi2_rep / dof | pred. counted | z | pred. committed | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B7 | 480 | 4 | +0.134 ± 0.045 | 2.2 / 3 | +0.321 | -3.8 | +0.142 ± 0.019 | -0.2 | +0.0195 ± 0.0045 | 2.9 / 3 | +0.0316 | -2.6 | +0.0169 ± 0.0010 | +0.6 |
| B6.5 | 480 | 2 | +0.422 ± 0.118 | 0.4 / 1 | +0.362 | +0.5 | +0.189 ± 0.032 | +1.9 | +0.0191 ± 0.0057 | 0.0 / 1 | +0.0337 | -2.5 | +0.0205 ± 0.0010 | -0.2 |
| B7 | 960 | 2 | +0.352 ± 0.206 | 8.4 / 1 | +0.411 | -0.3 | +0.295 ± 0.020 | +0.3 | +0.0172 ± 0.0075 | 2.5 / 1 | +0.0392 | -2.9 | +0.0301 ± 0.0010 | -1.7 |
| B6.5 | 960 | 1 | +0.481 ± 0.136 | 0.0 / 0 | +0.419 | +0.4 | +0.335 ± 0.035 | +1.0 | +0.0246 ± 0.0069 | 0.0 / 0 | +0.0395 | -2.1 | +0.0322 ± 0.0010 | -1.1 |

**What the follow-up shows** [measured]:
* **Composition: the committed rate fits, the counted rate does not.** Over the
  four cells chi2 = 4.5 against the committed prediction and 25.8 against the
  counted one (4 values). The composition difference has small replica scatter
  (chi2_rep consistent with the errors) and is the cleaner test.
* **B7 at 480, now four runs:** gain +0.134 ± 0.045 against +0.142 committed
  (z = -0.2) and +0.321 counted (z = -3.8).
* **B6.5 at 480:** gain +0.42 ± 0.12, above the committed +0.19 (z = +1.9), near
  the counted +0.36; its composition agrees with the committed value (z = -0.2)
  and not with the counted one (z = -2.5). Two runs; no explanation yet.
* **Conductivity gain over the four cells:** chi2 = 4.7 committed, 14.9 counted.
* **At Lz = 960 the two B7 runs disagree:** +0.148 ± 0.040 (extended run) and
  +0.556 ± 0.135 (new run), 2.9 sigma apart (chi2_rep 8.4 for 1 dof). The
  extended run itself drifts: its eight segments of 8 600 time units give
  1.27, 0.73, 0.72, 0.88, 0.77, 0.74, 0.64, 0.56
  (`ext68000/B7_r0_stationarity8.txt`), and over the full 68 000 it gives
  0.750 ± 0.058. So at Lz = 960 the conductivity fluctuates on time scales of
  10^4 time units, longer than the blocks from which hex.py estimates its
  error; **the per-run errors at 960 are too small, by a factor of about 2-3**
  [observation, from two runs and the segments].
* **The earlier shortfall of B7 at 960 (4.6b, 4.6c) is not confirmed.** The
  pooled B7 gain, +0.35 ± 0.21, is compatible with both predictions; the 960
  conductivities cannot tell them apart. B6.5 at 960 (one run, +0.48 ± 0.14)
  likewise.

**Consequences.** The finite-rate Brokaw theory with the committed reaction rate
describes the HEX composition in every cell and the B7 conductivity at 480. The
conductivity at 960 needs several independent runs rather than longer ones, and
its errors should come from the replica scatter. Whether B6.5 at 480 is a
fluctuation of the same kind is open.

### 4.7 Open issues and flags

* `C_hex960/B7_r0` is borderline stationary (split-half `z = -4.66` against the threshold
  5; the two halves imply conductivities of 1.144 ± 0.121 and 0.675 ± 0.042, nominal
  errors 2-3 times too small, Table 4.10). Its
  conductivity is not used as evidence for or against the theory. Recommended (4.6): look
  at `hex.py --stationarity --segments 6` (seconds), then extend the run from its
  checkpoint to `Production.Time = 68000` (about 16.5 core-h) so that the `3 tau1` rule of
  `hex.py` (`tau1 = 14479`) leaves a third of the run.
* B7 and B10 at `Lz = 960` are single runs, and there is no B20 run at 960; increments and
  composition at 960 are taken against the B20 weighted mean over 120-480.
* `pooled/B_emd` gives `x_D` with a jackknife error of exactly 0 (aggregate.py keeps the
  pooled `<N_D>` fixed); the replica standard error (0.0007-0.0013) is used here instead.
  B20 `k_d = 0 ± 0` is genuine (no dissociation event).
* The correlation between `lambda_0` and `lambda_R` (both from the same Onsager
  coefficients) is not available from the pooled files and is neglected in the prediction
  band; the band may be too wide or too narrow by an unknown amount (it is in any case
  much narrower than the HEX errors).
* `C_hex960/B10_r0` and `C_hex960/B7_r0`: `tau_int(slope) = 5.7` and 6.0 blocks of 120,
  the largest of the campaign; their errors are the least reliable. `hex.py` skipped no
  blocks in any run: 26 runs have "no significant transient", the two reruns passed the
  split-half test. The B20 runs carry tiny `T_measured` errors (`1e-4`), so the
  rms of `(T - 1)/se` over all runs (23.9) is dominated by them and is not a useful summary.
* Per-bin profile errors are not written by `hex.py`, so Figure 4.1 (right) shows single
  replicas without error bars.
* The Brokaw prediction uses the Green-Kubo inputs at `T = 1`, while the HEX runs sit at
  `T = 0.976 ... 1.029`. Table 4.7 estimates the effect (at most 0.005 in the predicted
  increment) with assumed `sqrt(T)` scalings of `lambda_0` and `D_12` and, for B10, the
  `E_a` of B8; the tables keep the `T = 1` prediction.
* The interior estimator is not validated in the short boxes: B10 (nearly frozen) lies
  `z = -3.8` below its `lambda_0` over 120-480, and all members lie 0.04-0.15 below
  `lambda_0` at 120. Only increments over B20 are used for the chemistry.
* The cold-side dimer excess of the frozen B20 (`0.0077 ± 0.0025`) is unexplained; the
  Soret test at double flux is weak (`z = -1.4`).
* The effective `k_d` (hypothesis (v)) can only be settled with the raw `series.bin` and
  `events.csv` of B_emd on the cluster (section 02).
* `hex.py` split-half test: calibrated on synthetic data only (threshold 5); its power
  against slow drifts on real runs is unknown. On the synthetic generator `|z| >= 4.66`
  occurs in 19-28 % of the stationary seeds that reach the test, so the test cannot
  decide the B7 run at 960. In both reruns the gradient grew during the run (the fits
  extrapolate to 0.49 and 0.55); two runs are too few to tell whether this is chance.
* The composition difference of B7 agrees with the Brokaw cell at 480 and 960 (Table 4.9)
  while the conductivity increment at 480 is a third of the prediction; whether the
  reactive heat flux is smaller than the composition gradient implies is open.

### Table 4.6 (appendix) single HEX runs

Source: `results/christmas2026/hex/<group>/<run>.json` (`hex.py`, no blocks skipped in any
run) and `T_measured` from `results/christmas2026/runs/<group>/<run>.json`.

**Table 4.6.** Single HEX runs.

| group | run | lambda_interior | lambda_e2e_edge | lambda_e2e_slab | jump fraction | <T> (hex) | T_measured | x_bound hot | x_bound cold | dx_bound/dzeta (1e-5) | z(dx/dzeta) | tau_int(slope) blocks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_hex120 | B6.5_r0 | 0.475 ± 0.039 | 0.407 ± 0.024 | 0.398 ± 0.018 | 0.25 ± 0.06 | 1.0303 | 1.0285 ± 0.0051 | 0.0842 ± 0.0035 | 0.0885 ± 0.0069 | 20.5 ± 12.7 | +1.6 | 0.50 |
| C_hex120 | B6.5_r1 | 0.501 ± 0.042 | 0.373 ± 0.020 | 0.365 ± 0.016 | 0.34 ± 0.05 | 1.0033 | 1.0010 ± 0.0067 | 0.0698 ± 0.0042 | 0.0754 ± 0.0041 | 2.9 ± 13.4 | +0.2 | 0.50 |
| C_hex120 | B7_r0 | 0.490 ± 0.054 | 0.355 ± 0.021 | 0.365 ± 0.018 | 0.33 ± 0.06 | 1.0102 | 1.0076 ± 0.0057 | 0.0966 ± 0.0045 | 0.0975 ± 0.0047 | 1.3 ± 19.4 | +0.1 | 0.76 |
| C_hex120 | B7_r1 | 0.514 ± 0.063 | 0.390 ± 0.021 | 0.380 ± 0.014 | 0.33 ± 0.07 | 0.9834 | 0.9811 ± 0.0074 | 0.0852 ± 0.0041 | 0.0902 ± 0.0061 | 3.8 ± 17.8 | +0.2 | 0.82 |
| C_hex120 | B10_r0 | 0.489 ± 0.047 | 0.385 ± 0.018 | 0.375 ± 0.014 | 0.31 ± 0.06 | 0.9779 | 0.9756 ± 0.0093 | 0.0788 ± 0.0045 | 0.0856 ± 0.0038 | 1.1 ± 14.4 | +0.1 | 0.52 |
| C_hex120 | B10_r1 | 0.399 ± 0.029 | 0.350 ± 0.016 | 0.348 ± 0.014 | 0.22 ± 0.05 | 1.0117 | 1.0088 ± 0.0096 | 0.1017 ± 0.0051 | 0.1016 ± 0.0046 | -3.0 ± 19.8 | -0.2 | 0.50 |
| C_hex120 | B20_r0 | 0.553 ± 0.058 | 0.386 ± 0.020 | 0.372 ± 0.017 | 0.40 ± 0.08 | 0.9906 | 0.9882 ± 0.0002 | 0.0836 ± 0.0048 | 0.0959 ± 0.0041 | 25.1 ± 15.8 | +1.6 | 0.54 |
| C_hex120 | B20_r1 | 0.494 ± 0.048 | 0.381 ± 0.021 | 0.375 ± 0.018 | 0.32 ± 0.07 | 1.0104 | 1.0081 ± 0.0002 | 0.0851 ± 0.0054 | 0.0956 ± 0.0031 | 35.1 ± 12.5 | +2.8 | 0.70 |
| C_hex240 | B6.5_r0 | 0.651 ± 0.086 | 0.635 ± 0.059 | 0.584 ± 0.052 | 0.19 ± 0.07 | 0.9959 | 0.9936 ± 0.0072 | 0.0882 ± 0.0053 | 0.1083 ± 0.0068 | 13.9 ± 8.7 | +1.6 | 1.58 |
| C_hex240 | B6.5_r1 | 0.527 ± 0.038 | 0.490 ± 0.034 | 0.472 ± 0.027 | 0.19 ± 0.06 | 0.9978 | 0.9947 ± 0.0052 | 0.0877 ± 0.0072 | 0.0900 ± 0.0044 | -2.2 ± 7.0 | -0.3 | 0.74 |
| C_hex240 | B7_r0 | 0.654 ± 0.060 | 0.546 ± 0.044 | 0.527 ± 0.048 | 0.27 ± 0.08 | 0.9982 | 0.9954 ± 0.0027 | 0.0805 ± 0.0044 | 0.0845 ± 0.0036 | -1.2 ± 8.0 | -0.2 | 0.61 |
| C_hex240 | B7_r1 | 0.654 ± 0.047 | 0.626 ± 0.072 | 0.584 ± 0.052 | 0.20 ± 0.07 | 0.9887 | 0.9863 ± 0.0052 | 0.0875 ± 0.0045 | 0.0966 ± 0.0042 | 5.2 ± 7.9 | +0.7 | 0.50 |
| C_hex240 | B10_r0 | 0.499 ± 0.069 | 0.442 ± 0.040 | 0.475 ± 0.040 | 0.14 ± 0.07 | 1.0151 | 1.0116 ± 0.0011 | 0.0940 ± 0.0055 | 0.1064 ± 0.0077 | 14.1 ± 14.0 | +1.0 | 1.77 |
| C_hex240 | B10_r1 | 0.655 ± 0.080 | 0.566 ± 0.048 | 0.591 ± 0.049 | 0.19 ± 0.07 | 1.0108 | 1.0084 ± 0.0058 | 0.0969 ± 0.0032 | 0.1093 ± 0.0036 | 9.3 ± 7.8 | +1.2 | 1.17 |
| C_hex240 | B20_r0 | 0.597 ± 0.074 | 0.539 ± 0.045 | 0.485 ± 0.039 | 0.27 ± 0.07 | 1.0012 | 0.9985 ± 0.0001 | 0.0908 ± 0.0043 | 0.0936 ± 0.0049 | 4.7 ± 9.5 | +0.5 | 0.95 |
| C_hex240 | B20_r1 | 0.508 ± 0.049 | 0.491 ± 0.031 | 0.497 ± 0.034 | 0.12 ± 0.07 | 1.0088 | 1.0058 ± 0.0001 | 0.0875 ± 0.0042 | 0.0894 ± 0.0039 | -6.2 ± 8.4 | -0.7 | 1.04 |
| C_hex240_flux2 | B7_r0 | 0.577 ± 0.031 | 0.504 ± 0.029 | 0.502 ± 0.020 | 0.22 ± 0.03 | 1.0043 | 0.9969 ± 0.0041 | 0.0876 ± 0.0049 | 0.1029 ± 0.0069 | 8.5 ± 6.8 | +1.3 | 1.10 |
| C_hex240_flux2 | B7_r1 | 0.629 ± 0.038 | 0.527 ± 0.025 | 0.521 ± 0.023 | 0.25 ± 0.03 | 1.0097 | 1.0033 ± 0.0074 | 0.0825 ± 0.0034 | 0.0955 ± 0.0101 | 18.7 ± 5.9 | +3.2 | 1.25 |
| C_hex240_flux2 | B20_r0 | 0.570 ± 0.032 | 0.501 ± 0.023 | 0.501 ± 0.017 | 0.21 ± 0.03 | 1.0139 | 1.0068 ± 0.0002 | 0.0842 ± 0.0031 | 0.1046 ± 0.0031 | 11.3 ± 4.8 | +2.3 | 1.27 |
| C_hex240_flux2 | B20_r1 | 0.537 ± 0.029 | 0.512 ± 0.020 | 0.472 ± 0.016 | 0.21 ± 0.03 | 1.0166 | 1.0092 ± 0.0002 | 0.0978 ± 0.0036 | 0.0909 ± 0.0046 | -3.7 ± 7.6 | -0.5 | 1.10 |
| C_hex480 | B7_r0 | 0.759 ± 0.065 | 0.610 ± 0.039 | 0.625 ± 0.041 | 0.26 ± 0.09 | 1.0060 | 1.0032 ± 0.0049 | 0.0836 ± 0.0072 | 0.1056 ± 0.0049 | 11.5 ± 5.5 | +2.1 | 0.99 |
| C_hex480 | B7_r1 | 0.694 ± 0.092 | 0.771 ± 0.087 | 0.701 ± 0.064 | 0.09 ± 0.11 | 1.0050 | 1.0024 ± 0.0060 | 0.0788 ± 0.0049 | 0.1160 ± 0.0045 | 12.6 ± 4.2 | +3.0 | 2.08 |
| C_hex480 | B10_r0 | 0.449 ± 0.027 | 0.474 ± 0.027 | 0.516 ± 0.025 | -0.03 ± 0.05 | 0.9972 | 0.9936 ± 0.0024 | 0.0929 ± 0.0071 | 0.1017 ± 0.0038 | 7.5 ± 4.9 | +1.5 | 1.18 |
| C_hex480 | B10_r1 | 0.616 ± 0.093 | 0.594 ± 0.073 | 0.603 ± 0.036 | 0.12 ± 0.08 | 0.9959 | 0.9928 ± 0.0060 | 0.0812 ± 0.0081 | 0.0982 ± 0.0056 | 8.4 ± 3.9 | +2.1 | 3.42 |
| C_hex480 | B20_r0 | 0.693 ± 0.123 | 0.582 ± 0.076 | 0.620 ± 0.065 | 0.19 ± 0.09 | 1.0083 | 1.0053 ± 0.0001 | 0.0892 ± 0.0052 | 0.1060 ± 0.0034 | 4.5 ± 4.2 | +1.1 | 2.17 |
| C_hex480 | B20_r1 | 0.553 ± 0.038 | 0.592 ± 0.047 | 0.551 ± 0.034 | 0.10 ± 0.07 | 1.0038 | 1.0007 ± 0.0001 | 0.0923 ± 0.0033 | 0.0946 ± 0.0054 | 0.2 ± 4.4 | +0.0 | 0.89 |
| C_hex960 | B7_r0 (borderline stationary: split-half z = -4.66) | 0.849 ± 0.140 | 0.792 ± 0.056 | 0.790 ± 0.080 | 0.16 ± 0.16 | 0.9973 | 0.9946 ± 0.0025 | 0.0846 ± 0.0052 | 0.1218 ± 0.0048 | 8.4 ± 1.3 | +6.3 | 5.98 |
| C_hex960 | B10_r0 | 0.540 ± 0.065 | 0.626 ± 0.043 | 0.670 ± 0.054 | -0.12 ± 0.09 | 0.9924 | 0.9892 ± 0.0020 | 0.0810 ± 0.0064 | 0.0827 ± 0.0030 | -1.1 ± 0.8 | -1.4 | 5.68 |
