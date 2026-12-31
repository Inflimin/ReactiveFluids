## 3. Equilibrium transport at T = 1

All numbers in this section come from `tools/report/transport.py`. The script
reads only `results/christmas2026/` (and `data/family_geometry.json` for the
barrier labels and dH). For the numbers it shares with section 2 (van 't Hoff dH
at rho = 0.02, the NVE relaxation time, the CSVR runs, the B20 rate bound) it calls
the estimators of `tools/report/equilibrium_kinetics.py` on the same files, so both
sections get the same values. Every quoted number, its error and its source file
are listed in `results/christmas2026_report/03_transport.json`. Units are reduced
LJ units throughout. Errors are the jackknife errors over replicas from
`tools/aggregate.py`, or are propagated explicitly. "sigma" means
(difference)/(combined error).

**Data.** `B_emd`: 6 members x 7 replicas, NVE, 20000 tau each, T = 1,
rho = 0.02, N = 1024. Size: `B_emd_size256` (N = 256, 16 replicas),
`B_emd_size` (N = 4096, **2 replicas**, 10000 tau). Density: `B_emd_density`
(rho = 0.01 and 0.03, B7 and B20, 6 replicas each). No run wrote correlator
segments (`gk_source = correlators.json (whole run)` in all 102 runs). So the
per-run Green-Kubo errors in `runs/*/*.json` are borrowed from Einstein-Helfand,
and only the replica jackknife of the pooled files is a real error.

**How to read the significances.** Most errors come from a jackknife over 7
replicas. Such an error is itself uncertain by about 30 %, so a Gaussian p-value
is too optimistic. For a single member a Student-t with 6 degrees of freedom is
the conservative reading. For example, 4.0 sigma gives p = 7e-5 for a Gaussian but
p = 0.007 for Student-t(6), and 3.0 sigma gives 0.003 against 0.024 (all in the
JSON under `signif.*`). We treat 2-3 sigma as a hint, not as evidence.

**Checks of the pipeline** [verified identity]:

* Re-pooling the per-replica GK values of `runs/B_emd/*.json` with
  `analyse.derived` reproduces every pooled `lambda_0`, `lambda_eq`,
  `lambda_R`, `D_12`, `eta` and `L_XY` of `pooled/B_emd` to 2e-15.
* lambda_R / lambda_R(BB) = (h_ED/(dH/2))^2 holds to 2e-16 for every member. So
  "lambda_R vs Butler-Brokaw" and "h_ED vs dH/2" are one test, not two.

### 3a. What Green-Kubo measures for a frozen and for a reacting fluid

The equilibrium run gives one 2x2 Onsager matrix: L_EE (energy flux J), L_DD
(dimer mass flux J_D) and the cross term L_ED (docs/DERIVATIONS.md §5). From
this one matrix the tools form two conductivities:

* `lambda_0 = (L_EE - L_ED^2/L_DD)/T^2` is the heat conduction **with zero
  dimer flux**. This is the steady state of a closed box in which the
  composition cannot follow the temperature (frozen chemistry).
* `lambda_eq = L_EE/T^2` is the heat conduction **with zero affinity gradient**
  (mu_D = 2 mu_M everywhere). This is the steady state when the chemistry is
  fast enough to stay in local equilibrium.

Neither formula contains the reaction rate. In an infinite homogeneous system
the GK integrals decay within tau_c of about 10 (the decay time of the J and
J_D correlations, `tau_c` in `runs/*.json`). Reactions occur on the much longer
time 1/k_d: 372 (B6.5) to 11376 (B10), and more than 2.3e6 for B20 (95 % bound;
no event in 6.9e6 dimer-tau; section 2). So to leading order the matrix is that
of the *frozen* mixture for every member [derivation: a physical argument from the
time scales, not a numerical identity]. **lambda_eq of B20 is therefore not a
measured conductivity of a frozen fluid.** It is the conductivity that the B20
mixture *would* have if something kept it in chemical equilibrium. A real B20
slab conducts with lambda_0 at every length. Which of the two applies depends on
the length scale compared with the penetration length sqrt(D_12 tau_chem). Only the
finite-length HEX boxes (section 6) can show the crossover from lambda_0 to
lambda_eq. GK cannot, because it has no length scale.

The one route by which the rate enters GK directly is that each reaction event
removes or adds a dimer velocity in J_D, so the J_D correlation also decays at
rate ~k_d. The expected relative reduction of L_DD is about k_d tau_c(J_D)
[hypothesis]: 0.029 (B6.5), 0.017 (B7), 0.006 (B8), 0.003 (B9), 0.001 (B10)
[measured inputs]. This is below the 2-5 % statistical errors, and it agrees
with the flat D_12 found below.

### 3b. Results per member (B_emd)

Source: `results/christmas2026/pooled/B_emd/B_emd__<member>.json` (D_self and x_D:
mean +- SE over the 7 replicas in `results/christmas2026/runs/B_emd/<member>_r*.json`).

| member | dW | lambda_0 | lambda_eq | lambda_R | lambda_R(BB) | h_ED/(dH/2) | lambda_R/BB |
|---|---|---|---|---|---|---|---|
| B6.5 | 6.5 | 0.600 +- 0.021 | 1.035 +- 0.032 | 0.435 +- 0.028 | 0.396 +- 0.007 | 1.049 +- 0.031 | 1.10 +- 0.07 |
| B7 | 7 | 0.566 +- 0.016 | 1.008 +- 0.019 | 0.442 +- 0.011 | 0.407 +- 0.013 | 1.041 +- 0.016 | 1.08 +- 0.03 |
| B8 | 8 | 0.544 +- 0.017 | 1.016 +- 0.027 | 0.472 +- 0.014 | 0.429 +- 0.011 | 1.048 +- 0.012 | 1.10 +- 0.02 |
| B9 | 9 | 0.559 +- 0.014 | 1.042 +- 0.033 | 0.483 +- 0.029 | 0.433 +- 0.010 | 1.056 +- 0.025 | 1.12 +- 0.05 |
| B10 | 10 | 0.593 +- 0.019 | 1.030 +- 0.069 | 0.437 +- 0.057 | 0.417 +- 0.021 | 1.024 +- 0.046 | 1.05 +- 0.09 |
| B20 | 20 | 0.567 +- 0.014 | 1.090 +- 0.020 | 0.524 +- 0.025 | 0.447 +- 0.013 | 1.083 +- 0.020 | 1.17 +- 0.04 |

| member | D_12 | eta | D_self (MSD) | zeta | zeta_full | x_D (bound) |
|---|---|---|---|---|---|---|
| B6.5 | 5.36 +- 0.09 | 0.1216 +- 0.0028 | 8.496 +- 0.051 | 0.220 +- 0.025 | 0.95 +- 0.23 | 0.0479 +- 0.0010 |
| B7 | 5.42 +- 0.17 | 0.1231 +- 0.0039 | 8.479 +- 0.035 | 0.289 +- 0.057 | 2.40 +- 0.66 | 0.0483 +- 0.0007 |
| B8 | 5.49 +- 0.14 | 0.1167 +- 0.0032 | 8.458 +- 0.024 | 0.237 +- 0.027 | 2.10 +- 0.37 | 0.0506 +- 0.0009 |
| B9 | 5.54 +- 0.13 | 0.1175 +- 0.0036 | 8.528 +- 0.032 | 0.177 +- 0.039 | 1.67 +- 0.51 | 0.0507 +- 0.0011 |
| B10 | 5.36 +- 0.28 | 0.1177 +- 0.0028 | 8.451 +- 0.032 | 0.094 +- 0.017 | 0.69 +- 0.17 | 0.0494 +- 0.0013 |
| B20 | 5.57 +- 0.16 | 0.1200 +- 0.0023 | 8.492 +- 0.024 | 0.0307 +- 0.0008 | 0.0301 +- 0.0018 | 0.0503 (exactly 49 dimers in every replica) |

(The pooled files give x_D with se = 0. That is an artefact of aggregate.py, which
uses the pooled composition in every jackknife sample. The errors above are the
replica scatter of N_D/(N - N_D).)

Figures: ![conductivities vs barrier](figures/christmas2026/transport_lambda_vs_barrier.png)
![eta, D_12, D_self vs barrier](figures/christmas2026/transport_eta_D_vs_barrier.png)

*Left: the four GK conductivities. Right: h_ED/(dH/2); the right-hand axis gives
the same points as lambda_R/lambda_R(BB) = (h_ED/(dH/2))^2. The shaded band is the
weighted mean with the error of the reference dH included (§3c).*

**Barrier independence** (chi-square of a constant; source as above):

| quantity | weighted mean (6) | chi2/dof, all 6 (p) | chi2/dof, 5 reactive (p) | B20 - reactive mean |
|---|---|---|---|---|
| lambda_0 | 0.568 +- 0.007 | 6.5/5 (0.26) | 6.5/4 (0.17) | -0.002 +- 0.016 (-0.2 sigma) |
| eta | 0.1194 +- 0.0012 | 3.0/5 (0.71) | 2.9/4 (0.58) | +0.0008 +- 0.0027 (0.3 sigma) |
| D_12 | 5.45 +- 0.06 | 2.1/5 (0.84) | 1.4/4 (0.84) | +0.14 +- 0.17 (0.8 sigma) |
| D_self | 8.481 +- 0.012 | 4.2/5 (0.53) | - | - |
| lambda_eq | 1.040 +- 0.011 | 10.1/5 (0.07) | 1.1/4 (0.89) | +0.070 +- 0.023 (3.0 sigma) |
| lambda_R | 0.460 +- 0.008 | 11.5/5 (0.04) | 4.5/4 (0.34) | +0.070 +- 0.027 (2.6 sigma) |
| lambda_R(BB) | 0.415 +- 0.004 | 18.8/5 (0.002) | 12.3/4 (0.015) | +0.036 +- 0.014 (2.6 sigma) |
| h_ED/(dH/2) | 1.052 +- 0.008 | 3.4/5 (0.64) | 0.5/4 (0.97) | +0.036 +- 0.021 (1.7 sigma) |
| x_D (replicas) | - | - | 7.4/4 (0.12) | +0.0011 +- 0.0004 (2.6 sigma) |

* **lambda_0, eta, D_12 and D_self do not depend on the barrier** [measured].
  All chi-squares are consistent with a constant, and B20 sits on the mean of
  the reactive members. This is what we expect: the members share the same
  equilibrium and almost the same collisions.
* **lambda_eq and lambda_R are also flat over the five reactive members**
  (p = 0.89 and 0.34) [measured]. B20 is 3.0 sigma and 2.6 sigma higher
  (Student-t(6) p = 0.02 and 0.04, so a hint only). **About half** of the B20
  lambda_R excess, 0.036 +- 0.014 of 0.070 +- 0.027 (51 %), is already in
  lambda_R(BB), i.e. in composition and |dH|. The other half is the 1.7 sigma
  higher h ratio of B20 [observation]. B20 keeps exactly its 49 starting dimers
  (x_D = 0.0503, 2.6 sigma above the reactive mean 0.0492 +- 0.0004), and its
  dilute dH is larger in size (-9.87 against -9.66 to -9.75); lambda_R(BB) grows as
  dH^2 L_DD.
* lambda_R(BB) is not constant among the reactive members (p = 0.015, or about
  2.2 sigma). The x_D values differ by at most 1.8 sigma (B6.5 against B9,
  -0.0028 +- 0.0015), and their chi-square (p = 0.12) is consistent with a
  constant. So x_D differences may contribute to the spread of lambda_R(BB), but
  we cannot show it [observation].
* In the GK sense, lambda_R of B20 (0.52 +- 0.03) is as large as that of the
  reactive members. This is consistent with §3a: GK gives the
  equilibrium-chemistry conductivity whatever the rate [observation; the reason is
  the derivation in §3a]. The expectation in the handover that "B20 has lambda_R
  about 0 in Green-Kubo" does not hold for this estimator.

### 3c. lambda_R against Butler-Brokaw

Source: `pooled/B_emd/B_emd__<member>.json`; the error of lambda_R - BB is
propagated from se(BB) and se(h). h_ED and Q* are energies (reduced units, epsilon)
per unit of J_D. J_D is the velocity sum of the molecules bound in dimers, so this
is **per bound molecule, i.e. per half dimer** (hence the comparison with dH/2).

| member | lambda_R - lambda_R(BB) | sigma | h_ED = L_ED/L_DD | Q* = h_ED - dH/2 |
|---|---|---|---|---|
| B6.5 | 0.039 +- 0.026 | 1.5 | -5.07 +- 0.15 | -0.24 +- 0.15 |
| B7 | 0.034 +- 0.013 | 2.6 | -5.04 +- 0.08 | -0.20 +- 0.08 |
| B8 | 0.043 +- 0.011 | 4.0 | -5.09 +- 0.06 | -0.24 +- 0.06 |
| B9 | 0.050 +- 0.023 | 2.2 | -5.14 +- 0.12 | -0.27 +- 0.12 |
| B10 | 0.020 +- 0.040 | 0.5 | -4.99 +- 0.23 | -0.12 +- 0.23 |
| B20 | 0.077 +- 0.019 | 4.0 | -5.34 +- 0.10 | -0.41 +- 0.10 |

(These errors use the dilute family dH as exact.)

* **lambda_R lies above the Butler-Brokaw value in every member, including
  the frozen B20** [measured]: lambda_R/lambda_R(BB) = 1.05-1.17, with a mean of
  1.106 +- 0.016. The weighted mean of h_ED/(dH/2) is 1.052 +- 0.008 (all six) and
  1.047 +- 0.008 (reactive five). **How significant the excess is depends on the
  reference dH.** If the dilute dH_vH_T1 is taken as exact at rho = 0.02, the
  excess is 6.8 sigma (all six) and 5.6 sigma (reactive). But dH is measured at
  rho = 0.02 only to +-0.18 (van 't Hoff, section 2: -9.68 +- 0.18), which is
  1.9 % of dH/2. With that error included the mean is 1.052 +- 0.022, so
  **2.4 sigma (all six) and 2.1 sigma (reactive)** [measured]. The ratio does not
  depend on the barrier (chi2 3.4/5), so the excess is not related to the reaction
  rate [measured].
* **Not the dimer definition** [measured]. With the geometric dimer flux
  (r < 0.8, EH) instead of the committed "bound" one, h_ED/(dH/2) changes by at
  most 1.2e-4 (B6.5; for example B7: 1.0427 +- 0.0154 geometric against
  1.0426 bound, EH).
* **The dH convention.** dH = dU - kT (ideal gas, one mole of particles fewer)
  is the right quantity for the force -grad[(mu_D/2 - mu_M)/T]. With dU instead
  of dH the ratio would be 1.17 +- 0.01, which is worse [measured arithmetic].
  The dH that would make lambda_R = lambda_R(BB) is 2 h_ED = -10.15 +- 0.08
  (reactive mean; -10.23 +- 0.07 for all six) [measured]. The finite-density van
  't Hoff value is dH = -9.68 +- 0.18 (B6.5, B7, B8; four temperatures). The
  difference is -0.47 +- 0.20 (2.3 sigma; all six: -0.55 +- 0.20, 2.8 sigma). A
  finite-density shift of dH is therefore disfavoured as the full explanation, but
  not excluded [observation].
* **Density test** (B7 and B20 at rho = 0.01, 0.02, 0.03; table in §3f). The
  ratio is constant in density: chi2 0.49/2 (B7) and 0.97/2 (B20). A straight
  line through all six points gives 1.066 +- 0.038 at rho -> 0, which is 1.7
  sigma above 1, with slope -0.3 +- 1.6 [measured]. A correction that grows in
  proportion to rho (non-ideal partial enthalpies) is not seen. The rho = 0.01
  errors (5 %) are too large to exclude one either.
* **Summary of the Butler-Brokaw comparison** [observation]: the data prefer a
  ratio a few per cent above 1 (1.7-2.4 sigma once the uncertainty of the
  reference dH is included). That is a hint, not a result.
* **Hypothesis: thermal diffusion (Dufour/Soret coupling).** In the energy
  representation h_ED is the partial enthalpy difference *plus* the reduced
  heat of transport Q*, the heat carried by a diffusion flux at uniform
  temperature. Butler-Brokaw neglects thermal diffusion. Because
  Q* = h_ED - dH/2 by definition, the GK data alone cannot tell a heat of
  transport from an error in dH/2; giving Q* a name adds no content by itself.
  The data are compatible with it: the same excess for frozen and reacting
  members, no density trend, and Q* = -0.25 +- 0.04 per bound molecule (all six;
  -0.22 +- 0.04 reactive; errors without the dH uncertainty) [hypothesis].
  The content comes from an independent test: in the HEX boxes of B20, where the
  composition is frozen, J_D = 0 in steady state, so the dimer-fraction profile
  against the temperature profile measures h_ED without GK. This test needs the
  chemical potentials at rho = 0.02, i.e. an activity model (or the measured
  finite-density K(T)), not only the ideal-gas formulas.

### 3d. Green-Kubo against Einstein-Helfand

Both estimators use the same window [t1, t2] per replica. GK takes the
correlators computed on the fly, and EH takes the flux integrals in `series.bin`
(two separate data paths). Source: `results/christmas2026/runs/B_emd/*.json`,
pooled as in aggregate.py, and the difference jackknifed over replicas.

* **The two agree to better than 0.7 %** for lambda_eq, lambda_0, lambda_R,
  D_12, eta and h_ED/(dH/2) in every member [measured]. This is 5-10 times smaller
  than the statistical errors of the pooled values.
* **EH is generally a little lower than GK**, not only for eta [measured]:
  L_DD (and so D_12) is lower in all 6 members (-0.17 % to -0.35 %, each about
  1 sigma), L_EE (= lambda_eq) and lambda_0 in 5 of 6 (down to -0.58 % and -0.49 %,
  at most 2.4 sigma), and eta in all 6 (-0.06 % to -0.53 %). eta is the one channel
  where the difference is significant (B7: -0.00059 +- 0.00008, 7.3 sigma;
  Student-t(6) p = 3e-4). h_ED/(dH/2) shows no sign (1 of 6 lower). The size is
  irrelevant to the physics. A likely cause, for all channels, is the small
  difference between a plateau average of the running integral (GK) and a slope
  between t1 and t2 (EH) when the running integral still rises slightly
  [hypothesis].
* The GK trace estimate `zeta_short_GK` ranges from -0.12 to 0.66 over the 42
  runs, so it is unusable, as documented in tools/analyse.py (bias from
  subtracting the mean of PV). zeta is taken from EH only.

![EH vs GK](figures/christmas2026/transport_gk_vs_eh.png)

### 3e. Bulk viscosity and chemical relaxation

zeta (= zeta_short) is the EH slope of the pressure trace over the main window
[t1, t2] (about [55, 165]). zeta_full is the same slope over [l1, l2], with
l1 = max(t2, 3 tau_int(N_D)) and l2 = 3 l1, capped at T_run/10 = 2000. For
every reactive replica the cap applies, so the window is [666.5, 2000].
Sources: `pooled/B_emd/*.json`, `runs/B_emd/*.json` (windows, tau_int(N_D)),
`runs/A_thermo/*_Temperature1.0_r*.json` (CSVR).

**Two baselines for the relaxation time of N_D.** Section 2 (§2d) gives two
formulas. The isothermal one, tau_chem = 1/(k_d(1 + 4 K n_M)), holds when a
thermostat removes the heat of reaction (the CSVR runs). The NVE one adds the
energy feedback, 1/tau_NVE = k_d(1 + 4 K n_M + N_D dU^2/(T^2 C_V)) with
C_V = 2.5 N (an estimate), and is about 2.2 times faster (tau_NVE/tau_chem =
0.46). **B_emd runs are NVE, so tau_NVE is the expected baseline here.** The same
NVE term also halves the equilibrium Var(N_D), and section 2 confirms that halving
in the measured variance (B6.5-B8). Below, every measured time is compared with
both baselines.

**The tau_int estimator itself is biased** [measured on synthetic data]. The
script feeds stationary exponential series (AR(1), T_run = 20000, 300 series per
tau, fixed seed) through `analyse.integrated_time`, the same routine that gives
`tau_ND_bound`. For tau below about 1000 the mean estimate is about 10-20 % too
high, with a large spread: one run scatters by 60-100 % of tau. Above
tau of about 1500 the estimate saturates near T_run/10 = 2000 and is far too low
(left panel of the figure below). So a measured tau_int of about 1300-2000 says
only that tau is longer than about 1000. The tests below compare the measured
mean of 7 runs with the *expected* estimate for each hypothesis.

| member | tau_chem (isoth.) | tau_NVE | tau_int(N_D) measured | ratio to tau_chem | ratio to tau_NVE | expected if tau = tau_chem | expected if tau = tau_NVE | expected if tau = 2.04 tau_chem |
|---|---|---|---|---|---|---|---|---|
| B6.5 | 310 +- 8 | 145 +- 1 | 485 +- 107 | 1.56 +- 0.35 | 3.3 +- 0.7 | 371 +- 111 (+1.1) | 157 +- 20 (+3.1) | 742 +- 214 (-2.4) |
| B7 | 511 +- 9 | 237 +- 2 | 1024 +- 212 | 2.00 +- 0.42 | 4.3 +- 0.9 | 618 +- 191 (+1.9) | 280 +- 71 (+3.5) | 1052 +- 257 (-0.1) |
| B8 | 1385 +- 31 | 628 +- 11 | 1337 +- 191 | 0.97 +- 0.14 | 2.1 +- 0.3 | 1252 +- 270 (+0.4) | 737 +- 213 (+3.1) | 1530 +- 292 (-1.0) |
| B9 | 3609 +- 83 | 1635 +- 23 | 1713 +- 180 | 0.47 +- 0.05 | 1.05 +- 0.11 | 1604 +- 284 (+0.6) | 1343 +- 277 (+2.1) | 1862 +- 277 (-0.8) |
| B10 | 9419 +- 385 | 4286 +- 196 | 1971 +- 287 | 0.21 +- 0.03 | 0.46 +- 0.07 | 1916 +- 276 (+0.2) | 1656 +- 278 (+1.1) | 1991 +- 269 (-0.1) |

(Times in tau. "expected": mean estimate +- SD/sqrt(7) for the true tau of that
column, from the synthetic series; in brackets (measured - expected)/(measured SE).
Sources: `pooled/B_emd/*.json`, `runs/B_emd/*.json`.)

CSVR runs at T = 1 (isothermal, 6 runs of 10000 tau per member; source
`runs/A_thermo/<m>_Temperature1.0_r*.json`): tau_int(N_D)/tau_chem = 2.9 +- 0.7
(B6.5), 2.0 +- 0.3 (B7) and 0.54 +- 0.08 (B8). These runs are only 10000 tau long,
so T_run/10 = 1000 and the same estimator saturates even earlier. The B6.5 and B7
values (920, 1046) sit at that limit, and B8 (781) is below it although its
tau_chem is 1455. We do not use them as a test [observation].

* **The measured tau_int(N_D) of B_emd is consistent with the isothermal
  tau_chem and not with tau_NVE** [observation, model-dependent: it assumes an
  exponential relaxation]. Against tau = tau_chem the five members give
  chi2 = 5.4 for 5 dof. Against tau = tau_NVE they give chi2 = 36.9 for 5 dof:
  B6.5, B7 and B8 lie 3.1-3.5 sigma above the NVE expectation. A fit of
  tau = c tau_chem through the estimator curve gives **c = 1.39 (1.18-1.64)**,
  chi2 1.3/4, i.e. c = 3.0 relative to tau_NVE. The raw ratios tau_int/tau_chem
  (1.56, 2.00, 0.97, 0.47, 0.21) must not be read directly. The first two are
  pushed up by the positive bias at small tau, and B8-B10 are pushed down by the
  saturation.
* **The bulk-viscosity fit** [hypothesis / model-dependent]. A compression changes
  the equilibrium dimer number; the composition lags with time tau, and the
  pressure with it. The pressure-trace correlation then has a slow part
  A exp(-t/tau) that adds zeta_chem = A tau (Mandelstam-Leontovich picture). The
  script computes, for each replica's windows and T_run, the exact expectation of
  the EH estimator for such a part (increments about the run mean, bridge factor
  1 - l/T_run, slope between l1 and l2). That gives the fraction F of A tau that
  each window captures. A joint fit of zeta and zeta_full of the five reactive
  members (z0 = zeta(B20), tau = c x baseline) uses generalised least squares. The
  covariance includes the replica correlation of zeta and zeta_full of each member
  (0.88-1.00) and the z0 error that all ten points share.

  | baseline | best c | Delta chi2 = 1 range | A | chi2/dof | chi2 at c = 1 (9 dof) |
  |---|---|---|---|---|---|
  | tau_chem (isothermal) | 2.04 | 1.78-2.32 | (2.23 +- 0.13)e-3 | 6.2/8 | 23.6 |
  | tau_NVE | 4.42 | 3.84-5.02 | (2.22 +- 0.13)e-3 | 6.2/8 | 63.3 |
  | tau_chem, correlations ignored | 1.86 | 1.60-2.16 | (2.26 +- 0.15)e-3 | 6.6/8 | 22.0 |
  | tau_NVE, correlations ignored | 4.06 | 3.50-4.74 | (2.25 +- 0.14)e-3 | 6.7/8 | 65.9 |

  (Source `pooled/B_emd/*.json`, `runs/B_emd/*.json`. The covariances come from 7
  replicas, so the p-values and ranges are approximate.) A fit of zeta_full
  alone at c = 1 gives A = (2.00 +- 0.24)e-3 with chi2 15.0/4 (p = 0.005). The
  fitted A agrees in size with the ideal-gas NVE estimate 1.9e-3 (d(PV)/dN_D =
  2.32, Var(N_D) = 18.2) [hypothesis-level agreement]. The model reproduces the
  rise of zeta_full from B6.5 to B7/B8 and its fall to B10: for slow members the
  windows see only a fraction F of the chemical part. **The NVE baseline (c = 1
  against tau_NVE) is excluded within this model (chi2 63 for 9 dof).**
* **Both routes give a relaxation slower than tau_NVE, by a factor of about 3
  (tau_int) to 4.4 (zeta)**, or 1.4 to 2.0 times tau_chem. The two estimates of c
  differ by 0.65 +- 0.36 (1.8 sigma), so they roughly agree. **Resolved in 2e
  (31 December 2026):** about 80 % of the counted bonds live less than 20 time
  units, and the committed rate f_long k_d (f_long = 0.20-0.25) predicts the
  measured relaxation; 1/f_long = 3.9-5.1 matches the factor 4.4 of the zeta fit.
  Same-pair re-binding (i) is negligible. The original list follows. Possible explanations
  [hypotheses, untested]:
  (i) quick re-binding of a pair that has just dissociated, which counts as
  events but does not change N_D, so that the event-counting k_d overstates the
  rate that relaxes the composition. This fits the static check: Var(N_D) follows
  the NVE value, while the relaxation is slower, and for a linear relaxation
  1/tau = (net relaxing rate) N_D / Var(N_D);
  (ii) the relaxation of N_D is not a single exponential (e.g. a slow cluster
  mode, S(k_min) = 1.35), so that neither the tau_int curve nor the capture model
  applies exactly;
  (iii) residual bias of the tau_int estimator for the real, integer-valued N_D(t)
  series. The synthetic test covers only Gaussian exponential series.
  Section 2 also lists (i)-(iii) and judges the raw tau_int ratios (1.6-2.9x
  isothermal, 2.1-4.3x NVE) not to be a reliable test on their own. The
  estimator-curve comparison here is the first test that includes B8-B10.
* **What this means for the Brokaw finite-rate comparison (section 6).** The
  rate that relaxes the composition in these NVE boxes is about 1/3 to 1/4.4 of the
  NVE expectation built from the event-counting k_d. We do not turn this into a
  correction factor for HEX. In a HEX box the heat of reaction is conducted away
  locally, so neither the isothermal nor the fixed-energy limit holds exactly.
  Section 6 should treat the effective k_d as uncertain by a factor of 2-4
  [hypothesis].
* **zeta is not converged for any reactive member** [hypothesis / model-dependent].
  How much of the chemical part a window captures depends on c:

  | member | zeta_full - zeta | F_full (c = 2.04) | F_short (c = 2.04) | F_full if tau = tau_NVE | window-free A c tau_chem (c = 2.04) |
  |---|---|---|---|---|---|
  | B6.5 | 0.73 +- 0.23 | 0.81 | 0.15 | 0.99 | 1.4 +- 0.3 |
  | B7 | 2.11 +- 0.67 | 0.64 | 0.087 | 0.97 | 2.3 +- 0.5 |
  | B8 | 1.86 +- 0.37 | 0.28 | 0.028 | 0.82 | 6.3 +- 1.3 |
  | B9 | 1.49 +- 0.52 | 0.081 | 0.008 | 0.47 | 16 +- 3 |
  | B10 | 0.59 +- 0.17 | 0.017 | 0.0015 | 0.17 | 43 +- 9 |

  (The error of zeta_full - zeta treats the two as independent; they are
  correlated by 0.88-1.00, so it is conservative. The error of the window-free
  value is half its range over the Delta chi2 = 1 region in (A, c), about +-21 %,
  with the tau_chem error added.) For the fitted c, zeta_full of B8-B10 is a
  window-dependent number (2-28 % captured), not a material property. If the
  relaxation were as fast as tau_NVE, B6.5 and B7 would be almost fully captured,
  but that baseline does not fit. analyse.py's own `zeta_full_chem_missed`
  (0.09 to 0.49) assumes an infinitely long run and tau = tau_int(N_D), and so
  underestimates the loss for the slow members. The window-free values are
  extrapolations through the model. For a compression faster than tau_chem the
  relevant value is zeta_0 = zeta(B20) = 0.0307 +- 0.0008 [measured]. For B20
  zeta_full - zeta = -0.0006 +- 0.0020 [measured], as expected with no reactions.
  zeta of a reacting gas depends on frequency.
* zeta (the short window) is 0.09-0.29 for the reactive members against 0.031
  for B20. It is therefore not the "fast" bulk viscosity: 0.15-15 % of the chemical
  part already enters [t1, t2] (F_short) [hypothesis / model-dependent].

![tau_int estimator and N_D relaxation](figures/christmas2026/transport_tau_int.png)

*Left: mean output of the analyse.py tau_int estimator for synthetic exponential
series against the true tau (T_run = 20000). Right: measured tau_int(N_D) of B_emd
against the expected estimator output for tau = tau_chem, tau_NVE and the
bulk-viscosity fit.*

![bulk viscosity](figures/christmas2026/transport_zeta.png)

### 3f. Size and density

**Size** (L = (N/rho)^(1/3) = 23.4, 37.1, 58.9). Sources:
`pooled/B_emd_size256/*.json`, `pooled/B_emd/*.json`,
`pooled/B_emd_size/*.json`, and D_self from `runs/<group>/<member>_r*.json`.
**The N = 4096 errors come from a 2-replica jackknife (1 degree of freedom)
and are not reliable.** The robust comparison is N = 256 against N = 1024.

| quantity | B7: N=256 | N=1024 | N=4096 | 256-1024 (sigma) | B20: N=256 | N=1024 | N=4096 | 256-1024 (sigma) |
|---|---|---|---|---|---|---|---|---|
| lambda_0 | 0.592 +- 0.011 | 0.566 +- 0.016 | 0.58 +- 0.08 | +1.3 | 0.584 +- 0.013 | 0.567 +- 0.014 | 0.537 +- 0.008 | +0.9 |
| lambda_eq | 1.048 +- 0.031 | 1.008 +- 0.019 | 1.056 +- 0.028 | +1.1 | 1.041 +- 0.020 | 1.090 +- 0.020 | 1.05 +- 0.15 | -1.7 |
| lambda_R | 0.457 +- 0.028 | 0.442 +- 0.011 | 0.48 +- 0.06 | +0.5 | 0.458 +- 0.015 | 0.524 +- 0.025 | 0.51 +- 0.14 | -2.3 |
| h_ED/(dH/2) | 1.048 +- 0.020 | 1.041 +- 0.016 | 1.112 +- 0.023 | +0.3 | 1.044 +- 0.015 | 1.083 +- 0.020 | 1.10 +- 0.07 | -1.6 |
| D_12 | 5.31 +- 0.20 | 5.42 +- 0.17 | 5.04 +- 0.38 | -0.4 | 5.35 +- 0.10 | 5.57 +- 0.16 | 5.2 +- 0.8 | -1.2 |
| eta | 0.1181 +- 0.0015 | 0.1231 +- 0.0039 | 0.146 +- 0.012 | -1.2 | 0.1183 +- 0.0019 | 0.1200 +- 0.0023 | 0.125 +- 0.005 | -0.6 |
| D_self | 8.386 +- 0.026 | 8.479 +- 0.035 | 8.585 +- 0.050 | -2.1 | 8.456 +- 0.026 | 8.492 +- 0.024 | 8.491 +- 0.036 | -1.0 |
| zeta | 0.235 +- 0.018 | 0.289 +- 0.057 | 0.25 +- 0.04 | -0.9 | 0.0348 +- 0.0010 | 0.0307 +- 0.0008 | 0.037 +- 0.006 | +3.1 |

* **No significant finite-size effect on the conductivities, D_12 or eta** at
  the 2-5 % level [measured]. Of the 16 N = 256 against N = 1024 differences in
  the table, one exceeds 3 sigma: zeta of B20, +0.0040 +- 0.0013 (13 %). B20
  lambda_R (-2.3 sigma) and B7 D_self (-2.1 sigma) are the next largest. With 16
  comparisons, one or two at 2-3 sigma are expected by chance [observation].
* **B20 lambda_0 falls monotonically with N** (0.584, 0.567, 0.537). A weighted
  line in 1/L has a slope of 3.2 sigma and would extrapolate to 0.507 +- 0.015.
  That slope is driven by the N = 4096 point and its 2-replica error (0.008,
  against 0.014 at N = 1024). The steps are only 0.9 sigma (256-1024) and
  1.9 sigma (1024-4096) [observation; flagged]. B7 shows no such trend. More
  N = 4096 replicas would settle it.
* Self-diffusion should rise with L as D(L) = D_inf - 2.837 T/(6 pi eta L)
  (Yeh-Hummer). With the measured eta the expected slope against 1/L is -1.22
  (B7) and -1.25 (B20), a 0.02 difference between N = 256 and 1024. B20
  measures -1.6 +- 1.6 (consistent). B7 measures -7.1 +- 1.9 (3 sigma steeper,
  driven by N = 4096 with 2 replicas) [measured; flagged].
* The figure shows the data only. The straight-line fits in 1/L are listed in the
  JSON (`size.<member>.<q>.slope_1overL`, `.intercept`). Because the N = 4096
  errors are unreliable we do not use them for extrapolation.

![size dependence](figures/christmas2026/transport_size.png)

**Density** (rho = 0.01, 0.02, 0.03; N = 1024). Sources:
`pooled/B_emd_density/B_emd_density__<m>__Density<rho>.json`,
`pooled/B_emd/*.json`, and D_self, x_D and S(k_min) from
`runs/B_emd_density/<m>_Density<rho>_r*.json` and `runs/B_emd/<m>_r*.json`.

| quantity | B7: 0.01 | 0.02 | 0.03 | B20: 0.01 | 0.02 | 0.03 |
|---|---|---|---|---|---|---|
| x_D (bound) | 0.0236 +- 0.0006 | 0.0483 +- 0.0007 | 0.0688 +- 0.0008 | 0.0250 | 0.0503 | 0.0589 |
| lambda_0 | 0.559 +- 0.030 | 0.566 +- 0.016 | 0.612 +- 0.020 | 0.569 +- 0.015 | 0.567 +- 0.014 | 0.584 +- 0.022 |
| lambda_eq | 0.801 +- 0.042 | 1.008 +- 0.019 | 1.203 +- 0.024 | 0.858 +- 0.034 | 1.090 +- 0.020 | 1.141 +- 0.030 |
| lambda_R | 0.242 +- 0.024 | 0.442 +- 0.011 | 0.591 +- 0.027 | 0.289 +- 0.031 | 0.524 +- 0.025 | 0.557 +- 0.023 |
| lambda_R(BB) | 0.219 +- 0.010 | 0.407 +- 0.013 | 0.526 +- 0.007 | 0.238 +- 0.013 | 0.447 +- 0.013 | 0.496 +- 0.010 |
| h_ED/(dH/2) | 1.052 +- 0.057 | 1.041 +- 0.016 | 1.060 +- 0.022 | 1.102 +- 0.053 | 1.083 +- 0.020 | 1.060 +- 0.020 |
| rho D_12 | 0.110 +- 0.005 | 0.108 +- 0.003 | 0.109 +- 0.001 | 0.108 +- 0.006 | 0.111 +- 0.003 | 0.110 +- 0.002 |
| rho D_self | 0.1742 +- 0.0006 | 0.1696 +- 0.0007 | 0.1697 +- 0.0007 | 0.1738 +- 0.0008 | 0.1698 +- 0.0005 | 0.1682 +- 0.0006 |
| eta | 0.119 +- 0.004 | 0.123 +- 0.004 | 0.120 +- 0.002 | 0.121 +- 0.004 | 0.120 +- 0.002 | 0.123 +- 0.005 |
| S(k_min) | 1.156 +- 0.005 | 1.358 +- 0.013 | 1.617 +- 0.016 | 1.151 +- 0.007 | 1.351 +- 0.004 | 1.592 +- 0.008 |

(B20 x_D has no replica spread: every replica keeps its starting dimers.)

* **lambda_0, eta and rho D_12 follow dilute-gas kinetic theory** [measured]:
  lambda_0 and eta do not depend on density (chi2/2 = 3.8 and 0.6 for B7, 0.4 and
  0.4 for B20), and rho D_12 is constant (chi2/2 = 0.12 and 0.34; 0.109 +- 0.001
  and 0.110 +- 0.002).
* **rho D_self is not constant** [measured]. From rho = 0.01 to 0.02 it falls by
  0.0046 +- 0.0009 (B7, 5.0 sigma) and 0.0040 +- 0.0009 (B20, 4.3 sigma), i.e.
  by 2.3-2.6 %. The Yeh-Hummer finite-size correction (L = 46.8 against 37.1)
  explains only 0.0004 of it. From 0.02 to 0.03 rho D_self stays flat for B7
  (0.1696 against 0.1697) and falls slightly for B20 (0.1682). A possible cause is
  the growing dimer fraction, since dimers diffuse more slowly than monomers and
  D_self averages over both [hypothesis]. But B7, whose x_D rises most from 0.02 to
  0.03 (0.048 to 0.069), shows no further fall, so this explanation is incomplete.
  The density dependence of D_self is an open point. It does not affect the
  conductivities.
* lambda_R grows with density because the dimer fraction grows (fixed K: more
  dimers at higher density). lambda_R(BB) follows it, and the ratio
  h_ED/(dH/2) stays flat (§3c) [measured].
* At rho = 0.03, B7 relaxed to x_D = 0.0688 +- 0.0008, while B20 kept its
  starting composition (0.0589), so the two are different mixtures there. BB
  accounts for that. S(k_min) = 1.6 at rho = 0.03 (1.36 at 0.02) shows the
  growing compressibility of the attractive vapour. Clustering is assessed in
  section 1 [observation].

![density dependence](figures/christmas2026/transport_density.png)

### 3g. Self-diffusion

D_self comes only from the MSD of the molecular centres (`D_self_MSD`, fit over
about [55, 550]). No VACF channel was recorded (`D_self_tau_source = "max tau_c
of the window channels (no VACF channel)"` in all 102 runs of this section), so an
MSD/VACF comparison cannot be made from this campaign, and no discrepancy can
be found or ruled out. D_self = 8.481 +- 0.012 (6-member mean, chi2 4.2/5),
and D_self/D_12 = 1.52-1.59 for all members [measured]. D_self is an average
over monomers and molecules bound in dimers, so it is not a species
self-diffusion coefficient. Per-run D_self has no error in analyse.py. The
errors here are the scatter over replicas. Its density dependence is discussed in
§3f.

### 3h. Doubts and open issues

1. **lambda_R > lambda_R(BB) by 5-17 %.** This is 6.8 sigma only if the dilute dH
   is exact at rho = 0.02. With the measured uncertainty of dH at rho = 0.02 it is
   2.4 sigma (all six; 2.1 sigma reactive), and the rho -> 0 extrapolation is
   1.7 sigma above 1. It is not explained by the dimer definition, the barrier or
   density. A finite-density dH would have to be -10.15 +- 0.08 against the
   measured -9.68 +- 0.18 (2.3 sigma). The thermal-diffusion hypothesis needs an
   independent test (Soret profile of B20 in HEX, section 6, with an activity
   model).
2. **The composition relaxes 3-4.4 times more slowly than the NVE estimate
   tau_NVE** (tau_int through the estimator curve: c = 3.0 against tau_NVE, i.e.
   1.39 (1.18-1.64) x tau_chem; bulk-viscosity fit: 4.4 (3.8-5.0) x tau_NVE, i.e.
   2.04 (1.78-2.32) x tau_chem). The NVE baseline is excluded in both (chi2 36.9/5
   and 63/9). Candidates: re-binding, which makes the event-counting k_d overstate
   the relaxing rate; a non-exponential relaxation; estimator bias for the real
   N_D series. (Since tested, section 2e: none of these; the cause is short-lived
   bonds, and the committed rate is f_long k_d with f_long = 0.20-0.25.) For section 6 the effective k_d is
   uncertain by a factor of 2-4. Which limit (isothermal or fixed energy) applies
   in HEX is not settled here.
3. **zeta is not converged** for any reactive member. For the fitted c, zeta_full
   of B8-B10 captures only 2-28 % of the chemical part. A converged chemical bulk
   viscosity needs runs of many tau_chem, or a model-based extrapolation (given
   here as a hypothesis, +-21 %).
4. **The tau_int(N_D) estimator saturates** near T_run/10 and is biased high with
   a large scatter below about 1000 (synthetic test, §3e). Raw tau_int ratios (here
   and in the FLAG lines) should not be read as relaxation times.
5. No correlator segments, so GK errors exist only as replica jackknife (7
   units). The per-run GK errors in `runs/*.json` are borrowed from EH. Gaussian
   p-values on these errors are optimistic; see the Student-t(6) values in the JSON.
6. **B_emd_size (N = 4096) has 2 replicas.** Its jackknife errors have one
   degree of freedom (e.g. B20 lambda_0 0.537 +- 0.008 looks too precise
   against 0.014 at N = 1024 with 7 replicas), and it drives the 3.2 sigma 1/L
   slope of B20 lambda_0 and the steep B7 D_self slope. The N = 4096 point should
   not decide any trend.
7. Zero errors in the pooled files: x_D has se 0 in every group, because
   aggregate.py uses the pooled composition in every jackknife sample (the
   replica SE is given in §3b and §3f instead), and B20 K_bound has se 0, because
   B20 never reacts (49 dimers in every replica). These are not measurement
   precisions.
8. FLAG lines in the B_emd `.txt` files: tau_int > T/40 for N_D, U, T and K in
   30 of 42 runs, ND_bound drift > 3 SE in 4 runs, and the zeta_full warning
   (lags capped) in 32 runs. These concern the statics (section 1/2) and the
   zeta_full window (handled above). The transport plateaus (tau_c of about 10,
   windows [45-65, 135-195]) are far from these limits.
9. rho D_self falls by 2.3-2.6 % from rho = 0.01 to 0.02 (4-5 sigma). This is not
   explained by the finite-size correction, and only partly by the dimer
   fraction.
10. The handover expected lambda_R of about 0 for B20 in GK. That expectation is
    wrong for this estimator (§3a). The frozen-vs-equilibrium distinction can
    only be measured in HEX.
