## 2. Equilibrium and kinetics

All numbers in this section are computed by `tools/report/equilibrium_kinetics.py`
from the per-run `tools/analyse.py` results in `results/christmas2026/runs/B_emd/`
(NVE, T = 1, rho = 0.02, N = 1024, 7 replicas of 20000 tau per member) and
`results/christmas2026/runs/A_thermo/` (CSVR thermostat, T = 0.9 ... 1.1, 6 replicas
of 10000 tau per member and temperature), with family constants from
`data/family_geometry.json` and `data/finite_density_K.json`. Every quoted number,
its error and its source file are listed in
`results/christmas2026_report/02_equilibrium_kinetics.json`.

**How the numbers are made.** The script pools the replicas the same way
`tools/aggregate.py` does: K is the ratio of pooled means, K = V <N_D> / <N_M>^2
with N_M = N - 2 N_D, and k_d is the total number of dissociations divided by the
sum of (duration x <N_D>). k_a is pooled the same way: total associations x V divided
by the sum of (duration x N_M^2). Errors are jackknife errors over replicas. For
k_d and k_a the error is max(jackknife, Poisson 1/sqrt(events)), because with 6-7
replicas the jackknife can come out below the counting error by chance; for k_a of
B6.5 in B_emd it is 0.29 % against a Poisson 0.75 %. The script's pooling
reproduces `results/christmas2026/pooled/*/*.json` (K_bound, k_d, T) to a relative
2e-16, and the jackknife error of K_bound(B7) exactly [verified identity].
Comparisons are given as (difference)/(combined error) = "sigma".

**Two data problems found here (flagged, not hidden).**

1. *Nucleation at T = 0.9* [measured]. In 9 of the 18 `A_thermo` runs at T = 0.9 the
   structure factor at the smallest wave vector grows from about 1.8 to 10-320 in the
   second half of the run, and N_D runs away (for example B6.5 r2: S(k_min) = 323 in
   the second half, N_D drift +186 +- 32). The vapour condenses into droplets, so
   these runs do not measure the homogeneous gas. Every other run of `A_thermo` and
   `B_emd` has S(k_min) <= 2.20 in both halves, so the cut S(k_min) < 3 in both halves
   separates them cleanly. Excluded: B6.5 T0.9 r1-r5, B7 T0.9 r4-r5, B8 T0.9 r3-r4.
   B6.5 at T = 0.9 keeps only one replica, so its error is that run's own tau_int
   error, which `analyse.py` FLAGs. **The pooled files
   `results/christmas2026/pooled/A_thermo/*Temperature0.9*` include the condensing runs
   and must not be used.** The fits below use T = 0.95-1.1 ("4T") as the primary
   result; fits that include the homogeneous T = 0.9 runs ("5T") are secondary.
   Two of the kept T = 0.9 runs pass the cut but show S(k_min) growing from the first
   to the second half: B8 r1 (1.89 -> 2.20) and B8 r5 (1.68 -> 2.09, with an N_D drift
   of +3.3 SE) [measured]. The handover counts growing S as a clustering sign, so these
   two runs may be starting to cluster; this is one more reason to keep 5T secondary.
2. *Zero error on x_D in the pooled files* [verified identity]. `aggregate.py` keeps
   the composition fixed in every jackknife sample (it passes the pooled
   `ND_bound` into every leave-one-out `pooled_transport` call), so its x_D error is
   about 1e-17 by construction. The x_D errors below come from a jackknife of <N_D>
   over replicas. **Warning for other sections:** the same fixed N_D enters every
   pooled transport quantity that depends on composition (for example D_12,
   lambda_R_BB, h_ED), so their pooled jackknife errors also lack the part that
   comes from the replica-to-replica scatter of N_D.

Other flags. In almost every run tau_int(N_D) > T_run/40 (analyse.py FLAG), so the
per-run errors of N_D and K are uncertain; the replica jackknife used here does not
depend on them. Four `B_emd` runs have an N_D drift (last quarter minus first quarter)
of more than 3 SE: B7_r0, B9_r0, B10_r3, B10_r5 [measured].

### 2a. Equilibrium constant and dimer fraction at T = 1, rho = 0.02

K uses geometric dimers (centre distance r < 0.8), the definition of the family's
K_T1. The committed ("bound") definition gives the same K to within 0.015 %
(`K_bound` in the JSON). x_D = N_D / (N - N_D) uses bound dimers. Source:
`results/christmas2026/runs/B_emd/<member>_r*.json` and
`results/christmas2026/runs/A_thermo/<member>_Temperature1.0_r*.json`.

| member | dW | T_meas (NVE) | N_D | x_D | K (NVE, B_emd) | K (CSVR, A_thermo T = 1) |
|---|---|---|---|---|---|---|
| B6.5 | 6.5 | 1.0011 +- 0.0043 | 46.78 +- 0.98 | 0.0479 +- 0.0011 | 2.767 +- 0.070 | 2.884 +- 0.068 |
| B7 | 7 | 0.9974 +- 0.0027 | 47.20 +- 0.62 | 0.0483 +- 0.0007 | 2.796 +- 0.044 | 2.889 +- 0.084 |
| B8 | 8 | 0.9987 +- 0.0024 | 49.29 +- 0.83 | 0.0506 +- 0.0009 | 2.947 +- 0.060 | 2.981 +- 0.067 |
| B9 | 9 | 1.0015 +- 0.0029 | 49.36 +- 1.05 | 0.0506 +- 0.0011 | 2.952 +- 0.076 | - |
| B10 | 10 | 0.9956 +- 0.0033 | 48.19 +- 1.19 | 0.0494 +- 0.0013 | 2.867 +- 0.085 | - |
| B20 | 20 | 1.0000 +- 0.0020 | 49 (fixed) | 0.0503 (fixed) | 2.926 (initial value) | - |

The NVE K is the raw pooled value (ratio of pooled means at the pooled T_meas, which
is within 0.5 % of 1 for every member); it is the primary result.

Reference values: dilute K_T1 = 2.692 (`data/family_geometry.json`, the same for
every member by construction). Finite-density calibration used to set the initial
composition: K_eff = 2.901 (MD, N = 2048), and 2.949 from Thijs Vlugt's MC at
N = 256 (`data/finite_density_K.json`; the file records no error for either).

* **The frozen member B20 is not a measurement** [verified identity]. It has zero
  association and zero dissociation events, and N_D = 49 in every replica, which is
  exactly the initial count. Its K = 2.926 is the value `make_campaign.py` put in
  (K_eff x member factor), and it is left out of every test below. B20 has
  1.7 +- 0.9 % more dimers than the mean of the reactive members (49 against
  48.16 +- 0.44), a 1.9 sigma difference: the frozen control is consistent with the
  reactive composition, or with a mixture up to about 3 % richer in dimers
  [observation, not significant].
* **Fixed-K design** [measured]. The weighted mean over the reactive members B6.5-B10
  is K = 2.852 +- 0.028, and the chi-square of a constant is 7.36 for 4 degrees of
  freedom (p = 0.12). The equilibrium constant does not depend on the barrier within
  the errors (about 3 % per member). In the CSVR runs at T = 1 the three members also
  agree: chi-square 1.23 / 2 (p = 0.54). At the other temperatures the chi-square is
  0.13-0.79 for 2 degrees of freedom, except T = 1.1 with 4.59 / 2 (p = 0.10), which
  is driven by the high B8 point (see 2b). The
  same conclusion comes from the rates: the slope of ln(k_a/k_d) against dW is
  +0.020 +- 0.010 per unit barrier (2.0 sigma, section 2c) [measured]. This is
  weak at most, and B8-B9 sit high while B10 sits low again, so it does not look
  like a trend [observation].
* **Why the NVE replicas scatter** [measured]. In an NVE run each replica keeps the
  total energy that its Langevin preparation gave it; T_meas spreads from 0.9857 to
  1.0162 across replicas. Correcting each replica's K to T = 1 with its own T_r does
  **not** work, because T_r is partly caused by the replica's own N_D: every
  association releases -dU into a box of fixed energy, so a replica that happens to
  have more dimers is also hotter. The correlation of N_D_r with T_r across replicas
  is +0.77 (B8) and +0.81 (B10), with slopes dT/dN_D = +0.0023 and +0.0022, close to
  -dU/C_V = 0.0034; for B6.5 and B7 it is -0.76 and -0.39, for B9 -0.05. The
  correction K_r exp(dU (1/T_r - 1)) therefore increases the replica SD of K
  (B7 0.118 -> 0.165, B8 0.158 -> 0.300, B9 0.199 -> 0.281, B10 0.225 -> 0.413;
  B6.5 unchanged at 0.182), and it is not used. The variable that does explain the
  scatter is the conserved energy per molecule E_r = U/N + (5 (N - N_D) - 3) T / (2N):
  corr(E_r, ln K_r) is between -0.75 and -0.93 in every member, with a common slope
  d ln K / dE = -1.46. Removing this linear dependence roughly halves the replica SD
  (0.083, 0.071, 0.115, 0.106, 0.161 for B6.5-B10). Moving every replica to the
  grand-mean E with this slope gives an indicative weighted mean K = 2.859 +- 0.016,
  chi-square 4.16 / 4. This number is indicative only: U/N differs slightly between
  members because their potentials differ, and the error ignores the uncertainty of
  the slope [observation]. The raw pooled K is the primary result.
* **Against the finite-density calibration** [measured]. The K measured at
  rho = 0.02 lies clearly above the dilute K_T1 = 2.692 (5.8 sigma for the NVE
  weighted mean). The finite-density enhancement assumed by the campaign is
  therefore real. Its size is c = K / K_dilute = 1.059 +- 0.010 from the B_emd mean
  and 1.07-1.11 from the CSVR runs at T = 1, against the calibrated c = 1.078. The
  B_emd value of c is 1.8 sigma below the calibration (equivalently, the NVE mean K is
  1.8 sigma below K_eff = 2.901), if the calibration is treated as exact. The CSVR
  weighted mean at T = 1 (B6.5, B7, B8), K = 2.923 +- 0.042, agrees with K_eff
  (0.5 sigma). For each member the NVE and CSVR values differ by -0.12 +- 0.10
  (B6.5, -1.2 sigma), -0.09 +- 0.09 (B7, -1.0 sigma) and -0.03 +- 0.09 (B8,
  -0.4 sigma): all with the same sign but none significant [observation]. The
  ensemble difference expected for N = 1024 is much smaller than this [hypothesis].

![K against barrier](figures/christmas2026/eqkin_K_vs_barrier.png)

*Figure 2.1. K at T = 1, rho = 0.02 against member. Blue circles: B_emd (NVE), raw
pooled values. Red triangles: A_thermo at T = 1 (CSVR). Green line: the
finite-density calibration K_eff = 2.901 (MD, N = 2048; no error is recorded; the
N = 256 MC value 2.949 is not drawn because it belongs to a different system size).
Dashed line: dilute K_T1. Blue band: weighted mean of the reactive members +- its
error. Open square: B20, the initial value, not a measurement.*

### 2b. van 't Hoff: Delta U and Delta H from K(T)

The convention of `data/family_geometry.json` is dU = kT^2 d ln K / dT for the
number-density K, and dH = dU - kT. The script fits ln K = a - dU / T by weighted
least squares (weights 1/sigma(ln K)^2, x = 1/T_meas) and gives dH = dU - 1 at T = 1.
Source: `results/christmas2026/runs/A_thermo/<member>_Temperature<T>_r*.json`,
homogeneous runs only.

K(T) (geometric dimers; in brackets, the number of homogeneous replicas when it is not 6):

| member | T = 0.9 | T = 0.95 | T = 1.0 | T = 1.05 | T = 1.1 |
|---|---|---|---|---|---|
| B6.5 | 7.79 +- 0.24 (1, FLAG) | 4.60 +- 0.15 | 2.884 +- 0.068 | 1.883 +- 0.025 | 1.314 +- 0.046 |
| B7 | 7.81 +- 0.26 (4) | 4.62 +- 0.18 | 2.889 +- 0.084 | 1.880 +- 0.031 | 1.298 +- 0.074 |
| B8 | 7.94 +- 0.34 (4) | 4.68 +- 0.19 | 2.981 +- 0.067 | 1.783 +- 0.111 | 1.440 +- 0.048 |

van 't Hoff fits [measured]:

| member | dU, 4T (0.95-1.1) | chi2/dof | dH = dU - kT, 4T | family dU_vH_T1 (dilute) | difference | dU, 5T (0.9-1.1) | difference 5T |
|---|---|---|---|---|---|---|---|
| B6.5 | -8.81 +- 0.28 | 0.30/2 | -9.81 +- 0.28 | -8.663 | -0.15 +- 0.28 (-0.5 sigma) | -8.88 +- 0.18 | -1.3 sigma |
| B7 | -8.92 +- 0.36 | 0.07/2 | -9.92 +- 0.36 | -8.678 | -0.24 +- 0.36 (-0.7 sigma) | -8.95 +- 0.21 | -1.3 sigma |
| B8 | -8.27 +- 0.34 (0.50 scaled) | 4.46/2 | -9.27 +- 0.34 | -8.705 | +0.44 +- 0.34 (+1.3 sigma) | -8.49 +- 0.24 | +0.9 sigma |
| weighted mean | **-8.68 +- 0.19** | | **-9.68 +- 0.19** | -8.682 (mean) | +0.01 +- 0.19 (0.04 sigma) | -8.81 +- 0.12 | -1.1 sigma |

* **The van 't Hoff energy at rho = 0.02 agrees with the dilute family value**
  [measured]. The mean of the three members, dU = -8.68 +- 0.19 (dH = -9.68 +- 0.19),
  differs from the dilute value by 0.04 sigma. This supports using the dilute
  dH_vH_T1 for Butler-Brokaw (`--dH auto`). The precision is about 2 %: a
  finite-density correction to dU larger than about 0.4 (2 sigma) is ruled out
  [measured]. The B8 fit has the largest chi-square (4.5 for 2 dof, p = 0.11),
  driven by its T = 1.05 point (1.78 +- 0.11, low) and T = 1.1 point (1.44 +- 0.05, high).
* **Finite-density factor** [measured]. c(T) = K / K_dilute(T), with
  K_dilute(T) = K_T1 exp(-dU_vH_T1 (1/T - 1)), stays between 1.06 and 1.11 for
  T = 0.95-1.1 for B6.5 and B7 and for B8 at T = 0.95 and 1.0 (right panel of
  Figure 2.2). B8 is the exception at the two highest temperatures: c = 1.00 +- 0.06
  at T = 1.05 and 1.18 +- 0.04 at T = 1.1, the latter 2.6 sigma above 1.078. The
  campaign assumed c(T) = 1.078 at all T; this is consistent with B6.5 and B7, but
  not with every B8 point. The B8 T = 1.1 point also drives the fixed-K chi-square at
  T = 1.1 (4.59 / 2) and B8's van 't Hoff chi-square (4.46 / 2). At T = 0.9 the
  homogeneous runs give c = 1.11-1.12. Together with the
  nucleation in half of the T = 0.9 runs, this suggests that association between
  molecules (pre-critical clusters) grows as the vapour approaches condensation
  [observation/hypothesis]. It is also why the 5T fits give a dU about 0.14 more
  negative than the 4T fits.
* The 5T fits are secondary because the T = 0.9 "homogeneous" runs still show
  N_D drifts of more than 3 SE (B7 r3, B8 r5) and so may already be nucleating
  [observation].

![van 't Hoff](figures/christmas2026/eqkin_van_t_hoff.png)

*Figure 2.2. Left: ln K against 1/T with the weighted fits over T >= 0.95. Crosses
are the T = 0.9 runs that condense (excluded); the dashed line is the dilute van 't
Hoff line. Right: finite-density factor c = K / K_dilute(T) against T; the green
line is the calibration value used to set up the campaign.*

### 2c. Kinetics

**Definitions** (`tools/analyse.py`, `docs/DERIVATIONS.md` §8): k_d = dissociations
per bound dimer per unit time, k_a = associations x V / (t N_M^2), so that
dn_D/dt = k_a n_M^2 - k_d n_D in number densities (n_M = monomers per volume, n_D =
dimers per volume).

**Rate constants at T = 1** (B_emd, NVE; source
`results/christmas2026/runs/B_emd/<member>_r*.json`) [measured]:

| member | dW | dissociations | k_d (1/tau) | k_a (sigma^3/tau) | K_kin = k_a/k_d | N_assoc/N_diss |
|---|---|---|---|---|---|---|
| B6.5 | 6.5 | 17587 | (2.685 +- 0.067)e-3 | (7.433 +- 0.056)e-3 | 2.768 +- 0.070 | 1.0005 |
| B7 | 7 | 10749 | (1.627 +- 0.028)e-3 | (4.534 +- 0.044)e-3 | 2.787 +- 0.044 | 0.9967 |
| B8 | 8 | 4108 | (5.95 +- 0.13)e-4 | (1.754 +- 0.027)e-3 | 2.946 +- 0.058 | 0.9998 |
| B9 | 9 | 1578 | (2.283 +- 0.058)e-4 | (6.75 +- 0.17)e-4 | 2.956 +- 0.073 | 1.0013 |
| B10 | 10 | 593 | (8.79 +- 0.36)e-5 | (2.44 +- 0.17)e-4 | 2.78 +- 0.13 | 0.970 |
| B20 | 20 | 0 | < 4.4e-7 (95 %) | < 1.3e-6 (95 %) | - | - |

B20: no events in 7 x 20000 tau, an exposure of 6.86e6 dimer-tau. The one-sided 95 %
Poisson upper limit (3.00 events / exposure) is k_d < 4.4e-7. The ln k_d fit below,
extrapolated to dW = 20, predicts 4.7e-9 (ln-error 0.12), consistent with the limit.
B20 is chemically frozen on the campaign time scale: the expected number of events
is 6.86e6 x 4.7e-9 = 0.03 [measured bound + extrapolation].

* **Barrier dependence** [measured]. A weighted fit of ln k_d against dW (B6.5-B10)
  gives a slope of **-0.982 +- 0.010** per unit barrier (chi-square 1.72 / 3,
  p = 0.63). This agrees with the pilot's -0.98 +- 0.03 at rho = 0.03 (difference
  -0.002 +- 0.032, 0.05 sigma), and is 1.8 sigma from -1. For ln k_a the slope is
  -0.963 +- 0.008 (chi-square 1.79 / 3), 4.8 sigma shallower than -1 [measured].
  So k_d falls by close to a factor e per unit barrier at kT = 1, as expected if the
  dissociation free-energy barrier rises one-for-one with the label dW; k_a falls
  slightly less [hypothesis for the interpretation]. The difference of the two
  slopes is the small K slope above.
* **Detailed balance** [verified identity, not an independent test]. With the
  estimators of `analyse.py`, K_kin / K_bound = N_assoc / N_diss holds exactly for
  every run (largest relative deviation 4e-16 over all B_emd and A_thermo runs).
  The "K_kinetic" line of each .txt file therefore measures only whether the run is
  stationary. Pooled over the replicas, N_assoc / N_diss is 1 within 0.3 % for
  B6.5-B9 and 0.970 for B10 (575 against 593 events). N_assoc - N_diss summed over
  the replicas is exactly the change of N_D between the start and the end of
  sampling: +9, -35, -1, +2 and -18 for B6.5-B10. For stationary fluctuations its SD
  is sqrt(2 sum var_r), with var_r the within-run variance of N_D: 14.7, 18.4, 16.2,
  13.5 and 9.0, so the changes are 0.6, -1.9, -0.1, 0.2 and -2.0 sigma [measured].
  (For B10 the within-run variance is biased low because the run is only about
  5 NVE relaxation times long; with the B6.5-B8 mean variance, 20.4, B10 is
  -1.1 sigma.) All are below 2 sigma and consistent with stationary fluctuations;
  the B10 ratio 0.970 (= 1 - 18/593) is noise. An initial-count relaxation cannot
  explain these numbers: sampling starts after 200 tau of Langevin preparation and
  1000 tau of equilibration (more than 2 tau_chem for B7), and B10 started only
  0.8 +- 1.2 dimers above its mean [observation].
* **NVE against CSVR at T = 1** [measured]. k_d(B_emd) - k_d(A_thermo T = 1) is
  +1.3, +1.7 and +1.0 sigma for B6.5, B7 and B8; for k_a it is -0.4, +0.1 and
  +0.9 sigma. These agree within errors. The small positive k_d offset fits the
  pooled NVE temperature of B6.5 (1.0011), but not that of B7 (0.9974), so it is
  not explained by T alone [observation].

![rates against barrier](figures/christmas2026/eqkin_rates_vs_barrier.png)

*Figure 2.3. k_d and k_a at T = 1 against barrier height with the weighted
exponential fits (solid), their extrapolation (dotted) and the 95 % upper limits for
B20 (open symbols with arrows).*

**Arrhenius activation energies** (A_thermo, homogeneous runs; E_a = -d ln k /
d(1/T); source `results/christmas2026/runs/A_thermo/<member>_Temperature<T>_r*.json`)
[measured]:

| member | E_a(k_d), 4T | E_a(k_a), 4T | E_a(k_a) - E_a(k_d), 4T (fit of ln K_kin) | van 't Hoff dU, 4T | family dU_vH_T1 | (E_a,a - E_a,d) - family dU |
|---|---|---|---|---|---|---|
| B6.5 | 8.66 +- 0.27 | -0.16 +- 0.11 | -8.85 +- 0.29 | -8.81 +- 0.28 | -8.663 | -0.19 +- 0.29 (-0.7 sigma) |
| B7 | 9.34 +- 0.31 | 0.15 +- 0.14 | -8.96 +- 0.36 | -8.92 +- 0.36 | -8.678 | -0.28 +- 0.36 (-0.8 sigma) |
| B8 | 9.58 +- 0.38 | 1.22 +- 0.23 | -8.37 +- 0.34 | -8.27 +- 0.34 | -8.705 | +0.34 +- 0.34 (+1.0 sigma) |

(5T values: E_a(k_d) = 8.39 +- 0.18, 9.15 +- 0.21, 9.63 +- 0.28 and E_a(k_a) = -0.28 +- 0.10,
0.09 +- 0.11, 1.08 +- 0.17; all in the JSON.)

* E_a(k_a) - E_a(k_d) equals dU within errors for all three members. Because
  K_kin = K_bound x N_assoc/N_diss, this is almost the same number as the van 't Hoff
  dU from K_bound, so it is a consistency check of the bookkeeping rather than an
  independent measurement [verified identity + measured].
* Association is nearly non-activated for B6.5 and B7 (|E_a| < 0.2) and weakly
  activated for B8 (1.22 +- 0.23). The dissociation activation energy grows with
  the barrier, from 8.66 to 9.58 [measured]. The growth, +0.91 +- 0.46 for dW from
  6.5 to 8, is consistent with the growth of dW itself (1.5) within 1.3 sigma. No
  conclusion on an entropic part of the barrier can be drawn from this; it would also
  need dW (defined from the pair function w(r)) to be identified as an energy or a
  free energy first [observation].

![Arrhenius](figures/christmas2026/eqkin_arrhenius.png)

*Figure 2.4. Arrhenius plots of k_d (left) and k_a (right) for B6.5, B7, B8; the
lines are fits over T >= 0.95. The points at 1/T = 1.11 are T = 0.9 from the
homogeneous runs only (B6.5: one run).*

### 2d. Chemical relaxation time

**Derivation** [verified identity]. With dn_D/dt = k_a n_M^2 - k_d n_D and molecule
conservation n_M + 2 n_D = n, a small deviation dn_D of the dimer density changes the
monomer density by dn_M = -2 dn_D, so

    d(dn_D)/dt = 2 k_a n_M dn_M - k_d dn_D = -(k_d + 4 k_a n_M) dn_D,
    1/tau_chem = k_d + 4 k_a n_M = k_d (1 + 4 K n_M)        (fixed T, e.g. CSVR).

This is the formula of `docs/CAMPAIGN.md`. In an **NVE** run the heat released by
an association (-dU per dimer) warms the system by dT = -dU dN_D / C_V, which lowers K
(d ln K = dU dT / T^2) and so pushes back. Linearising adds one term:

    1/tau_chem,NVE = k_d (1 + 4 K n_M + N_D dU^2 / (T^2 C_V)).

C_V is the heat capacity at fixed composition. Here it is taken as 2.5 N (rigid linear
rotors, 3 translational + 2 rotational degrees of freedom per molecule), which is an
estimate [hypothesis]. For B7 the extra term is 1.39 against 1 + 4 K n_M = 1.20, so
NVE relaxation should be about 2.2 times faster than isothermal relaxation.

| member | tau_chem isothermal (B_emd k's) | tau_chem NVE (estimate) | measured tau_int(N_D), B_emd (NVE) | tau_chem isothermal (A_thermo T = 1) | measured tau_int(N_D), A_thermo T = 1 (CSVR) |
|---|---|---|---|---|---|
| B6.5 | 310 +- 7 | 145 +- 1 | 485 +- 107 | 320 +- 4 | 920 +- 220 |
| B7 | 511 +- 8 | 237 +- 2 | 1024 +- 212 | 530 +- 7 | 1046 +- 154 |
| B8 | 1385 +- 27 | 628 +- 11 | 1337 +- 191 | 1455 +- 66 | 781 +- 114 |
| B9 | 3608 +- 71 | 1635 +- 23 | 1713 +- 180 | - | - |
| B10 | 9470 +- 400 | 4290 +- 200 | 1971 +- 287 (> T_run/10) | - | - |
| B20 | > 1.9e6 (95 %) | - | - (N_D constant) | - | - |

(Times in tau. The measured tau_int is the mean +- SE over replicas of
`statics.ND_bound.tau`. Source: `results/christmas2026/runs/{B_emd,A_thermo}/*.json`.)

* **tau_chem per member** [measured, from the rate constants]: 310 (B6.5), 511 (B7),
  1385 (B8), 3600 (B9) and 9500 (B10) tau isothermal, and longer than 1.9e6 tau for
  B20. These replace the estimates in `docs/CAMPAIGN.md` (350, 570, 1.6e3, 4.2e3,
  1.2e4, 2.5e8); the measured values are 10-21 % shorter (ratios 0.886, 0.897,
  0.866, 0.859, 0.789).
* **The measured autocorrelation time of N_D is mostly not a usable test**
  [observation]. In B_emd (NVE), tau_int(N_D) is 485 +- 107, 1024 +- 212 and
  1337 +- 191 for B6.5, B7, B8, which is 3.3, 4.3 and 2.1 times the NVE estimate. In
  A_thermo (CSVR, 10000 tau runs) it is 920 +- 220, 1046 +- 154 and 781 +- 114, against
  isothermal 320, 530 and 1455. However, almost all of these values are above the
  T_run/40 flag threshold (500 for B_emd, 250 for A_thermo), and the CSVR values of
  B6.5 and B7 sit at or above T_run/10 = 1000, where the estimate is unreliable
  (Figure 2.5 now marks both sets of thresholds). The CSVR values are also not
  consistent with each other: B8 CSVR (781) is about half of B8 NVE (1337), although
  the NVE relaxation should be the faster one. For B9 and B10 the B_emd tau_int
  approaches T_run/10 = 2000 and says nothing. So the measured tau_int does not give a
  reliable test of the relaxation formulas. Possible causes of the mismatch
  [hypotheses, untested]: (ii) bias and noise of the tau_int estimator at
  T_run / tau_int = 10-40, which is at least as likely as (i) dissociations followed by
  quick re-association of the same pair (geminate recombination beyond the r = 1.0
  hysteresis), which would count as events without relaxing N_D; and (iii) a slow
  coupled mode such as transient clusters (S(k_min) = 1.3-1.8 > 1). Point (i) would
  matter for section 6, because the Brokaw penetration length uses k_d. It can be
  tested on the cluster by fitting an exponential to the autocorrelation of N_D(t)
  (series.bin) of B_emd B6.5 and by counting same-pair re-associations in events.csv.
  (Tested in 2e, 31 December 2026: same-pair re-association is below 0.1 %; the slow relaxation comes from short-lived bonds, and the committed rate is f_long k_d. See 2e and 4.6c.)
* **The variance of N_D supports the NVE heat-coupling term** [measured]. For an
  ideal reacting mixture the equilibrium variance of N_D is N_D / (1 + 4 K n_M) at
  fixed T and N_D / (1 + 4 K n_M + N_D dU^2 / (T^2 C_V)) at fixed energy (the heat of
  reaction damps composition fluctuations, the same term as in tau_chem,NVE). This is a
  static test; it says nothing about the kinetics. Within-run variance (mean +- SE
  over replicas, from `statics.ND_bound` se, tau and T_run):

  | member | B_emd (NVE) measured | NVE prediction | A_thermo T = 1 (CSVR) measured | isothermal prediction |
  |---|---|---|---|---|
  | B6.5 | 18.1 +- 1.8 | 18.2 | 35.2 +- 8.5 | 40.0 |
  | B7 | 24.1 +- 5.3 | 18.2 | 31.5 +- 6.1 | 40.1 |
  | B8 | 18.8 +- 2.8 | 18.4 | 15.6 +- 4.9 | 40.9 |
  | B9 | 13.1 +- 3.4 | 18.4 | - | - |
  | B10 | 5.8 +- 1.6 | 18.2 | - | - |

  (Source: `results/christmas2026/runs/{B_emd,A_thermo}/*.json`; C_V = 2.5 N.) Where the
  run is many relaxation times long (B6.5-B8 NVE, B6.5-B7 CSVR) the measured variance
  agrees with the prediction within 1.4 sigma (0.05-1.4 sigma), and NVE gives about half the
  isothermal variance, as the heat-coupling term predicts. Where T_run / tau_chem is
  small (B8 CSVR about 7, B9 NVE about 12, B10 NVE about 5) the within-run variance is
  biased low and is not a test; B8 CSVR (15.6 +- 4.9 against 40.9) is lower than the
  finite-run bias alone suggests and is left as an open point.

![tau_chem](figures/christmas2026/eqkin_tau_chem.png)

*Figure 2.5. Chemical relaxation time against barrier: isothermal formula (squares),
the NVE estimate (diamonds), and the measured integrated autocorrelation time of N_D
in B_emd (circles) and A_thermo T = 1 (triangles). Grey dotted and dashed lines:
T_run/40 = 500 and T_run/10 = 2000 of the B_emd runs; red dotted and dashed lines:
T_run/40 = 250 and T_run/10 = 1000 of the A_thermo runs. Measured tau_int above the
dashed line of its own group is unreliable.*

### 2e. Why the dimer count relaxes slowly: short-lived bonds (31 December 2026)

Section 2d left open why the measured relaxation of N_D is 2-4 times slower than
the rate constants predict. `tools/composition_relaxation.py` answers it from the
raw `events.csv` and `series.bin` of the B_emd and A_thermo (T = 1) runs
(`results/christmas2026/composition/`).

**Most counted bonds live less than a time unit** [measured]. The median bond
lifetime is 0.5-0.6 time units for every member, while the mean is 350-2400. For
B7, 62 % of the dissociations end a bond that lived less than 1 time unit and 79 %
one that lived less than 20; a single exponential with the counted k_d would give
0.2 % and 3 %. Beyond about 10 time units the fraction stays flat: f_long(w), the
fraction of bonds living at least w, is 0.197, 0.208, 0.226, 0.255 and 0.251 at
w = 20 for B6.5-B10 (0.216-0.193 for B7 between w = 10 and 200). These short
bonds are pairs that cross into the bound state and straight out again
(recrossing, or a collision complex that is not stabilised) [hypothesis on the
mechanism; the lifetimes are measured]. Each counts as one association and one
dissociation, but changes N_D only for a moment.

**Re-binding of the same pair plays no role** [measured]: at most 0.1 % of
dissociations are followed by the same pair binding again within 200 time units.

**The long-lived bonds are one exponential population** [measured, B6.5-B8]. A fit
f_c exp(-k_c t) to the lifetime survival for t >= 20 gives k_c / (f_c k_d) = 1.06
(B6.5), 1.10 (B7) and 1.36 (B8), close to the value 1 that a single population
requires. For B9 (2.2) and B10 (4.2) the long tail is cut by the run length
(bonds still alive at the end are not in the list), so the fit is biased.

**The committed rate predicts the relaxation** [measured]. On time scales longer
than w the composition relaxes with k_d,eff = f_long k_d (and k_a,eff = f_long k_a,
K unchanged), so tau_eff = tau / f_long. The measured tau is the exponential fit
to the N_D autocorrelation pooled over the replicas; the bands are the 16-84 %
range of the same fit on simulated series with the predicted tau and the same run
length (`acf_bias.txt`; long relaxations are measured too short in these runs):

| member | ensemble | measured tau (fit) | counted k_d: tau, fit band | committed k_d (w = 20): tau, fit band |
|---|---|---|---|---|
| B6.5 | NVE | about 900 (from C(300), C(1000); the fit is unreliable, A = 0.49) | 144; 126-167 | 731; 550-1035 |
| B7 | NVE | 1507 ± 590 | 237; 205-291 | 1141; 817-1868 |
| B8 | NVE | 2095 ± 480 | 631; 488-891 | 2786; 1616-3464 |
| B9 | NVE | 4992 ± 1800 | 1642; 1140-2335 | 6447; 3595-8354 |
| B10 | NVE | 11360 ± 4200 | 4343; 2542-5518 | 17283; 8047-21386 |
| B6.5 | CSVR | 1113 ± 400 | 320; 242-422 | 1564; 876-1991 |
| B7 | CSVR | 1634 ± 590 | 530; 374-875 | 2446; 1287-3308 |
| B8 | CSVR | 1948 ± 340 | 1455; 819-1976 | 6324; 2808-8493 |

(Errors: jackknife over the replicas. NVE: 7 runs of 20000; CSVR: 6 of 10000.)

Seven of the eight measured values lie inside the band of the committed rate.
With the counted rate the same seven lie far outside their band, by factors of
2.6-6.4. The eighth, B8 CSVR, lies at the upper edge of the counted band and below
the committed one; its runs are only 1.6 committed relaxation times long, so the
fitted value is strongly biased and does not discriminate.

**Consequences.**
* The rate constants of 2c count every crossing. They are correct as crossing
  rates and their ratio still gives K, but the rate that relaxes the composition
  is about 5 times smaller: k_d,eff = 0.20-0.25 k_d.
* The bulk viscosity (3e) needed a composition relaxation time of 4.42
  (3.84-5.02) times tau_NVE. The committed rate predicts 1 / f_long = 3.9-5.1
  (mean 4.4) [measured, agreement within the fit range].
* The Brokaw penetration length uses the relaxing rate, so it grows by
  1/sqrt(f_long), about 2.2. With it the HEX results agree with the finite-rate
  theory (section 4.6c).
* Points (ii) and (iii) of 2d are not needed to explain the data.

### Summary of section 2

* [measured] At T = 1, rho = 0.02 the equilibrium constant does not depend on the
  barrier: K = 2.852 +- 0.028 over B6.5-B10, chi-square 7.4 / 4 (p = 0.12). It is
  5.8 sigma above the dilute 2.692 and 1.8 sigma below the calibrated finite-density
  value 2.901 (CSVR mean 2.923 +- 0.042, 0.5 sigma from it). x_D = 0.048-0.051. The
  replica scatter of the NVE K follows the conserved energy of each replica, not its
  temperature [observation].
* [measured] van 't Hoff over T = 0.95-1.1 (mean of B6.5, B7, B8): dU = -8.68 +- 0.19
  against the family dU -8.68 (0.04 sigma); dH = -9.68 +- 0.19 against the family
  dH_vH_T1 -9.68.
* [measured] ln k_d falls with slope -0.982 +- 0.010 per unit barrier (pilot:
  -0.98 +- 0.03; 1.8 sigma from -1), and ln k_a with slope -0.963 +- 0.008 (4.8 sigma
  from -1). B20 has k_d < 4.4e-7 (95 %); the extrapolation gives 4.7e-9.
* [verified identity] The detailed-balance ratio K_kin / K_bound equals
  N_assoc / N_diss by construction. It is 1 within 0.3 % for B6.5-B9 and 0.97 for B10;
  the net changes of N_D are within 2 sigma of stationary fluctuations.
* [measured] E_a(k_d) = 8.7-9.6 and E_a(k_a) = -0.2 to 1.2. Their difference equals dU
  within 1 sigma.
* [measured / hypothesis] tau_chem = 1/(k_d + 4 k_a n_M) = 310, 511, 1385, 3600 and
  9500 tau (B6.5-B10). The measured N_D autocorrelation times are mostly beyond the
  reliability limits of the estimator and do not test this (open issue); the
  within-run variance of N_D does support the NVE heat-coupling term.
* [measured] Half of the A_thermo runs at T = 0.9 condense. They are excluded here,
  and the pooled T = 0.9 files must not be used.
