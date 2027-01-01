# Results of the `christmas2026` campaign

Thijs Vlugt's patchy dimerising fluid (2A <-> A2) at T = 1, rho = 0.02,
with a family of potentials that keeps the equilibrium constant fixed and
changes only the reaction barrier (B6.5 ... B10; B20 is chemically frozen).
256 runs on DelftBlue, all finished; 443 core-hours of run time. Every number
below is computed by the scripts in `tools/report/` from
`results/christmas2026/` (the analysis archive of the cluster runs) and is
stored with its error and source in `results/christmas2026_report/*.json`.
Errors are one standard error (jackknife over replicas unless stated).
Tags: **[measured]**, **[verified identity]**, **[observation]** (pattern,
not yet established), **[hypothesis]** (explanation not yet tested).

## Answers to the research questions

**1. The barrier family does what it was built for.**
Changing the barrier from 6.5 to 10 (a factor 30 in the dissociation rate)
leaves the equilibrium and the ordinary transport unchanged within errors:
K = 2.852 ± 0.028 (chi² 7.4/4 over B6.5–B10), frozen conductivity
lambda_0 = 0.568 ± 0.007, shear viscosity eta = 0.1194 ± 0.0012, mutual
diffusion D_12 = 5.45 ± 0.06, self-diffusion D_self = 8.481 ± 0.012, each
consistent with a constant over the barrier [measured]. The van 't Hoff
energy from K(T) at rho = 0.02, dU = −8.68 ± 0.19, equals the dilute family
value −8.68 [measured]. So the family varies the kinetics at fixed
equilibrium, as intended.

**2. The kinetics scale as designed.** ln k_d falls by 0.982 ± 0.010 per unit
barrier and ln k_a by 0.963 ± 0.008 [measured]. Detailed balance
K_kin = K is an identity of the estimators, not an independent test
[verified identity]; the event counts are consistent with stationary runs. The
chemical relaxation time tau_chem runs from 310 (B6.5) to 9500 (B10) time
units. B20 had no dissociation at all (k_d < 4.4e-7, 95 %) [measured].

**3. Green–Kubo conductivity and Butler–Brokaw.** The reactive part of the
conductivity in Green–Kubo, lambda_R = lambda_eq − lambda_0 ≈ 0.44–0.48,
is the same for all reacting members (p = 0.34) and is 5 % above the
Butler–Brokaw value: h_ED/(dH/2) = 1.052 ± 0.022 with the measured dH
(2.4 sigma) [observation]. In an infinite homogeneous Green–Kubo system the
reaction rate does not enter lambda_eq at all, so this is a test of the
Butler–Brokaw thermodynamics, not of the kinetics; the kinetics only show
in a finite box (HEX).

**4. Bulk viscosity depends strongly on the reaction rate.** The long-window
bulk viscosity zeta_full is 0.030 ± 0.002 for frozen B20 but 0.7–2.4 for the
reacting members [measured], from the slow relaxation of the composition
after a compression. Its size fits a composition relaxation time of 4.4
(3.8–5.0) times the NVE estimate from the counted rates [measured, model-dependent];
point 5 explains why. The window-free chemical part would reach 1.4 ± 0.3 (B6.5)
to 43 ± 9 (B10), beyond what the 20 000-time-unit runs can integrate.

**5. Most counted bonds are short-lived, and the composition relaxes about
5 times more slowly than the counted rates imply** (§2e). The median bond
lifetime is 0.5 time units for every member; about 80 % of the counted
dissociations end a bond that lived less than 20 time units, far more than a
single exponential allows [measured]. These bonds count as reactions but
hardly change the composition. Re-binding of the same pair is negligible
(≤ 0.1 %). The long-lived bonds (fraction f_long = 0.20–0.25) form one
exponential population, and the relaxation time they predict, tau / f_long,
matches the measured relaxation of the dimer count for every member that
the runs can resolve [measured]. The same factor 1/f_long = 3.9–5.1 explains
the bulk viscosity of point 4 [measured].

**6. HEX (finite box) against the Brokaw finite-rate theory.** The frozen
control behaves as expected: B20 gives 0.550 ± 0.026 in every box, equal to
its Green–Kubo lambda_0 (z = −0.6) [measured]. The reacting members rise with
box length (B7: +0.22 ± 0.07 from Lz = 120 to 480). With the counted
dissociation rate the theory overpredicts every reacting box (chi2 = 33 for
10 points). **With the committed rate f_long k_d of point 5 the theory agrees**
(chi2 = 7.6 for the conductivity gain over B20, 10.7 for the composition
difference; §4.6c) [measured]. B7 at Lz = 480: gain 0.10 ± 0.09 against
0.14 predicted. In the longest box, Lz = 960, the B7 run needed 12 000 time
units to become steady (§4.6b); the whole run gains 0.30 ± 0.14 against 0.30
predicted, its steady second half 0.13 ± 0.04 (z = −3.6, or −1.8 with a cautious
error), while its composition difference agrees in both cases [measured, one run].
**Follow-up runs (January 2027, §4.6d)** [measured]: over the four cells
they cover (B7 and B6.5 at Lz = 480 and 960), the composition difference
fits the committed rate (chi2 = 4.5 for 4 values, against 25.8 for the
counted rate), and B7 at 480, now from four runs, gains 0.134 ± 0.045
against 0.142 predicted. At Lz = 960 the two B7 runs disagree by 2.9 sigma
(gains 0.15 and 0.56), so there the per-run errors are too small and the
conductivity cannot tell the two rates apart; the earlier shortfall of B7
at 960 is not confirmed. B6.5 at 480 gains more than the committed
prediction (z = +1.9, two runs). The short boxes read low for all members,
so only the differences to B20 in the same box are a fair test.

## What is not settled and what it needs

* **B7 at Lz = 960 was not steady in its first half.** The diagnostic
  (§4.6b) shows a transient that ended near t = 12 000 and a steady second
  half, which is now used. Its error is uncertain by a factor of about 2.
  The other failed analysis (B6.5 at Lz = 240) is an ordinary run.
* **What the short-lived bonds are** (recrossings of the dividing surface or
  collision complexes that are not stabilised) is not yet shown; only their
  lifetimes are measured. The dimer definition counts them; a committor or
  stable-states definition would not.
* **HEX conductivity at Lz = 960** fluctuates between runs by more than the
  per-run errors (two B7 runs 2.9 sigma apart; the 68 000-unit run drifts
  between segments). A converged 960 value needs several independent runs
  and errors from their scatter [observation]. B6.5 at Lz = 480 (gain
  above the committed prediction, z = +1.9, two runs) is open.
* A_thermo at T = 0.9 condensed (S(k_min) grew to about 200): those runs are
  excluded from the van 't Hoff and Arrhenius fits [observation].

The four sections that follow give every table, figure, check and open issue.
