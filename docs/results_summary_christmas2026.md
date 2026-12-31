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
after a compression. Its size fits a composition relaxation time of about
2 times the isothermal tau_chem (3–4.4 times the NVE estimate) [hypothesis,
model-dependent]; the window-free chemical part would reach 1.4 ± 0.3 (B6.5)
to 43 ± 9 (B10), beyond what the 20 000-time-unit runs can integrate.

**5. HEX (finite box) against the Brokaw finite-rate theory.** The frozen
control behaves as expected: B20 gives 0.550 ± 0.026 in every box, equal to
its Green–Kubo lambda_0 (z = −0.6) [measured]. The reacting members rise with
box length (B7: +0.22 ± 0.07 from Lz = 120 to 480), but **less than the
Brokaw theory predicts**: the gain of B7 over B20 at Lz = 480 is
0.10 ± 0.09 against 0.32 predicted (z = −2.4), and B6.5 at Lz = 240 gains
0.04 ± 0.07 against 0.23 (z = −2.6) [measured]. In the longest box,
Lz = 960, the B7 run needed 12 000 time units to become steady (§4.6b); over
its steady second half it gains +0.13 ± 0.04 over B20 against +0.41
predicted (z = −5.7, or −2.9 with a cautious error), **while its dimer excess
on the cold side, 0.034 ± 0.011, matches the theory's 0.039** (z = −0.5)
[measured, one run]: the chemistry happens, but carries less heat than the
theory predicts [observation]. Part of
the gap may come from an effective dissociation rate 1.5–2 times slower than the event count
(re-binding) [hypothesis]; the short boxes also read low for all members,
so only the differences to B20 in the same box are a fair test.

## What is not settled and what it needs

* **B7 at Lz = 960 was not steady in its first half.** The diagnostic
  (§4.6b) shows a transient that ended near t = 12 000 and a steady second
  half, which is now used. Its error is uncertain by a factor of about 2.
  The other failed analysis (B6.5 at Lz = 240) is an ordinary run.
* **Why the composition relaxes more slowly than the event rate suggests**
  (re-binding, non-exponential relaxation, or estimator bias) decides both
  the bulk-viscosity and the HEX discrepancy. It needs a short analysis of
  the raw `series.bin` and `events.csv` files on the cluster, not new runs.
* **More simulation would help the HEX comparison only**: the HEX error bars
  (0.05–0.09 on increments of 0.1–0.3) and the short-box bias limit the test
  of the finite-rate theory. A second replica of C_hex960/B7
  (with a longer equilibration) and of C_hex480/B7, and new B6.5 runs at
  Lz = 480 and 960, would be the most informative [hypothesis].
* A_thermo at T = 0.9 condensed (S(k_min) grew to about 200): those runs are
  excluded from the van 't Hoff and Arrhenius fits [observation].

The four sections that follow give every table, figure, check and open issue.
