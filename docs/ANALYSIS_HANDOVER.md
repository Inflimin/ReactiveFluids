# Handover: analysis of the `christmas2026` campaign

This file briefs a new Claude session (or a person) that takes over the
analysis of the DelftBlue campaign `christmas2026`. It assumes nothing from
earlier conversations. Read `README.md`, `docs/CAMPAIGN.md` (section
"Campaign `christmas2026`", especially the table under "Groups") and
`docs/PILOT_RESULTS.md` first.

## 1. The research question

The model is Thijs Vlugt's patchy-particle fluid with reversible
dimerisation 2A <-> A2 (his document and Fortran code of 15 December 2026;
our Rust MD engine `rfmd`, validated against his Fortran pair energies and
his MC). A family of potentials B6.5, B7, B8, B9, B10, B11, B13 and B20
(`data/family_geometry.json`) keeps the equilibrium constant K(T = 1)
fixed (2.6917, dilute) and changes only the reaction barrier, so it varies
the **reaction kinetics at fixed equilibrium**. B7 is Thijs's own parameter
set; B20 reacts so slowly that it is chemically frozen and serves as the
frozen control.

The question: how do reaction equilibrium and reaction rate separately
affect transport, above all the thermal conductivity:

* frozen conductivity `lambda_0` (no reaction contribution),
* equilibrium conductivity `lambda_eq` (local chemical equilibrium),
* their difference `lambda_R`, compared with the Butler-Brokaw prediction
  `lambda_R(BB) = (dH/2)^2 L_DD / T^2`,
* the finite-rate conductivity in heat-exchange NEMD (HEX) boxes of length
  Lz = 120 ... 960, compared with the Brokaw (1961) finite-rate theory
  (`tools/brokaw.py`), which needs `lambda_0`, `lambda_R`, `D_12`, `k_d`
  and the composition from the equilibrium runs,

plus shear and bulk viscosity, self and mutual diffusion (`D_12`), and the
association/dissociation rates against barrier height.

Units: reduced LJ units (sigma = epsilon = m = k_B = 1), T = 1 unless the
group varies it, primary density rho = 0.02 (molecules of species A per
sigma^3, counting a dimer as two).

## 2. The data

All 256 runs finished on DelftBlue (`done 256 ... FAILED 0`).
`hpc/analyse_campaign.sh` produced a compact archive (632 KB, no
trajectories) on the cluster:

    /scratch/yizewu/xmas/analysis.tar.gz        (login.delftblue.tudelft.nl, user yizewu)

The raw runs stay on the cluster in `/scratch/yizewu/xmas/<group>/<run>/out`
(series.bin, correlators, profiles, ...). Copy the archive with `scp`; the
user types the DelftBlue password themselves (never type, store or ask for
it in chat).

Layout of the archive (`analysis/`):

| path | content |
|---|---|
| `runs/<group>/<run>.json`, `.txt` | `tools/analyse.py --json` of each run (statics, kinetics, Green-Kubo, Einstein-Helfand, S(k)), and its printed output |
| `pooled/<group>/<group>__<member>[__<grid>].{json,csv}` | `tools/aggregate.py`: replicas pooled, jackknife standard errors |
| `hex/<group>/<run>.json`, `.txt` | `tools/hex.py --json` of each HEX run |
| `inputs/`, `summaries/` | `input.json` and `summary.json` of every run |
| `campaign.json`, `status.csv`, `packing.json` | campaign definition (git commit, family hash), final status |
| `logs/errors.txt` | two failures, see below |

**Two known failures** (`logs/errors.txt`): `hex.py` failed on
`C_hex240/B6.5_r0` and `C_hex960/B7_r0`. The error text is the end of
`hex/C_hex240/B6.5_r0.txt` and `hex/C_hex960/B7_r0.txt`. Find the cause in
`tools/hex.py` (probably `--skip auto` not finding a stationary interval, or
an edge case of the longest box); fix it in the tool if it is a bug (with a
test in `tools/test_hex.py`), and rerun those two runs on the cluster (the
user runs the command, see section 4). Do not drop them silently.

## 3. What to produce

A results report `docs/RESULTS_christmas2026.md` plus figures under
`docs/figures/christmas2026/` (PNG, matplotlib), committed on a new branch
`analysis/christmas2026` (not on `main`; the user merges). Every number gets
an error bar and its source file. Sections, in this order:

1. **Run health**: energy drift, max momentum, temperature, composition
   relaxation (compare the default analysis with `--skip 2000` on a sample,
   docs/CAMPAIGN.md "Analysis"), S(k_min) as a homogeneity check
   (S >> 1 or growing in time flags clustering), measured speed
   (`us_per_molecule_step_production` in the summaries).
2. **Equilibrium** (`A_thermo`, `B_emd`): K and dimer fraction against the
   finite-density prediction (`data/finite_density_K.json`) and against
   barrier (fixed-K check), van 't Hoff Delta H from K(T) for B6.5/B7/B8,
   compared with the family's `dH_vH_T1`.
3. **Kinetics**: k_d and k_a against barrier (expected ln k_d slope about
   -1 per unit barrier, PILOT_RESULTS §5), detailed balance k_a/k_d = K,
   Arrhenius activation energies from A_thermo, chemical relaxation time.
4. **Transport at T = 1, rho = 0.02** (`B_emd`): lambda_0, lambda_eq,
   lambda_R and lambda_R(BB) per member, eta, bulk viscosity zeta, D_12,
   self-diffusion; Green-Kubo against Einstein-Helfand where both exist;
   plots against barrier. The key test: lambda_0 and eta should not depend
   on the barrier (same equilibrium, same collisions), lambda_R should
   equal lambda_R(BB) for every member that is in local equilibrium on the
   Green-Kubo time scale, and should fall away for the slow members (B20 is
   frozen: lambda_R about 0 in Green-Kubo at finite window).
   Watch the circularity: lambda_R and lambda_R(BB) both come from the same
   Onsager coefficients; dH must be the independent thermodynamic value
   (`--dH auto` = family `dH_vH_T1`), never fitted from L_ED/L_DD.
5. **Size and density** (`B_emd_size256`, `B_emd_size`, `B_emd_density`):
   finite-size trend N = 256, 1024, 4096; density trend 0.01, 0.02, 0.03
   (ideal-gas assumption of Butler-Brokaw).
6. **HEX** (`C_*`): lambda(Lz) per member (interior fit and end-to-end, as
   `hex.py` reports them), linear response (`C_hex240_flux2` against
   `C_hex240`), then the Brokaw finite-rate curve from `tools/brokaw.py`
   with inputs from the pooled `B_emd` result of the same member, plotted
   against the HEX points. B20 should show no Lz dependence; the reactive
   members should rise from near lambda_0 towards lambda_eq as Lz grows past
   the penetration length sqrt(D_12 tau_chem).
7. **Integrator and timestep checks** (`V_rotor` vs `V_rattle` at
   rho = 0.03, `V_dt` vs `B_emd` B7): agreement within errors or not.
8. **Open issues** and what the data cannot answer, stated plainly
   (for example a quantity whose error is too large, a failed run, the HEX
   temperature offset of 1-3% seen in the pilot, PILOT_RESULTS §6).

Classify each statement: verified numerical identity, measured result with
error, preliminary observation, or hypothesis.

## 4. Rules

* Never report a number that was not computed from the data; never claim a
  check passed unless it was run. Quote errors as computed by the tools.
* Do not change the physical model, `data/family_*.json`, the potential
  code, or the campaign inputs. Tool fixes (analysis code) are fine, each
  with a test, in separate commits.
* The DelftBlue login needs the user's password: give the user the exact
  command and let them run it. Heavy work on the cluster goes through
  Slurm, never on the login node. A job needs
  `--account=education-eemcs-courses-tw3740tu --partition=compute-p1
  --ntasks=1 --mem-per-cpu=2G` and the modules
  `module load 2026 cpu python py-numpy` loaded before submitting. Use
  absolute paths (`/scratch/yizewu/ReactiveFluids/...`).
* To rerun hex.py on the two failed runs after a fix (on the cluster,
  after `cd /scratch/yizewu/ReactiveFluids && git pull` of the branch with
  the fix):

      python3 tools/hex.py /scratch/yizewu/xmas/C_hex240/B6.5_r0/out --json /scratch/yizewu/xmas/analysis/hex/C_hex240/B6.5_r0.json
      python3 tools/hex.py /scratch/yizewu/xmas/C_hex960/B7_r0/out --json /scratch/yizewu/xmas/analysis/hex/C_hex960/B7_r0.json

  (seconds each; fine on the login node after `module load 2026 cpu python py-numpy`).
* Explain results at the level of a third-year engineering student.
* Commit messages end with the session's attribution lines; no pull
  request unless the user asks.
