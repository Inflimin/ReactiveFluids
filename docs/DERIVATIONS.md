# Model, equations of motion and observables

Reduced units throughout: LJ `sigma_0 = epsilon_0 = 1`, molecule mass `M = 1`,
`k_B = 1`, time `tau = sigma_0 (M / epsilon_0)^(1/2)`.

## 1. Pair potential (Vlugt, "patchy new version", 15-12-2026)

Molecule `i` carries one interaction site `s_i` and a unit patch vector `n_i`.
For the pair `ij` let `d = s_j - s_i` (minimum image), `r = |d|`,
`c_i = n_i . d / r`, `c_j = -n_j . d / r`. Then

```
u_ij = U0(r) + g(c_i) g(c_j) [Ub(r) - U0(r)]
```

* `U0`: LJ(1, 1) truncated at `r_c = 2.5` and shifted to zero there. The force
  jumps by `|U0'(r_c)| = 0.039` at `r_c` (as in Thijs's MC; see §5).
* `Ub`: the bonding double well, `C^2` everywhere:
  * `r <= r_b = 2^(1/6) sigma_b`: LJ(`sigma_b`, `epsilon_b`), minimum `-epsilon_b` at `r_b`;
  * `r_b < r <= r_h`: `-epsilon_b + (u_h + epsilon_b) f(x; alpha_1)`, `x = (r - r_b)/(r_h - r_b)`;
  * `r_h < r < r0 = 2^(1/6)`: `U0(r0) + (u_h - U0(r0)) f(z; alpha_2)`, `z = (r0 - r)/(r0 - r_h)`;
  * `r >= r0`: `U0`, so the patch term vanishes beyond `r0`.

  The outer branch ends at the minimum of the *shifted* LJ,
  `U0(r0) = -1 - e_shift` with `e_shift = 4 (r_c^-12 - r_c^-6)` (the LJ
  energy at the cut-off), so `Ub` joins `U0` continuously at `r0`. At
  `r_c = 2.5`: `e_shift = -0.0163169`, `U0(r0) = -0.98368` (`src/potential.rs`,
  `u0_min`; `tools/patchy.py`, `Params.u0_min`). Check:
  `python3 -I -c "import sys; sys.path.insert(0, 'tools'); import patchy as P, numpy as np; p = P.Params(); r0 = 2**(1/6); print(p.e_shift, P.u0(np.array(r0), p), P.ub(np.array(r0 - 1e-9), p))"`
  (from the repository root)
  prints `-0.016316891136 -0.983683108864 -0.983683108864`.

  `f(x; alpha) = S(x) + (alpha/2) x^2 (1 - x)^3` with the smoothstep
  `S(x) = 10x^3 - 15x^4 + 6x^5`; `alpha_1`, `alpha_2` make the curvature continuous at
  `r_b` and `r0`. The barrier top is `u_h` at `r_h`, where `Ub' = Ub'' = 0`.
* `g(c) = S((c - cos theta_c) / (cos(theta_max - dtheta) - cos theta_c))` clamped to
  `[0, 1]`, `theta_c = theta_max + dtheta`: 1 inside the cone of half-angle `theta_max - dtheta`,
  0 outside `theta_max + dtheta`. With `theta_c <= 30 deg` three molecules cannot be
  mutually bonded (no trimers, Thijs's geometric argument).

`src/potential.rs` implements this; `tests/pair_reference.rs` checks energies against
Thijs's Fortran (`reference/thijs_fortran/`, compiled unchanged) and an
independent Python implementation, and the gradients against complex-step
derivatives, all to `1e-11` relative.

### Gradients

With `G(r) = Ub - U0`, `gg = g(c_i) g(c_j)`:

```
du/dd    = [U0' + gg G'] d/r + G [g'(c_i) g(c_j) dc_i/dd + g(c_i) g'(c_j) dc_j/dd]
dc_i/dd  = (n_i - c_i d/r) / r,      dc_j/dd = -(n_j + c_j d/r) / r
du/dn_i  = G g'(c_i) g(c_j) d/r,     du/dn_j = -G g(c_i) g'(c_j) d/r
```

The force on site `i` is `F_ij = +du/dd` (since `d = s_j - s_i`), on `j` it is
`-F_ij`. Only the components of `du/dn` perpendicular to `n` act.

## 2. Molecules and integrators

A molecule is a rigid linear rotor: centre of mass `X`, velocity `V`, axis
`u = n`, angular velocity `w` (`w . u = 0`), moment of inertia `I`. The site is
`s = X - a u`. Vlugt's dumbbell (two atoms of mass `1/2` a distance `l` apart,
the site atom at `s`, a non-interacting tip at `s + l u`) is the same rigid body
with `a = l/2` and `I = l^2/4 = a^2`. The default `a = 0.5`, `I = 0.25`
corresponds to `l = 1`.

Forces and torques on the molecule (about the centre of mass):

```
F   = sum_j F_ij
tau = (s - X) x F - u x dU/du = -u x (dU/du + a F)
```

Three integrators move the same equations (`src/engine.rs`):

| integrator | variables | update | constraint |
|---|---|---|---|
| `Rotor` | `X, V, u, w` | velocity Verlet; free rotation of `u` about `w` by `|w| dt` (Rodrigues) | `|u| = 1`, `w . u = 0` exact |
| `Rattle` | two atoms | velocity Verlet + RATTLE | bond length, closed form (one bond) |
| `Lincs` | two atoms | velocity Verlet + LINCS (Hess 1997), `k` correction iterations | bond length, iterative |

Atom forces of the dumbbell: `f_1 = F + (1 - n n) (dU/dn) / l`,
`f_2 = -(1 - n n)(dU/dn) / l`; their sum is `F` and their torque about the
centre of mass is `tau`. The rotor and the dumbbell are different splittings of
one Hamiltonian; `tests/integrators.rs` checks that their trajectories differ
by `O(dt^2)`, that energy errors are `O(dt^2)`, momentum is conserved and the
constraints hold.

**Preparation**: Langevin BAOAB on the rotor (friction 1), then the kinetic
energy is set to its canonical mean `(5N - 3) T / 2`.
**Production**: NVE, or CSVR (Bussi 2007) for isothermal runs. In NVE the
total energy is restored exactly every `RestoreEvery` time units by a uniform
velocity scaling (factor `1 + O(1e-5)` at the production timestep).

## 3. Instantaneous observables (`Engine::observables`)

Per-molecule energy `e_i = M V_i^2/2 + I w_i^2/2 + phi_i`, `phi_i = 1/2 sum_j u_ij`.
With `D_ij = X_i - X_j` (centres of mass):

```
M_i = 1/2 sum_j D_ij (x) F_ij               (force tensor)
R_i = 1/2 sum_j D_ij (x) tau^p_ij,  tau^p_ij = -n_i x du_ij/dn_i
P V = sum_i M V_i (x) V_i + sum_i M_i       (molecular pressure tensor)
J   = sum_i [ e_i V_i + M_i sdot_i + R_i w_i ],   sdot_i = V_i + w_i x (s_i - X_i)
```

`J` follows from `J = d/dt sum_i e_i X_i` with
`du_ij/dt = -F_ij . sdot_i + F_ij . sdot_j - tau^p_ij . w_i - tau^p_ji . w_j`.
Expanding `M_i sdot_i + R_i w_i = 1/2 sum_j D_ij (F_ij . V_i + tau_ij . w_i)` with
`tau_ij` the full torque of `j` on `i` about `X_i` shows it is the standard
rigid-molecule heat current. `tests/integrators.rs` checks
`J = dG/dt` numerically on an isolated cluster (no periodic images) and the
virial `P V` against the volume derivative.

The pressure tensor is not symmetric (torques); the correlators store the
symmetric off-diagonal part (shear viscosity), the normal-stress differences
(also shear viscosity, isotropic average), the trace (bulk viscosity) and the
antisymmetric part (rotational viscosity).

## 4. Chemistry

Three dimer definitions are tracked (`src/kinetics.rs`):

* **geometric**: centre distance `r < 0.8`, the definition of Thijs's MC and of
  `K` in the barrier family (`data/family_*.json`);
* **core**: `r < 0.7` and `g_i g_j > 0`;
* **bound** (committed): enters through the core with radial energy
  `mu v_r^2/2 + u_ij < u_h` (below the barrier top), leaves when `r > 1.0`
  (hysteresis removes barrier recrossings from the event list).

Each molecule has at most one partner (geometrically guaranteed for
`theta_c <= 30 deg`; violations are counted as `conflicts`).

`K = N_D V / N_M^2` (number-density units). The dilute limit is
`K = 1/2 int_{r<0.8} 4 pi r^2 <exp(-u/T)>_orientations dr` (`tools/patchy.py`).

## 5. Transport (equilibrium MD, NVE)

Green-Kubo with `beta = 1/T`:

```
eta   = beta / V  int <(PV)_xy(0) (PV)_xy(t)> dt
zeta  = beta / V  int <d(PV)(0) d(PV)(t)> dt,    PV = tr(P V)/3
L_XY  = 1 / (3V)  int <X(0) . Y(t)> dt,          X, Y in {J, J_D}
```

`J_D = sum_{i bound} V_i` is the mass flux of molecules in dimers; with zero
total momentum the monomer flux is `-J_D`. Einstein-Helfand forms use the time
integrals of the same fluxes stored in `series.bin`.

### Estimators (`tools/analyse.py`)

All averages run over the analysed interval `t >= skip` (`--skip`, on the
output clock, which starts at 0 when the sampling starts). The Green-Kubo
correlators are cumulative from the start of the sampling: with
`correlators_segments.*` the analysed correlator is the last snapshot minus
the first snapshot at or after `skip`; without them GK and the MSD include
the whole run and a warning says so. `T` in every formula is the measured
kinetic temperature of the interval, `2 (K_tr + K_rot) / (5N - 3)`, not the
input temperature (in NVE each dimer formed releases about `|Delta U| ~ 9.7`).

* **Plateau window.** For each of the correlations of `J`, `J_D` and the
  shear stress the decay time is the integral-weighted time
  `tau_c = int t C dt / int C dt`, read at the first lag `t >= 1` with
  `t >= 5 tau_c(t)`. For `C ~ exp(-t/tau)` it equals `int C/C(0) = tau`;
  unlike `int C/C(0)` it is not fooled by the collisional part of the
  heat-flux and stress correlations, which falls to ~20 % of `C(0)` within
  0.01 and carries little of the integral. With `tau = max tau_c`, the
  window is `t1 = 5 tau`, `t2 = 3 t1`, and the plateau is the time average
  of the running integral over `[t1, t2]`. For an exponential the
  truncation bias is `-(e^-5 - e^-15)/10 = -0.07 %`; the former fixed
  window `(5, 20)` averaged over the grid points (including the rise) is
  ~30 % low for `tau = 6-10` (measured in `tools/test_analyse.py`).
  `--window T1 T2` overrides.
* **Einstein-Helfand.** With `dI(l) = I(t + l) - I(t)` over all origins
  `t`, `G(l) = <dA(l) . dB(l)>/components` grows as
  `2 L_AB (l - tau_AB) + ...`; the estimate is half the slope
  `[G(t2) - G(t1)] / [2 (t2 - t1)]`, free of the `-tau/t` bias of
  `G(t)/(2t)` at a single lag. `eta` uses the symmetric off-diagonal
  integrals `(I_ab + I_ba)/2` and the normal differences `(I_aa - I_bb)/2`
  (the GK channels), `zeta` the trace about its mean (see bulk viscosity),
  `L_ED` the cross product `<dI_J . dI_JD>`; the same with the geometric
  dimer flux (`IJG`, `r < 0.8`) gives `lambda_0_geom`, `lambda_R_geom`.
* **Errors.** Statics: `max(SE of 20 blocks, sqrt(2 tau_int var / T_run))`,
  where `tau_int` (Sokal window) is corrected self-consistently for the
  bias of the autocovariance about the sample mean (`rho -> (rho + b)/(1 +
  b)`, `b = 2 tau_int/n`); values with `tau_int > T_run/40` are flagged.
  `K` takes the larger of the block error of the ratio and the propagated
  error of `<N_D>`. A warning flags first- and last-quarter means of
  `N_D(bound)` differing by more than 3 SE (SE from the second half).
  Transport: jackknife over the correlator segments when they exist, else
  over 10 time blocks of the EH origins (the GK value then borrows the
  relative EH error, and its label says so); every error carries its
  source.
* **Bulk viscosity.** rfmd correlates the raw `PV = tr(PV)/3`, whose mean
  is ~8 times its standard deviation (pilot B7, `rho = 0.03`).
  Subtracting the squared sample
  mean from that correlation biases `C(t)` by `-Var(<PV>) = -2 tau_P var /
  T_run` at every lag, and the products at lag `t` average over origins
  whose mean differs from the global one by `O(sqrt(tau_P var t)/T_run)`,
  an error multiplied by `2 <PV>`. Integrated to `T_run/10` this is
  noise many times the value (`tools/test_analyse.py`: +19000 % for a
  mean of 29 standard deviations). Both `zeta`s therefore come from
  Einstein-Helfand on the trace: `dI - <PV> l` removes the mean exactly,
  and `G(l)` is divided by `1 - l/T`, because the increments of a
  diffusing integral about its sample mean have `<[dI - <PV> l]^2> = 2 D
  l (1 - l/T)` (a Brownian bridge; the residual bias is `O(tau/T)`).
  `zeta_short` (alias `zeta`) is the slope over the main window `[t1,
  t2]`. In a reacting mixture the pressure also relaxes through the
  composition, on `tau_chem ~ tau_int(N_D)` (printed); `zeta_full` is the
  slope over `l1 = max(t2, 3 tau_int(N_D))`, `l2 = 3 l1`, which misses
  `(e^-3 - e^-9)/6 = 0.8 %` of an exponential chemical part. When `l2`
  would exceed `T_run/10` it is capped there (`l1 = l2/3`), and the
  missed fraction (assuming an exponential) is reported and warned about
  above 5 %. The chemical part is `zeta_full - zeta_short`; with
  `tau_chem ~ 370` and `T_run = 2e4` a single run resolves it only
  coarsely (`tools/test_analyse.py`: SE 11 % of `zeta_full` at `T_run =
  5e5`, `tau_chem = 300`; the error scales as `T_run^-1/2`), so it is a
  replica-pooled quantity. The GK value
  `zeta_short_GK` is kept as a cross-check only.
* **Self-diffusion** from the MSD slope over `[5 tau, min(50 tau,
  T_run/10)]`, past the ballistic regime. `msd.json` is cumulative from
  the start of the sampling, so `--skip` never applies to it (noted in
  the output, and warned about when segments make GK follow `--skip`).
* **Delta H** (`--dH auto`): `dH_vH_T1` of the family row whose `eps_b`
  and `u_h` equal the run's potential (B6.5: -9.663 ... B20: -9.867; a
  fixed -9.68 would make `lambda_R(BB)` of B20 4 % low).
* **Pooling** (`tools/aggregate.py`): `L_EE`, `L_ED`, `L_DD`, `eta` are
  averaged over replicas (and segments) first, the ratios formed from the
  averages, errors by jackknife over the units. `zeta` and `zeta_full` are
  averaged over replicas only (per-replica EH values): a segment's own
  mean would bias the trace by `-2 tau_P var / T_seg`, K times the
  whole-run bias.

Conductivities. In the energy representation the fluxes `J` and `J_D` are
driven by `grad(1/T)` and by `-grad[(mu_D/2 - mu_M)/T]` (chemical potentials per
molecule, `mu_D` per dimer). Hence

* `lambda_0 = (L_EE - L_ED^2 / L_DD) / T^2`: conductivity at zero dimer flux,
  i.e. at frozen composition (the **frozen** conductivity);
* `lambda_eq = L_EE / T^2`: conductivity when local chemical equilibrium holds
  (`mu_D = 2 mu_M` everywhere, so the second force vanishes);
* `lambda_R = lambda_eq - lambda_0 = L_ED^2 / (L_DD T^2)`: the reactive part.
  Butler-Brokaw predicts it from independent `D_12`, `Delta H` and composition;
  `h_ED = L_ED / L_DD` is the energy carried per unit dimer flux, to be compared
  with the reaction enthalpy per molecule (a check, not an independent input).

Mutual diffusion. Counting species particles (`N_s = N_M + N_D`,
`x_D = N_D / N_s`) and using zero total momentum (`sum_M v = -J_D`), the
Maxwell-Stefan interdiffusion current is `J_c = x_M sum_D V_d - x_D sum_M v =
J_D (1 + x_D)/2`, so

```
D_12 = (1 + x_D)^2 V L_DD / (4 N_s x_M x_D)
```

(ideal-mixture thermodynamic factor 1). Butler-Brokaw for `2A <-> A2` with
`Delta H` per dimer (ideal gas: `Delta H = Delta U - kT`):

```
lambda_R(BB) = n_s D_12 Delta H^2 x_M x_D / (k T^2 (1 + x_D)^2) = (Delta H / 2)^2 L_DD / T^2
```

so the Onsager value `lambda_R = h_ED^2 L_DD / T^2` agrees with Butler-Brokaw
exactly when the energy carried per unit dimer flux is `h_ED = Delta H / 2`.
`Delta H` comes from the van 't Hoff slope of `K(T)` (quadrature or MC), not
from the transport run, so the comparison is independent.

`lambda_eq` from GK requires that the plateau of the integrals is reached before
reactions change identities, i.e. velocity decorrelation (mean free time) must
be fast compared with the bond lifetime `1/k_d`. The barrier family spans
`k_d` over decades at fixed thermodynamics, so this separation is measured, not
assumed, member by member. The high-barrier member (`dW = 20`) does not react on
MD timescales and is the chemically frozen control.

The force jump at `r_c` (§1) makes NVE energy conservation depend weakly on the
neighbour-list skin and timestep; the measured drift is removed by the energy
restore (§2) and reported in `summary.json`.

## 6. Heat-exchange NEMD (HEX)

`src/nemd.rs`, `Engine::heat_exchange` (`src/engine.rs`), analysis `tools/hex.py`.

### Exchange

The box (cross-section `A = Lx Ly`, length `Lz`) is cut into `Slabs` equal
slabs of width `w = Lz / Slabs` along `z`; a molecule belongs to the slab of
its centre of mass. Slab 0 (`0 <= z < w`) is cold, slab `Slabs/2`
(`Lz/2 <= z < Lz/2 + w`) is hot. Every `Period` steps the energy

```
dQ = 2 F A dt Period
```

is added to the hot slab and removed from the cold one (`F` = `Flux`; the
factor 2 because each slab feeds two faces, so `F` crosses each half of the
box). For the molecules `i` of one slab, with mean velocity `V_g` and
peculiar kinetic energy `K = sum_i [ (V_i - V_g)^2 / 2 + I w_i^2 / 2 ]`, all
peculiar velocities and angular velocities are scaled by one factor:

```
alpha = sqrt(1 + dQ / K),   V_i -> V_g + alpha (V_i - V_g),   w_i -> alpha w_i
```

(for the RATTLE/LINCS dumbbells both atom velocities are scaled about the
same `V_g`, the same rigid-body change). The slab momentum is unchanged and
its kinetic energy changes by exactly `(alpha^2 - 1) K = dQ`; positions,
hence the potential energy, are untouched. The unit test
`nemd::tests::exchange_moves_exactly_dq_and_conserves_momentum` checks for
the rotor and RATTLE integrators that the hot slab gains and the cold slab
loses `dQ` to `1e-12`, total momentum and energy are conserved to `1e-12`
and `1e-11`, and the rotor constraints hold.

An exchange is **skipped** (nothing changes, and 0 is added to the running
total) when either slab holds fewer than two molecules or the cold slab's
`K <= dQ`. The energy actually added, `Profiles::exchanged`, is written as
column 1 of every row of `profiles.bin`; `hex.py` uses the measured flux

```
F_meas = sum_b dE_b / (2 A sum_b dt_b)        (b over the analysed blocks)
```

and warns when it differs from `Flux` by more than `1e-3` (relative).

### Why eHEX is not applied, and the measured drift

The exchange changes velocities between two velocity-Verlet steps without
the matching position correction, which causes a slow drift of the total
energy. Wirnsberger et al. (2015) derived a correction (eHEX) for point
particles; for rigid molecules (rotor) or constrained dumbbells (RATTLE)
it would have to be derived again, so it is not applied. In NVE production
the drift is removed together with the integrator drift by the energy
restoration (§2); `summary.json` reports only the mean `|f - 1|` of the
restore factors, which mixes both. The HEX part was therefore measured
directly, once, with the restoration switched off:

*Set-up.* `C_hex120` B7 input of `campaigns/christmas2026.json` as expanded
by `hpc/make_campaign.py` (RATTLE, `N = 346`, `rho = 0.02`, `T = 1`,
`Dt = 2.5e-4`, box `12.0 x 12.0 x 120.0`, 20 slabs, `Flux = 1e-3`, period 1,
B7 parameters from `data/family_geometry.json`, `LangevinTime = 200`), with
`Production.Time = 800` and `Production.RestoreEvery = 1e9` (no
restoration), against the identical input with `Flux = 0`; two seed pairs
(the campaign seed and seed + 1). Each run took 2 min 17 s to 2 min 26 s
on one (shared) core. Commands (scratch directory, not `runs/`):

```
python3 -I hpc/make_campaign.py campaigns/christmas2026.json /tmp/c
# copy /tmp/c/C_hex120/B7_r0/input.json to hex/input.json and flux0/input.json;
# in both set Production.Time = 800, Production.RestoreEvery = 1e9;
# in flux0 set Hex.Flux = 0; for the second pair add 1 to Seed
target/release/rfmd hex/input.json; target/release/rfmd flux0/input.json
```

The drift is the slope of a straight line through the means of 8 blocks
of 100 tau of the total energy `E = U + Ktr + Krot` (`series.bin`, stride
0.5), with the standard error of that fit:

```
python3 -I -c "
import json, sys, numpy as np
for out in sys.argv[1:]:
    m = json.load(open(out + '/series.json')); c = m['columns']
    s = np.fromfile(out + '/series.bin', dtype=m['dtype']).reshape(-1, len(c))
    t, e = s[:, 0], s[:, 1] + s[:, 2] + s[:, 3]
    (b, a), cov = np.polyfit(t.reshape(8, -1).mean(1), e.reshape(8, -1).mean(1), 1, cov=True)
    print(out, b, cov[0, 0] ** 0.5)" hex/out flux0/out
```

*Result* (total energy per tau, whole system; `E ~ 659`):

| seed | HEX (`Flux = 1e-3`) | reference (`Flux = 0`) | HEX - reference |
|---|---|---|---|
| campaign | `+7.7e-4 +- 3.0e-4` | `+1.63e-3 +- 1.6e-4` | `-8.6e-4 +- 3.4e-4` |
| + 1 | `-7.2e-4 +- 1.4e-4` | `-1.2e-4 +- 1.8e-4` | `-6.0e-4 +- 2.3e-4` |

Both runs added exactly the nominal energy (`hex_energy_added = 230.578 =
2 F A t`: no exchange was skipped). The rms of `E` about the fitted line is
0.11-0.18. The reference drift itself differs between the two seeds by
`1.7e-3` per tau, about seven times the combined fit error, so the fit errors
understate the run-to-run scatter and the HEX contribution is not resolved:
the two differences (`-8.6e-4`, `-6.0e-4`) bound it to `|dE/dt| <~ 2e-3`
per tau for the whole system, `<~ 6e-6` per molecule per tau, less than 1 %
of the power exchanged (`2 F A = 0.288` per tau) and of the same size as
the integrator drift at `dt = 2.5e-4`. Over one `RestoreEvery = 100` this is
at most 0.2 energy units, a restore factor `|f - 1|` of about `1e-4` at most.

### Folding geometry

The two halves of the periodic box are mirror images. With `bins` profile
bins (an even number per slab) the folded coordinate is the distance from
the centre of the hot slab,

```
zeta in [0, Lz/2]:  hot slab zeta < w/2,  cold slab zeta > Lz/2 - w/2,
```

and the folded bin `k` (centre `(k + 1/2) Lz / bins`) is the mean of the two
bins at the same distance above and below the hot-slab centre (`hex.fold`).
`tools/test_hex.py` checks the folding, the slab and edge positions and the
estimators exactly on a noise-free synthetic profile.

### Estimators and length conventions

`T` is the kinetic temperature with 5 degrees of freedom per molecule,
`T = (3 T_trans + 2 T_rot) / 5`, per bin and block. Inside a slab the uniform
source makes the profile parabolic: with conduction only the flux grows
linearly from 0 at the slab centre to `F` at its edge, so the slab mean
lies `F w / (6 lambda)` beyond the edge temperature and the slab centre
`F w / (4 lambda)`. `hex.py` reports three conductivities:

| name | definition | for pure conduction |
|---|---|---|
| `lambda_interior` | `F / abs(dT/dzeta)`, straight line through the interior bins, leaving out `margin` next to each slab | `lambda` |
| `lambda_e2e_edge` (edge-to-edge) | `F (Lz/2 - w) / (T_edge,hot - T_edge,cold)`; `T_edge` from a straight line through the 2 bins just outside the slab, extrapolated to the slab edge | `lambda` |
| `lambda_e2e_slab` (slab-centre / slab-mean) | `F (Lz/2) / (Tbar_hot - Tbar_cold)` | `lambda (Lz/2) / (Lz/2 - 2w/3)` |

The slab-mean variant is the old `lambda_end_to_end`. Its exact matching
length for conduction is `Lz/2 - 2w/3`, not the slab-centre distance
`Lz/2`, so it is biased high by `15/14` (7.1 %) at 20 slabs at every `Lz`;
Knudsen jumps and reactions inside the slabs change this bias in an
`Lz`-dependent way, which could mimic the frozen-to-equilibrium crossover.
The edge-to-edge variant measures the conductance of the region between the
slabs (Knudsen layers and the near-slab curvature of a finite-rate profile
included). Extrapolating the interior *fit* line to the edges instead would
reproduce `lambda_interior` identically, so that is not a separate
estimator. `jump_fraction` (slab means minus the interior line at the
edges, over `Tbar_hot - Tbar_cold`) is `(w/3) / (Lz/2 - 2w/3)` (0.0357 at 20
slabs) for pure conduction; `hex.py` prints this reference next to the
measured value.

**Knudsen margin.** Within about a mean free path of a slab the gas is not
in local equilibrium. The margin is given as a length (`--margin-length`,
sigma units) and converted to whole bins; the default is the hard-sphere
estimate `l_mfp = 1 / (sqrt(2) pi n sigma^2)` at the measured density
(11.3 at `rho = 0.02`; at `Lz = 120` with 80 bins this leaves 20 of the 36
interior bins of the folded profile). `lambda_interior` is also printed for
margins 5, 10 and 20 to show the sensitivity.

**Stationarity.** The slowest thermal mode of the cell has wavelength `Lz`
and relaxes as `tau1 ~ Lz^2 / (4 pi^2 kappa)`, `kappa = lambda / (n c_p)`
(an estimate: about 70 at `Lz = 120` with `lambda = 0.35`, `n c_p = 0.07`,
hence about `2e4` at `Lz = 1920`; the reaction adds to `c_p` and a slow
chemistry can add a slower mode). `--skip auto` fits the block averages of
`a + b exp(-t/tau1)` to the per-block interior slope (`tau1` on a log grid,
`a`, `b` by least squares) and drops the blocks that start before `3 tau1`.
It warns when the transient is not significant (then nothing is skipped),
when `tau1` is at the upper end of the search range (then only the last
third is used) and when less than a third of the run remains. A numeric
`--skip` overrides it.

**Errors.** Block values (slope, temperature differences, compositions)
are correlated in time. Each standard error is `sqrt(2 tau_int var / n)`
with Sokal's integrated autocorrelation time of the block series (window:
the smallest `M >= 5 tau_int(M)`). A conductivity is `F_meas` over a mean
difference; its error is that of the difference (the flux is a sum of
deterministic increments). `tools/test_hex.py` checks on synthetic data
(linear interior, parabolic slabs, Knudsen-like jumps, a 10 % flux deficit
from skipped exchanges, relaxation with `tau1 = 3000`, AR(1) noise) that
`lambda_interior` is recovered within 2 SE with the measured flux but not
with the nominal one, that `tau1` is found within 30 %, and that the 2-SE
bar covers the truth for at least 8 of 10 noise seeds.

## 7. Finite-rate conductivity

`tools/brokaw.py`.

### Sources

The equilibrium (infinite-rate) reactive conductivity is Butler and Brokaw,
J. Chem. Phys. 26, 1636 (1957); see §5. The finite-rate two-plate result
used here is Brokaw (1961) in the form given in Brokaw's 1964 review,
Eq. (12). The full bibliographic entries of the 1961 work and the 1964
review are not recorded in this repository and must be checked against the
originals before they are cited in a publication. Everything else in this
section (the linearisation of `2A <-> A2`, the mapping onto the periodic HEX
cell, the continuum solver and its conventions) is our derivation.

### Linear-response equations for `2A <-> A2`

Species: monomers (number density `n_M`) and dimers (`n_D`);
`n_s = n_M + n_D`, `x = x_D = n_D / n_s`. `J_D` is the flux of molecules in
dimers (twice the dimer number flux, as in §5); with zero mass flux the
monomer flux is `-J_D`. Steady state, one dimension, small deviations from
the mean temperature `T`:

```
J_E  = -lambda_f T' + (dH/2) J_D                           (1)
J_D  = -2 n_s D_12 x' / (1 + x)                            (2)
J_E' = s(z)                                                (3)
J_D' = 2 R,   R = k_a n_M^2 - k_d n_D                      (4)
```

(1): the diffusive energy flux carries `h_D - 2 h_M = dH` per dimer, i.e.
`dH/2` per unit of `J_D`. (2): Fick's law for the interdiffusion current
`J_c = J_D (1 + x)/2 = -n_s D_12 x'` (§5, ideal mixture). (4): each
association makes two molecules bound. Linearising `R` about local
equilibrium, `R = k_d n_D (K n_M^2 / n_D - 1) ~ -k_d n_D d ln(n_D / (K n_M^2))`
with `d ln(n_D / n_M^2) = (1 + x)/(x (1 - x)) dx - d ln n_s`, gives

```
J_D' = -2 k_d n_s (1 + x)/(1 - x) (x - x_eq(T)),
dx_eq/dT = x (1 - x)/(1 + x) (d ln K/dT + d ln n_s/dT) = x (1 - x)/(1 + x) dH / T^2.
```

The last step needs care: `d ln K/dT = dU / T^2` (van 't Hoff for the
number-density `K`), but the pressure is uniform in the steady cell, so
`n_s` is not: `d ln n_s/dT = -1/T` (ideal gas), and the two together give
`dH = dU - T`. With `dU` alone the composition response, and hence
`lambda_R`, would be wrong by `(dU/dH)^2` (0.80 for B7). Check of the
equilibrium limit: with `x = x_eq(T)`, (1)-(2) give
`J_E = -(lambda_f + lambda_R) T'` with

```
lambda_R = n_s D_12 dH^2 x (1 - x) / (T^2 (1 + x)^2),
```

the Butler-Brokaw value of §5. `brokaw.py` takes `lambda_R` as input and
uses the `dH` implied by this formula (printed; compare it with the van 't
Hoff value).

**Penetration length.** Away from sources `J_E` is constant; eliminating
`T` and `x` gives `J_D'' = J_D / ell^2 - const` with

```
ell^2 = ell_0^2 lambda_f / lambda_e,    ell_0^2 = D_12 (1 - x) / (k_d (1 + x)^2),
```

`lambda_e = lambda_f + lambda_R`: the reaction relaxes a composition
disturbance over `ell` (`ell_0` is the reaction-diffusion length; the factor
`lambda_f / lambda_e` comes from the coupling back to `T`). This is the
length in `brokaw.py`; earlier versions wrote it as
`ell^2 = (lambda_f / lambda_e) n_s X D_12 / R`, `X = x (1 - x)/(1 + x)^2`,
`R = k_d x n_s`, which is the same.

**Brokaw's two plates.** Between a non-catalytic plate (`J_D = 0`) at
`z = 0` and a catalytic one (`x = x_eq(T)`, i.e. `J_D' = 0`) at `z = l`,
`J_D = J_p (1 - cosh((l - z)/ell) / cosh(l/ell))` with
`J_p = lambda_R J_E / (lambda_e dH/2)`, and integrating (1) gives Brokaw's

```
lambda* = -J_E l / (T(l) - T(0)) = lambda_e lambda_f / (lambda_f + lambda_R tanh(phi)/phi),   phi = l / ell.
```

### Mapping onto the periodic HEX cell

With infinitely thin exchange slabs the cell is symmetric about each slab
plane, where `J_D` (odd under the reflection) must vanish: the planes are
non-catalytic. It is antisymmetric (`T - <T>`, `x - <x>` change sign)
about the planes midway between the slabs, where `T` and `x` therefore
both take their mean values, `x = x_eq(T)`: the midplanes are catalytic.
Each quarter of the box is Brokaw's cell with `l = Lz / 4`, and the
plate-to-plate conductivity `F (Lz/2) / (T_hot - T_cold)` is `lambda*`.

Limits of the mapping: (a) the real slabs have a width `w = Lz/20` with
reactions inside them, so neither plate condition holds at the slab edges;
(b) the MD estimators are slab means and fitted interior lines, not plate
temperatures; (c) the gas is dilute: the mean free path (about 11 at
`rho = 0.02`) is not small against `Lz/4 = 30` at `Lz = 120`, so the
continuum description fails near the slabs (Knudsen layers); (d) linear
response, ideal mixture, `D_12`, `k_d` and `lambda_f` taken at the mean
state; (e) the MD source heats molecules in proportion to their peculiar
kinetic energy, the continuum one uniformly.

### Continuum solver (`brokaw.solve_cell`)

To compare like with like, `brokaw.py` solves (1)-(4) on the periodic cell
`[0, Lz)` with the HEX sources of `src/nemd.rs` (`s = -2F/w` in slab 0,
`+2F/w` in slab `Slabs/2`), by finite volumes: `T` and `x` on cells, fluxes
on faces. Equation (1) integrates to `T = -(dH a / (2 lambda_f)) y + G`
(`y = x - <x>`, `a = 2 n_s D_12/(1 + x)`, `G` the conduction-only profile),
which turns (4) into the periodic problem
`-a y'' + b (lambda_e/lambda_f) y = b c G` (`b = 2 k_d n_s (1+x)/(1-x)`,
`c = dx_eq/dT`), solved exactly by FFT. The profiles are averaged over the
HEX bins and passed through `hex.fold` and `hex.estimators`, so the theory
gives `lambda_interior`, `lambda_e2e_edge` and `lambda_e2e_slab` on the MD
definitions. `python3 -I tools/brokaw.py --selftest` (0.05 s) checks:

* `k_d = 0` and `k_d = 1e12`: `lambda_e2e_edge` and `lambda_interior`
  equal `lambda_f` and `lambda_e` to `1e-12`; `lambda_e2e_slab` is
  `15/14` of them (the slab-centre bias above) to `1.1e-6` (the finite-volume
  error at the kink of the profile at the slab edges, `O(h^2)`);
* thin slabs (`w = 0.06` and `0.03`, `Lz = 120`): the plate-to-plate value
  approaches `lambda*` with `l = Lz/4` linearly in `w` (for `phi` from 0.1
  to 10 the deviation is `+5e-4` to `+1.1e-3` at `w = 0.06`, half that at
  `w = 0.03`); the extrapolation to `w = 0` agrees with `lambda*` to
  `5e-7`. This confirms the mapping `l = Lz/4`;
* the composition and temperature profiles are antisymmetric about the
  midplanes to `1e-13`.

It then prints a table for `Lz = 120 ... 1920` with clearly labelled
placeholder inputs (`lambda_f = 0.5`, `D_12 = 10`, `k_d = 1e-3`, `x_D` and
`n_s` of the `C_hex120` input, `lambda_R` from Butler-Brokaw with
`dH = -9.68`; not measured values). With these inputs the 20-slab cell
differs from `lambda*(Lz/4)` by several per cent in every convention
(e.g. at `Lz = 480`: `lambda* = 0.718`, interior 0.813, edge-to-edge 0.746,
slab-mean 0.790), which is why the MD numbers are compared with the solver,
not with `lambda*` directly. Run with measured inputs as
`python3 -I tools/brokaw.py --from analysis.json --ns N_S --Lz 120 240 480 960 1920`.

## 8. Kinetics estimators

`src/kinetics.rs`, `tools/analyse.py` (`kinetics`).

**Dimer definitions** (§4; the module doc of `src/kinetics.rs` has the
details):

* **geometric**: site distance `r < 0.8`, orientation ignored, instantaneous;
  Thijs's MC definition and the one behind `K` of the barrier family;
* **core**: `r < 0.7` with both patches aligned (`g_i g_j > 0`); only its
  entries are counted (they include short collision complexes);
* **bound** (committed): entered from the core when the radial energy
  `mu (v_rel . r_hat)^2 / 2 + u_ij` (`mu = 1/2`) is below the barrier top
  `u_h`; left when `r > 1.0`. Association and dissociation events
  (`events.csv`) are the transitions of this state.

**Rate constants.** Over a production of length `t` with `N_assoc`
associations and `N_diss` dissociations of the bound state,
`<N_D>` the mean number of bound dimers and `N_M = N - 2 <N_D>`:

```
k_d   = N_diss / (t <N_D>)                (per dimer, 1/time)
k_a   = N_assoc V / (t N_M^2)             (volume/time per monomer pair)
K_kin = k_a / k_d
```

with the relative error of `k_d` estimated as `1/sqrt(N_diss)` (Poisson).
`k_d` and `k_a` are the phenomenological constants of
`dn_D/dt = k_a n_M^2 - k_d n_D` used in §7 (there `k_d` sets `ell_0`).

**Detailed-balance check.** With these estimators (and `K_bound` of
`analyse.py`, `V <N_D> / <N_M>^2` from the same series)

```
K_kin / K_bound = N_assoc / N_diss
```

exactly. In a stationary run the two counts differ by at most the change
of `N_D` over the run, so `K_kin / K_bound - 1 = (N_assoc - N_diss) / N_diss`
is bounded by `|Delta N_D| / N_diss`. The check therefore tests the event
bookkeeping and stationarity; it is not an independent measurement of `K`.
`K_bound` (committed state) and `K_geom` (`r < 0.8`, the thermodynamic `K`
of the family) differ because the definitions differ (energy criterion on
entry, hysteresis out to `r = 1.0`); their ratio is reported, not assumed
to be 1. The rate constants of §7 belong to the committed state, so the
composition `x_D` used with them should be the bound one.
