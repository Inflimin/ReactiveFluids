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
