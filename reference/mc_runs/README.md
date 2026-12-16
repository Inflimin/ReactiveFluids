# Monte Carlo reference runs (Thijs Vlugt's PatchyMC code)

Source: `PatchyMC/Source` of the archive `patchy-15-12-2026.tar.bz2` sent by
Thijs Vlugt on 15 December 2026 (not in this repository). Moves: translation,
rotation and aggregation-volume-bias (AVB) moves; `Pswap = 0`, so the particle
number is fixed (canonical ensemble). `T = 1`, `Llj = .false.`.

Changes to the original code, all outside the physics:

* `patch_B7.diff`: `Maxpart = 2048` (was 256); the random seed is read from the
  environment variable `MCSEED`; `sample.f` writes one line per cycle to
  `fort.24` with the number of pairs closer than `r = 0.8` (geometric dimers,
  the MD `ND_geom` convention) and the total energy. The potential is the
  original `patchpotential.f`, i.e. `eps_b = 9.2444`, `u_h = -0.0900`.
* `patch_B10_vs_B7.diff`, `patch_B20_vs_B7.diff`: the same code with `Epsb`
  and `Uh` of the family rows B10 and B20 of `data/family_geometry.json`.

Each directory holds the `Input` file and the per-cycle output `fort.24.gz`
(columns: dimers, total energy). `block_averages.txt` is the output of

```bash
python3 -I reference/mc_runs/blk.py reference/mc_runs/*/fort.24
```

(after `gunzip -k`): mean and standard error over 20 blocks of the cycles
after the `Ninit` equilibration cycles written by the code (the code writes
`fort.24` only in the production cycles).

| directories | member | N | rho | cycles |
|---|---|---|---|---|
| `n256_s11..13` | B7 (Thijs default) | 256 | 0.03 | 27000 |
| `B10_n256_s11..13`, `B20_n256_s11..13` | B10, B20 | 256 | 0.03 | 27000 |
| `n256r02_s31..33` | B7 | 256 | 0.02 | 36000 |
| `n2048_s21`, `n2048_s22` | B7 | 2048 | 0.03 | snapshot at 47600 of 90000, still running when copied |

The `n2048` block means drift between 119 and 158 dimers within a run (eight
equal parts of the snapshot), so their block errors understate the true
uncertainty. This is the evidence for slow cluster relaxation at `rho = 0.03`
in `docs/PILOT_RESULTS.md` §3.
