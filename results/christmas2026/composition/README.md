# Composition relaxation: short-lived bonds and the N_D autocorrelation

Output of `tools/composition_relaxation.py` (commit ad21069) on the finished
christmas2026 runs, computed on a DelftBlue login node on 31 December 2026:

    python3 -P tools/composition_relaxation.py /scratch/yizewu/xmas/B_emd/*/out --json B_emd.json
    python3 -P tools/composition_relaxation.py /scratch/yizewu/xmas/A_thermo/*Temperature1.0_r*/out --json A_thermo_T1.json

| file | sha256 |
|---|---|
| `B_emd.txt` (here) | 6af4831368a76024d4e399638afad329246e2d66a0b32f8257276f0be1a7eb51 |
| `A_thermo_T1.txt` (here) | c2a80b892f81eceb016b6925cd616ddfe18f8acdd6836dd5d7ada14233ace0d1 |
| `B_emd.json` (on DelftBlue, `/scratch/yizewu/xmas/analysis/composition/`) | 94246982ccd474c45cf9c0bb35267bc5dc5e0ff5fc98d1de7e4ba8e878968efb |
| `A_thermo_T1.json` (same place) | 1765764327335a5d35f7b46a77a98873d1ad9da9a641cfc3a704bf8ac659df56 |

The text files here are byte-identical to the cluster copies (checksums
compared). The JSON files hold the same numbers at full precision.

`acf_bias.txt`: `tools/report/acf_bias.py`, the finite-run bias of the fitted
relaxation time (Ornstein-Uhlenbeck series with the same replicas, run length
and fit; 300 trials per tau, seed 12345).
