"""Block averages of MC per-cycle samples (fort.24: Ndimer, Etotal)."""
import sys, numpy as np
for path in sys.argv[1:]:
    a = np.loadtxt(path)
    nb = 20
    out = []
    for col in (0, 1):
        x = a[: len(a) // nb * nb, col].reshape(nb, -1).mean(1)
        out.append((x.mean(), x.std(ddof=1) / np.sqrt(nb)))
    print(f"{path}: cycles {len(a)}  Nd {out[0][0]:.3f} +- {out[0][1]:.3f}  E {out[1][0]:.3f} +- {out[1][1]:.3f}")
