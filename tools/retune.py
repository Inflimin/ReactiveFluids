"""Barrier family at fixed dilute thermodynamics.

Each member has PMF barrier dW (kT = 1, Table 2 definition) and the same
equilibrium constant K(T = 1) as the reference row (Table 2: w1 = -3,
dW = 7). Two variants:

* ``geometry`` (primary): solve (eps_b, u_h) for K(1) = K_ref and dW.
  The bond length r_b = 0.60, the barrier position r_h = 0.85 and the
  patch geometry stay those of the reference, so the dimer has the same
  size; the reaction energy dU = kT^2 dlnK/dT drifts slightly (reported).
* ``thermo``: also solve sigma_b so that dU(1) = dU_ref; K(T) then
  matches to second order in T - 1, but the bond length grows with dW.

(The barrier position r_h cannot replace sigma_b: above dW = 8 the
required r_h runs into the outer well.)

Usage:  python3 -I tools/retune.py {geometry|thermo} out.json
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patchy as P  # noqa: E402

REFERENCE = P.Params()  # eps_b 9.2444, sigma_b 0.534539, u_h -0.09, r_h 0.85
TARGETS = [6.5, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 20.0]
TEMPS = [0.90, 0.95, 1.00, 1.05, 1.10]


def solve(make, unknowns, residual, x0, steps, tol=1e-11):
    """Newton's method with a central-difference Jacobian."""
    x = np.array(x0, dtype=float)
    for it in range(40):
        f = residual(make(x))
        if np.max(np.abs(f)) < tol:
            return make(x), it, f
        jac = np.empty((len(f), len(x)))
        for c, h in enumerate(steps):
            dx = np.zeros(len(x))
            dx[c] = h
            jac[:, c] = (residual(make(x + dx)) - residual(make(x - dx))) / (2 * h)
        x = x - np.linalg.solve(jac, f)
    raise RuntimeError(f"Newton did not converge ({unknowns}): residual {f}")


def member(variant: str, dw: float, k_ref: float, du_ref: float, start: P.Params):
    lnk = math.log(k_ref)
    if variant == "geometry":
        unknowns = ("eps_b", "u_h")

        def residual(p):
            return np.array([math.log(P.k_dilute(p)) - lnk, P.pmf_features(p)[2] - dw])

        steps = (1e-4, 1e-4)
    elif variant == "thermo":
        unknowns = ("eps_b", "sigma_b", "u_h")

        def residual(p):
            return np.array(
                [
                    math.log(P.k_dilute(p)) - lnk,
                    P.van_t_hoff(p)[0] - du_ref,
                    P.pmf_features(p)[2] - dw,
                ]
            )

        steps = (1e-4, 1e-6, 1e-4)
    else:
        raise ValueError(variant)

    def make(v):
        return dataclasses.replace(REFERENCE, **dict(zip(unknowns, v)))

    x0 = [getattr(start, u) for u in unknowns]
    x0[-1] = REFERENCE.u_h + (dw - 7.0)  # Table 2: u_h ~ dW - 7.09
    return solve(make, unknowns, residual, x0, steps)


def main(variant: str, out: Path):
    k_ref = P.k_dilute(REFERENCE)
    du_ref, _ = P.van_t_hoff(REFERENCE)
    k_ref_t = [P.k_dilute(REFERENCE, t) for t in TEMPS]
    rows, start = [], REFERENCE
    for dw in TARGETS:
        p, iters, resid = member(variant, dw, k_ref, du_ref, start)
        start = p
        w1, r1, dw_got, r_bar = P.pmf_features(p)
        du, dh = P.van_t_hoff(p)
        k_t = [P.k_dilute(p, t) for t in TEMPS]
        row = {
            "name": f"B{dw:g}",
            "dW": dw,
            "params": dataclasses.asdict(p),
            "r_b": p.r_b,
            "alpha1": p.alpha1,
            "alpha2": p.alpha2,
            "w1": w1,
            "r1": r1,
            "dW_check": dw_got,
            "r_bar": r_bar,
            "K_T1": P.k_dilute(p),
            "dU_vH_T1": du,
            "dH_vH_T1": dh,
            "dU_minus_ref": du - du_ref,
            "B2_T1": P.b2(p),
            "K_over_Kref_minus_1": {
                str(t): a / b - 1 for t, a, b in zip(TEMPS, k_t, k_ref_t)
            },
            "newton_iterations": iters,
            "residual": resid.tolist(),
        }
        rows.append(row)
        print(
            f"{row['name']:>5} eps_b={p.eps_b:.7f} sigma_b={p.sigma_b:.7f} u_h={p.u_h:+.6f} "
            f"a1={p.alpha1:5.2f} a2={p.alpha2:5.2f} w1={w1:.4f} r_bar={r_bar:.4f} "
            f"K={row['K_T1']:.6f} dU-dUref={du - du_ref:+.4f} B2={row['B2_T1']:.4f} "
            f"K(0.9)/Kref-1={row['K_over_Kref_minus_1']['0.9']:+.4f}",
            flush=True,
        )
    doc = {
        "variant": variant,
        "reference": dataclasses.asdict(REFERENCE),
        "K_ref_T1": k_ref,
        "dU_ref_T1": du_ref,
        "convention": (
            "kT = 1 units; K = n_D/n_M^2 of the dilute gas, dimers = centre distance < 0.8 "
            "(Thijs's MC); dU = kT^2 dlnK/dT; dH = dU - kT; dW = w(r_bar) - w(r0)"
        ),
        "generator": "tools/retune.py with tools/patchy.py",
        "rows": rows,
    }
    out.write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
