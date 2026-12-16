#!/usr/bin/env python3
"""Finite-rate (Brokaw) prediction of the HEX conductivity.

    python3 tools/brokaw.py --lf LAMBDA_0 --lr LAMBDA_R --D12 D --kd K_OFF \
                            --xD X_D --ns N_S --Lz L [L ...]

Brokaw (1961, as given in his 1964 review, Eq. 12) for a gas between a
non-catalytic and a perfectly catalytic plate a distance l apart:

    lambda* = lambda_e lambda_f / (lambda_f + lambda_r tanh(phi) / phi),
    phi^2   = (lambda_e / lambda_f) l^2 R / (n_s X D_12),
    X       = x_D (1 - x_D) / (1 + x_D)^2,

with lambda_e = lambda_f + lambda_r and R = k_d n_D the one-way reaction
rate per volume at equilibrium (n_D = x_D n_s). In the periodic HEX cell the
exchange planes act as non-catalytic boundaries and the planes midway between
them as catalytic ones, so each quarter of the box is Brokaw's cell:
l = L_z / 4 (our derivation; reactive_wf docs/directpatch/brokaw_literature.md
section C). phi -> 0 gives lambda_f (frozen), phi -> infinity lambda_e.
The penetration length (phi = 1) is printed too.
"""

import argparse
import math


def lambda_star(lf: float, lr: float, phi: float) -> float:
    le = lf + lr
    t = 1.0 if phi < 1e-8 else math.tanh(phi) / phi
    return le * lf / (lf + lr * t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lf", type=float, required=True, help="frozen conductivity lambda_0")
    ap.add_argument("--lr", type=float, required=True, help="reactive part lambda_R")
    ap.add_argument("--D12", type=float, required=True)
    ap.add_argument("--kd", type=float, required=True, help="dissociation rate constant (1/time)")
    ap.add_argument("--xD", type=float, required=True, help="dimer fraction of species")
    ap.add_argument("--ns", type=float, required=True, help="species number density")
    ap.add_argument("--Lz", type=float, nargs="+", required=True, help="HEX box lengths")
    a = ap.parse_args()
    x = a.xD * (1 - a.xD) / (1 + a.xD) ** 2
    rate = a.kd * a.xD * a.ns
    le = a.lf + a.lr
    # phi = l / ell with ell^2 = (lf / le) n_s X D / R
    ell = math.sqrt(a.lf / le * a.ns * x * a.D12 / rate)
    print(f"lambda_f {a.lf:.4g}  lambda_e {le:.4g}  penetration length l(phi=1) = {ell:.4g}"
          f"  -> L_z(phi=1) = {4 * ell:.4g}")
    print(f"{'L_z':>8s} {'phi':>8s} {'lambda*':>9s} {'(l*-lf)/lr':>10s}")
    for lz in a.Lz:
        phi = lz / 4 / ell
        ls = lambda_star(a.lf, a.lr, phi)
        print(f"{lz:8.4g} {phi:8.4g} {ls:9.4g} {(ls - a.lf) / a.lr:10.3f}")


if __name__ == "__main__":
    main()
