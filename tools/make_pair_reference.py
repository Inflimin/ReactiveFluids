"""Reference pair energies and gradients for the Rust tests.

For a seeded set of pair geometries (d = r_j - r_i, n_i, n_j), writes

* U_fortran: Thijs's unmodified patchpotential.f (reference/thijs_fortran)
* U_python:  the independent implementation of tools/patchy.py
* dU/dd, dU/dn_i, dU/dn_j: complex-step derivatives of U_python

to reference/pair_reference.csv. Geometries concentrate where the
potential is hardest: the patch edges (24-30 deg), the joins r_b, r_h, r0
and the inner wall; a quarter are uniformly random.

Usage:  python3 -I tools/make_pair_reference.py  (needs reference/thijs_fortran/build.sh)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import patchy as P  # noqa: E402

N = 6000
SEED = 20261216


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tilted(axis, theta, rng):
    """Unit vectors at angle theta (radians) from `axis`, random azimuth."""
    helper = np.where(np.abs(axis[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = unit(np.cross(axis, helper))
    e2 = np.cross(axis, e1)
    phi = rng.uniform(0, 2 * np.pi, len(axis))
    return (
        np.cos(theta)[:, None] * axis
        + np.sin(theta)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    )


def geometries(rng, p: P.Params):
    n4 = N // 4
    # Distances: uniform, near the joins, inner wall, edge of the cut-off.
    r = np.concatenate(
        [
            rng.uniform(0.45, 1.20, n4),
            rng.choice([p.r_b, p.r_h, P.TWO_SIXTH], n4) + rng.normal(0, 1e-3, n4),
            rng.uniform(0.50, 0.95, n4),
            rng.uniform(0.45, 2.55, N - 3 * n4),
        ]
    )
    rhat = unit(rng.normal(size=(N, 3)))
    d = r[:, None] * rhat
    # Patch angles: within the patch, across the edge, anywhere.
    kind = rng.integers(0, 4, N)
    edge = np.radians(rng.uniform(23.0, 31.0, N))
    inner = np.radians(rng.uniform(0.0, 24.0, N))
    th_i = np.where(kind == 0, inner, edge)
    th_j = np.where(kind == 1, inner, np.radians(rng.uniform(23.0, 31.0, N)))
    ni = tilted(rhat, th_i, rng)
    nj = tilted(-rhat, th_j, rng)
    anywhere = kind == 3
    ni[anywhere] = unit(rng.normal(size=(anywhere.sum(), 3)))
    nj[anywhere] = unit(rng.normal(size=(anywhere.sum(), 3)))
    return d, ni, nj


def main():
    rng = np.random.default_rng(SEED)
    p = P.Params()
    d, ni, nj = geometries(rng, p)
    exe = ROOT / "reference/thijs_fortran/pair_eval"
    if not exe.exists():
        subprocess.run([str(ROOT / "reference/thijs_fortran/build.sh")], check=True)
    lines = "\n".join(
        " ".join(f"{x:.17e}" for x in row) for row in np.hstack([d, ni, nj])
    )
    out = subprocess.run([str(exe)], input=lines + "\n", capture_output=True, text=True, check=True)
    u_f = np.array([float(x) for x in out.stdout.split()])
    assert len(u_f) == N
    u_p = np.real(P.energy(d, ni, nj, p))
    r = np.linalg.norm(d, axis=1)
    u_p = np.where(r < p.r_cut, u_p, 0.0)
    gd, gi, gj = P.complex_step_gradient(d, ni, nj, p)
    table = np.hstack([d, ni, nj, u_f[:, None], u_p[:, None], gd, gi, gj])
    header = (
        "dx,dy,dz,nix,niy,niz,njx,njy,njz,U_fortran,U_python,"
        "dUd_x,dUd_y,dUd_z,dUni_x,dUni_y,dUni_z,dUnj_x,dUnj_y,dUnj_z"
    )
    path = ROOT / "reference/pair_reference.csv"
    np.savetxt(path, table, delimiter=",", header=header, comments="", fmt="%.17e")
    rel = np.abs(u_f - u_p) / (1.0 + np.abs(u_f))
    print(f"{N} geometries -> {path.relative_to(ROOT)}")
    print(f"max |U_fortran - U_python| / (1 + |U|) = {rel.max():.3e}")
    print(f"patch term active in {(np.abs(u_f - np.real(P.u0(r, p))) > 1e-12).sum()} geometries")


if __name__ == "__main__":
    main()
