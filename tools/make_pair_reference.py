"""Reference pair energies and gradients for the Rust tests.

For a seeded set of pair geometries (d = r_j - r_i, n_i, n_j), writes

* U_fortran: Thijs's unmodified patchpotential.f (reference/thijs_fortran)
* U_python:  the independent implementation of tools/patchy.py
* dU/dd, dU/dn_i, dU/dn_j: complex-step derivatives of U_python

to reference/pair_reference.csv. Geometries concentrate where the
potential is hardest: the patch edges (24-30 deg), the joins r_b, r_h, r0
and the inner wall; a quarter are uniformly random.

With --family the same columns, preceded by the member name, are written
for every member of the barrier family (data/family_geometry.json) to
reference/pair_reference_family.csv, with the distances concentrated
inside r0 (where the members differ) and a share placed exactly on the
joins. The Fortran keeps its parameters in PARAMETER statements, so for
each member a copy of the unmodified source with only the Epsb/Sigb and
Uh/Rh statements replaced by the member's values is compiled in a
temporary directory (same flags as build.sh); reference/thijs_fortran
itself is never changed.

Usage:  python3 -I tools/make_pair_reference.py [--family]
        (needs gfortran; reference/thijs_fortran/build.sh)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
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


# ----------------------------------------------------------------------
# Barrier family
# ----------------------------------------------------------------------

N_MEMBER = 1000
FORTRAN = ROOT / "reference/thijs_fortran"
FAMILY = ROOT / "data/family_geometry.json"
# The two PARAMETER statements of patchpotential.f that hold the
# parameters the family members change (eps_b and u_h; sigma_b and r_h
# are rewritten too, with the member's own values).
PARAM_LINES = (
    "      Parameter (Sigb = 0.534539d0 , Epsb = 9.2444d0)",
    "      Parameter (Rh   = 0.85d0     , Uh   = -0.0900d0)",
)


def fortran_literal(x: float) -> str:
    """Shortest round-trip double-precision literal, e.g. -0.59216886d0."""
    text = repr(float(x))
    return text.replace("e", "d") if "e" in text else text + "d0"


def member_fortran(p: P.Params, workdir: Path) -> Path:
    """Build pair_eval for the parameters `p` in `workdir`; return it."""
    source = (FORTRAN / "patchpotential.f").read_text()
    for line in PARAM_LINES:
        assert source.count(line) == 1, f"patchpotential.f no longer has: {line.strip()}"
    lines = (
        f"      Parameter (Sigb = {fortran_literal(p.sigma_b)} , Epsb = {fortran_literal(p.eps_b)})",
        f"      Parameter (Rh   = {fortran_literal(p.r_h)} , Uh   = {fortran_literal(p.u_h)})",
    )
    for new in lines:
        assert len(new) <= 72, f"fixed-form line too long: {new}"
    for old, new in zip(PARAM_LINES, lines):
        source = source.replace(old, new)
    (workdir / "patchpotential.f").write_text(source)
    for name in ("pair_eval.f", "sstep.f", "potential.inc"):
        shutil.copy(FORTRAN / name, workdir / name)
    exe = workdir / "pair_eval"
    # The flags of build.sh: the arithmetic of the source as written.
    subprocess.run(
        ["gfortran", "-std=legacy", "-O0", "-fno-fast-math", "-ffp-contract=off",
         "-o", str(exe), "pair_eval.f", "patchpotential.f", "sstep.f"],
        cwd=workdir, check=True,
    )
    return exe


def family_geometries(rng, p: P.Params, n: int):
    """Pairs concentrated inside r0, on and near the joins, at the edges."""
    joins = np.array([p.r_b, p.r_h, P.TWO_SIXTH])
    n8 = n // 8
    r = np.concatenate(
        [
            rng.uniform(0.50, P.TWO_SIXTH, 2 * n8),  # anywhere inside r0
            rng.choice(joins, 2 * n8) + rng.normal(0, 1e-3, 2 * n8),  # near the joins
            np.resize(joins, n8),  # on the joins
            rng.uniform(0.50, 0.95, 2 * n8),  # inner wall and well
            rng.uniform(0.45, 2.55, n - 7 * n8),  # anywhere
        ]
    )
    rhat = unit(rng.normal(size=(n, 3)))
    d = r[:, None] * rhat
    # Patch angles as for the default reference: inside, across the edge
    # (23-31 deg around the 24-30 deg edge), anywhere.
    kind = rng.integers(0, 4, n)
    edge = np.radians(rng.uniform(23.0, 31.0, n))
    inner = np.radians(rng.uniform(0.0, 24.0, n))
    th_i = np.where(kind == 0, inner, edge)
    th_j = np.where(kind == 1, inner, np.radians(rng.uniform(23.0, 31.0, n)))
    ni = tilted(rhat, th_i, rng)
    nj = tilted(-rhat, th_j, rng)
    anywhere = kind == 3
    ni[anywhere] = unit(rng.normal(size=(anywhere.sum(), 3)))
    nj[anywhere] = unit(rng.normal(size=(anywhere.sum(), 3)))
    return d, ni, nj


def fortran_energies(exe: Path, d, ni, nj):
    lines = "\n".join(" ".join(f"{x:.17e}" for x in row) for row in np.hstack([d, ni, nj]))
    out = subprocess.run([str(exe)], input=lines + "\n", capture_output=True, text=True, check=True)
    u_f = np.array([float(x) for x in out.stdout.split()])
    assert len(u_f) == len(d)
    return u_f


def main_family():
    family = json.loads(FAMILY.read_text())
    path = ROOT / "reference/pair_reference_family.csv"
    header = (
        "member,dx,dy,dz,nix,niy,niz,njx,njy,njz,U_fortran,U_python,"
        "dUd_x,dUd_y,dUd_z,dUni_x,dUni_y,dUni_z,dUnj_x,dUnj_y,dUnj_z"
    )
    out = [header]
    print(f"{'member':>6} {'alpha1':>10} {'alpha2':>10}  max|U_f - U_py|/(1+|U|)  patch rows")
    with tempfile.TemporaryDirectory(prefix="rf_family_fortran_") as tmp:
        for k, row in enumerate(family["rows"]):
            p = P.Params(**row["params"])
            # The family file's curvatures are those of tools/patchy.py.
            assert abs(p.alpha1 - row["alpha1"]) < 1e-12 and abs(p.alpha2 - row["alpha2"]) < 1e-12
            rng = np.random.default_rng([SEED, k])
            d, ni, nj = family_geometries(rng, p, N_MEMBER)
            workdir = Path(tmp) / row["name"]
            workdir.mkdir()
            u_f = fortran_energies(member_fortran(p, workdir), d, ni, nj)
            r = np.linalg.norm(d, axis=1)
            u_p = np.where(r < p.r_cut, np.real(P.energy(d, ni, nj, p)), 0.0)
            gd, gi, gj = P.complex_step_gradient(d, ni, nj, p)
            table = np.hstack([d, ni, nj, u_f[:, None], u_p[:, None], gd, gi, gj])
            for values in table:
                out.append(row["name"] + "," + ",".join(f"{x:.17e}" for x in values))
            rel = np.abs(u_f - u_p) / (1.0 + np.abs(u_f))
            active = (np.abs(u_p - np.real(P.u0(r, p))) > 1e-12).sum()
            print(f"{row['name']:>6} {p.alpha1:10.6f} {p.alpha2:10.6f}  {rel.max():23.3e}  {active:10d}")
    path.write_text("\n".join(out) + "\n")
    print(f"{len(out) - 1} geometries -> {path.relative_to(ROOT)}")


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
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--family", action="store_true",
                        help="write reference/pair_reference_family.csv for the barrier family")
    if parser.parse_args().family:
        main_family()
    else:
        main()
