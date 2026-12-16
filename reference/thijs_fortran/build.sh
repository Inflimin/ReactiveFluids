#!/bin/sh
# Builds the reference evaluator from Thijs's unmodified sources.
# No fast-math, no optimisation: the arithmetic of the source as written.
set -e
cd "$(dirname "$0")"
gfortran -std=legacy -O0 -fno-fast-math -ffp-contract=off \
  -o pair_eval pair_eval.f patchpotential.f sstep.f
gfortran --version | head -1
