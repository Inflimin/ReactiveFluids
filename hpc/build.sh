#!/bin/bash
# Build rfmd for the cluster: hpc/bin/rfmd.
#
#   hpc/build.sh                    # x86-64-v3 (AVX2) + fat LTO: portable, recommended
#   RF_CPU=native hpc/build.sh      # tuned to the build node's CPU
#
# x86-64-v3 runs on every DelftBlue compute node; on the DirectPatch engine it
# was 15% faster than a native build there (directpatch PERFORMANCE_OPTIMIZATION.md).
# Rust >= 1.87 is needed. Without a cluster module, install a user toolchain once:
#   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
command -v cargo >/dev/null || { echo "build.sh: cargo not found (see header)" >&2; exit 1; }
cpu=${RF_CPU:-x86-64-v3}
RUSTFLAGS="-C target-cpu=$cpu" cargo build --release --bin rfmd --target-dir "target/$cpu"
mkdir -p hpc/bin
cp "target/$cpu/release/rfmd" "hpc/bin/rfmd-$cpu"
ln -sf "rfmd-$cpu" hpc/bin/rfmd
echo "build.sh: hpc/bin/rfmd -> rfmd-$cpu ($(git describe --always --dirty))"
