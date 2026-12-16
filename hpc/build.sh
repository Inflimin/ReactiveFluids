#!/bin/bash
# Build rfmd for the cluster: hpc/bin/rfmd.
#
#   hpc/build.sh                    # x86-64-v3 (AVX2) + fat LTO: portable, recommended
#   RF_CPU=native hpc/build.sh      # tuned to the build node's CPU
#
# x86-64-v3 runs on every DelftBlue compute node; on the DirectPatch engine it
# was 15% faster than a native build there (directpatch PERFORMANCE_OPTIMIZATION.md).
# Rust >= 1.88 is needed. Without a cluster module, install a user toolchain once:
#   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
#
# Provenance: the build refuses a working tree with uncommitted changes to
# tracked files (RF_ALLOW_DIRTY=1 overrides; the binary then reports a
# "-dirty" git version), and writes hpc/bin/rfmd-<cpu>.provenance.json with
# git describe, rustc -V, RUSTFLAGS, the date, the host and the sha256 of the
# binary (the same sha256 that run_tasks.sh records in every launches.jsonl).
# RF_TARGET_DIR overrides the cargo target directory (default target/<cpu>);
# CARGO_BUILD_JOBS limits the parallel jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
command -v cargo >/dev/null || { echo "build.sh: cargo not found (see header)" >&2; exit 1; }
if [ -n "$(git status --porcelain --untracked-files=no)" ] && [ "${RF_ALLOW_DIRTY:-0}" != 1 ]; then
    echo "build.sh: the working tree has uncommitted changes:" >&2
    git status --short --untracked-files=no >&2
    echo "build.sh: commit them first (or RF_ALLOW_DIRTY=1 for a test build)" >&2
    exit 1
fi
cpu=${RF_CPU:-x86-64-v3}
target=${RF_TARGET_DIR:-target/$cpu}
export RUSTFLAGS="-C target-cpu=$cpu"
git_rev=$(git describe --always --dirty --abbrev=12)   # the tree that was checked above
cargo build --release --bin rfmd --target-dir "$target"
mkdir -p hpc/bin
cp "$target/release/rfmd" "hpc/bin/rfmd-$cpu"
ln -sf "rfmd-$cpu" hpc/bin/rfmd
sha=$(sha256sum "hpc/bin/rfmd-$cpu" | cut -c1-64)
cat >"hpc/bin/rfmd-$cpu.provenance.json" <<EOF
{
 "git": "$git_rev",
 "rustc": "$(rustc -V)",
 "cargo": "$(cargo -V)",
 "rustflags": "$RUSTFLAGS",
 "date": "$(date -Is)",
 "host": "$(hostname)",
 "binary": "hpc/bin/rfmd-$cpu",
 "sha256": "$sha"
}
EOF
echo "build.sh: hpc/bin/rfmd -> rfmd-$cpu ($git_rev, sha256 ${sha:0:12}), hpc/bin/rfmd-$cpu.provenance.json"
