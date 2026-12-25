#!/bin/bash
# Analyse a finished campaign and pack the compact results into one archive.
#
#   hpc/analyse_campaign.sh CAMPAIGN_DIR [OUT_DIR]
#
# For every run with out/summary.json: tools/analyse.py --json (one file per
# run), then tools/aggregate.py per campaign group (replicas pooled), and
# tools/hex.py --json on every run that wrote HEX profiles. OUT_DIR (default
# CAMPAIGN_DIR/analysis) receives
#
#   runs/<group>/<run>.json      analyse.py result of each run
#   pooled/<group>/*.{csv,json}  aggregate.py result per (group, member, grid)
#   hex/<group>/<run>.json       hex.py result of each HEX run
#   inputs/, summaries/          input.json and summary.json of every run
#   campaign.json, status.csv, packing.json, logs/*.log
#
# and OUT_DIR.tar.gz next to it (a few MB, no trajectories). The analysis is
# CPU-bound for some minutes: run it on a compute node, e.g.
#
#   srun --account=ACCOUNT --partition=compute-p1 --ntasks=1 --cpus-per-task=8 \
#        --mem-per-cpu=2G --time=01:00:00 hpc/analyse_campaign.sh CAMPAIGN_DIR
#
# (DelftBlue refuses srun without --ntasks and --mem-per-cpu.)
#
# Runs without summary.json are skipped and listed in logs/skipped.txt.
# PARALLEL (default: SLURM_CPUS_PER_TASK, else 4) analyse.py processes run at once.
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: analyse_campaign.sh CAMPAIGN_DIR [OUT_DIR]" >&2; exit 2; }
camp=$(cd "$1" && pwd)
out=${2:-$camp/analysis}
repo=$(cd "$(dirname "$0")/.." && pwd)
par=${PARALLEL:-${SLURM_CPUS_PER_TASK:-4}}
# Not `python3 -I`: it ignores PYTHONPATH, which is how environment modules
# (DelftBlue: module load 2026 cpu python py-numpy) provide numpy. -P (Python
# >= 3.11) still keeps the current directory off sys.path.
if python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then py=(python3 -P); else py=(python3); fi
"${py[@]}" -c "import numpy" 2>/dev/null || {
    echo "analyse_campaign: python3 has no numpy; load it before submitting (on DelftBlue: module load 2026 cpu python py-numpy)" >&2; exit 1; }
mkdir -p "$out"/{runs,pooled,hex,inputs,summaries,logs}
: >"$out/logs/skipped.txt"

# Run directories in task order; their group is the parent directory's name.
mapfile -t dirs <"$camp/tasks.txt"
todo=()
for d in "${dirs[@]}"; do
    g=$(basename "$(dirname "$d")"); r=$(basename "$d")
    mkdir -p "$out/inputs/$g" "$out/summaries/$g" "$out/runs/$g"
    cp "$d/input.json" "$out/inputs/$g/$r.json"
    if [ -f "$d/out/summary.json" ]; then
        cp "$d/out/summary.json" "$out/summaries/$g/$r.json"
        todo+=("$d")
    else
        echo "$d" >>"$out/logs/skipped.txt"
    fi
done
echo "analyse_campaign: ${#todo[@]} runs with a summary, $(wc -l <"$out/logs/skipped.txt") skipped; $par at a time"

# 1. analyse.py per run (independent, so in parallel).
pycmd="${py[*]}"   # the sh -c below sees no bash arrays; the words contain no spaces
export repo out pycmd
printf '%s\n' "${todo[@]}" | xargs -P "$par" -I{} sh -c '
    d=$1; g=$(basename "$(dirname "$d")"); r=$(basename "$d")
    $pycmd "$repo/tools/analyse.py" "$d/out" --json "$out/runs/$g/$r.json" \
        >"$out/runs/$g/$r.txt" 2>&1 || echo "analyse.py failed: $d" >>"$out/logs/errors.txt"' _ {}

# 2. aggregate.py per group, from the per-run JSON files.
for gdir in "$out"/runs/*/; do
    g=$(basename "$gdir")
    ls "$gdir"*.json >/dev/null 2>&1 || continue
    "${py[@]}" "$repo/tools/aggregate.py" "$gdir"*.json --outdir "$out/pooled/$g" \
        >"$out/logs/aggregate_$g.log" 2>&1 || echo "aggregate.py failed: $g" >>"$out/logs/errors.txt"
done

# 3. hex.py on every run with HEX profiles.
for d in "${todo[@]}"; do
    [ -f "$d/out/profiles.json" ] || continue
    g=$(basename "$(dirname "$d")"); r=$(basename "$d")
    mkdir -p "$out/hex/$g"
    "${py[@]}" "$repo/tools/hex.py" "$d/out" --json "$out/hex/$g/$r.json" \
        >"$out/hex/$g/$r.txt" 2>&1 || echo "hex.py failed: $d" >>"$out/logs/errors.txt"
done

# 4. Campaign metadata and the archive.
"${py[@]}" "$repo/hpc/status.py" "$camp" >"$out/logs/status.log" 2>&1
for f in campaign.json status.csv packing.json sbatch_opts; do
    [ -f "$camp/$f" ] && cp "$camp/$f" "$out/"
done
git -C "$repo" describe --always --dirty >"$out/logs/analysis_git.txt"
tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
echo "analyse_campaign: errors: $(cat "$out/logs/errors.txt" 2>/dev/null | wc -l); archive $out.tar.gz ($(du -h "$out.tar.gz" | cut -f1))"
