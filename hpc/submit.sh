#!/bin/bash
# Submit a campaign made by hpc/make_campaign.py:
#
#   hpc/submit.sh CAMPAIGN_DIR [CORES] [extra sbatch options...]
#
# CORES (default 16) is the number of cores per array element
# (--cpus-per-task). If CAMPAIGN/elements/ does not exist yet, hpc/pack.py
# packs the runs into elements for CORES cores first (set RF_US to pass a
# measured --us). The array is 0..E-1 for E element files, unless the extra
# options give --array (e.g. --array=0 for a pilot element).
#
# The extra options except --array are saved, one per line, in
# CAMPAIGN/sbatch_opts; delftblue.sbatch and hpc/resubmit.sh reuse them when
# they resubmit (so --account, --time, ... carry over), and pack.py/cost.py
# read --time from there. A later submit.sh replaces the file only when it is
# given extra options of its own.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: submit.sh CAMPAIGN_DIR [CORES] [sbatch options...]" >&2; exit 2; }
camp=$(cd "$1" && pwd); shift
cores=16
if [ $# -ge 1 ] && [[ $1 =~ ^[0-9]+$ ]]; then cores=$1; shift; fi
repo=$(cd "$(dirname "$0")/.." && pwd)
[ -x "$repo/hpc/bin/rfmd" ] || { echo "submit.sh: run hpc/build.sh first" >&2; exit 1; }

# Split the extra options into --array (this submission only) and the rest.
array=; opts=()
while [ $# -gt 0 ]; do
    case $1 in
        --array=*) array=${1#--array=} ;;
        --array|-a) array=$2; shift ;;
        -a*) array=${1#-a} ;;
        *) opts+=("$1") ;;
    esac
    shift
done
if [ ${#opts[@]} -gt 0 ]; then printf '%s\n' "${opts[@]}" >"$camp/sbatch_opts"; fi

if [ ! -d "$camp/elements" ]; then
    python3 -I "$repo/hpc/pack.py" "$camp" --cores "$cores" ${RF_US:+--us "$RF_US"}
fi
packed=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["cores"])' "$camp/packing.json")
if [ "$packed" != "$cores" ]; then
    echo "submit.sh: elements/ was packed for $packed cores, not $cores (repack with hpc/pack.py --force)" >&2
    exit 1
fi
n=$(find "$camp/elements" -maxdepth 1 -name '[0-9]*.txt' | wc -l)
array=${array:-0-$((n - 1))}
saved=()
[ -f "$camp/sbatch_opts" ] && mapfile -t saved <"$camp/sbatch_opts"
echo "$(grep -c . "$camp/tasks.txt") runs in $n elements of $cores cores; submitting --array=$array"
sbatch --array="$array" --cpus-per-task="$cores" \
    --export=ALL,CAMPAIGN="$camp",REPO="$repo" ${saved[@]+"${saved[@]}"} "$repo/hpc/delftblue.sbatch"
