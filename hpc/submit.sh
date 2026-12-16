#!/bin/bash
# Submit a campaign made by hpc/make_campaign.py:
#   hpc/submit.sh CAMPAIGN_DIR [RUNS_PER_JOB] [extra sbatch options...]
# RUNS_PER_JOB (default 16) runs share one array element, one core each.
set -euo pipefail
camp=$(cd "$1" && pwd); per=${2:-16}; shift $(( $# >= 2 ? 2 : 1 ))
repo=$(cd "$(dirname "$0")/.." && pwd)
[ -x "$repo/hpc/bin/rfmd" ] || { echo "submit.sh: run hpc/build.sh first" >&2; exit 1; }
n=$(grep -c . "$camp/tasks.txt")
last=$(( (n + per - 1) / per - 1 ))
echo "$n runs -> array 0-$last, $per per element"
sbatch --array=0-"$last" --cpus-per-task="$per" \
    --export=ALL,CAMPAIGN="$camp",REPO="$repo",RUNS_PER_JOB="$per" "$@" "$repo/hpc/delftblue.sbatch"
