#!/bin/bash
# Resubmit the array elements of a campaign that still hold unfinished runs:
#
#   hpc/resubmit.sh CAMPAIGN_DIR [extra sbatch options...]
#
# Submits exactly the indices printed by `hpc/status.py --unfinished-elements`
# (elements with a run that is neither DONE nor FAILED), with the cores of
# CAMPAIGN/packing.json and the sbatch options saved by submit.sh in
# CAMPAIGN/sbatch_opts (plus any given here, for this submission only).
# Use it after fixing FAILED runs (delete their FAILED file or leave it: a
# launch retries them anyway, but status.py does not count an element whose
# only open runs are FAILED as unfinished; pass --array yourself then), when
# an element hit MAX_RESUBMIT, or when sbatch cannot be called from a compute
# node (not verified on DelftBlue) so that delftblue.sbatch's own resubmit failed.
#
# Check `squeue -u $USER` first: an element that is still queued or running
# would be submitted twice. That is harmless for the results (a run directory
# is locked by the worker that runs it and the second worker skips it), but
# the duplicate element is charged for as long as its runs take.
# The compute nodes' time limit is not verified from here either; see the
# header of delftblue.sbatch.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: resubmit.sh CAMPAIGN_DIR [sbatch options...]" >&2; exit 2; }
camp=$(cd "$1" && pwd); shift
repo=$(cd "$(dirname "$0")/.." && pwd)
todo=$(python3 -I "$repo/hpc/status.py" "$camp" --unfinished-elements)
if [ -z "$todo" ]; then echo "resubmit.sh: no unfinished elements in $camp"; exit 0; fi
cores=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["cores"])' "$camp/packing.json")
saved=()
[ -f "$camp/sbatch_opts" ] && mapfile -t saved <"$camp/sbatch_opts"
echo "resubmitting elements $todo ($cores cores each)"
sbatch --array="$todo" --cpus-per-task="$cores" \
    --export=ALL,CAMPAIGN="$camp",REPO="$repo" ${saved[@]+"${saved[@]}"} "$@" "$repo/hpc/delftblue.sbatch"
