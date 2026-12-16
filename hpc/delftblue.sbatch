#!/bin/bash
# DelftBlue job array: element k works through CAMPAIGN/elements/k.txt (made by
# hpc/pack.py, longest run first) on SLURM_CPUS_PER_TASK cores, one
# single-threaded rfmd per core; a core takes the next run as soon as it frees
# up. Submit with hpc/submit.sh, which sets --array, --cpus-per-task and the
# variables. A campaign without elements/ falls back to the old layout:
# element k runs lines k*RUNS_PER_JOB .. of tasks.txt.
#
# On the wall-time warning (USR1, 15 min before the limit) every run writes a
# checkpoint; the worker then exits 3 and this script resubmits the same
# element with the extra sbatch options saved in CAMPAIGN/sbatch_opts.
#
# CHECK BEFORE THE FIRST SUBMISSION (cluster-specific, NOT verified from here):
#  * --account: yours from `sacctmgr show assoc user=$USER format=account`
#    (research-<faculty>-<department> or education-...);
#  * --partition: compute-p1 (48 cores) or compute-p2 (64 cores) and its
#    wall-time limit (--time below must not exceed it);
#  * whether sbatch may be called from a compute node (used to resubmit;
#    if not, run hpc/resubmit.sh CAMPAIGN from a login node instead);
#  * bash on the compute nodes (run_tasks.sh polls on bash < 5.1) and whether
#    flock locks on the campaign file system are seen by all nodes.
#SBATCH --job-name=rfmd
#SBATCH --partition=compute-p2
#SBATCH --account=research-FACULTY-DEPARTMENT
#SBATCH --mem-per-cpu=1G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=slurm-%A_%a.out
set -uo pipefail
: "${CAMPAIGN:?set CAMPAIGN (submit.sh exports it)}"
: "${REPO:?set REPO (submit.sh exports it)}"
MAX_RESUBMIT=${MAX_RESUBMIT:-12}
RESUBMIT=${RESUBMIT:-0}
k=$SLURM_ARRAY_TASK_ID
if [ -d "$CAMPAIGN/elements" ]; then
    list="$CAMPAIGN/elements/$k.txt"; first=0
    [ -f "$list" ] || { echo "no element file $list (was the campaign repacked?)" >&2; exit 1; }
    count=$(grep -c . "$list")
else
    RUNS_PER_JOB=${RUNS_PER_JOB:-$SLURM_CPUS_PER_TASK}
    list="$CAMPAIGN/tasks.txt"; first=$(( k * RUNS_PER_JOB )); count=$RUNS_PER_JOB
fi
echo "$(date -Is) $(hostname) job ${SLURM_ARRAY_JOB_ID:-?}[$k]: $count runs of $list from line $first," \
     "$SLURM_CPUS_PER_TASK cores, resubmit $RESUBMIT"
"$REPO/hpc/run_tasks.sh" "$list" "$first" "$count" "$SLURM_CPUS_PER_TASK" &
wpid=$!
trap 'kill -USR1 $wpid' USR1 TERM
# `wait` returns early (rc > 128) when a trapped signal arrives, so wait until
# the worker is gone; the last `wait` returns its own status (127: already
# handed out by the loop).
rc=0
while kill -0 $wpid 2>/dev/null; do wait $wpid; rc=$?; done
wait $wpid; st=$?; [ "$st" != 127 ] && rc=$st
echo "$(date -Is) worker exit $rc"
if [ "$rc" = 3 ] && [ "$RESUBMIT" -lt "$MAX_RESUBMIT" ]; then
    opts=()
    [ -f "$CAMPAIGN/sbatch_opts" ] && mapfile -t opts <"$CAMPAIGN/sbatch_opts"
    sbatch --array="$k" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
        --export=ALL,RESUBMIT=$((RESUBMIT + 1)) ${opts[@]+"${opts[@]}"} "$REPO/hpc/delftblue.sbatch"
fi
python3 -I "$REPO/hpc/status.py" "$CAMPAIGN" || true
exit "$rc"
