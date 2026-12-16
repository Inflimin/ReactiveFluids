#!/bin/bash
# DelftBlue job array: each element runs RUNS_PER_JOB single-threaded rfmd runs on
# as many cores. Submit with hpc/submit.sh, which sets --array and the variables.
#
# CHECK BEFORE THE FIRST SUBMISSION (cluster-specific, not verified from here):
#  * --account: yours from `sacctmgr show assoc user=$USER format=account`
#    (research-<faculty>-<department> or education-...);
#  * --partition: compute-p1 (48 cores) or compute-p2 (64 cores) and its wall-time limit;
#  * whether sbatch may be called from a compute node (used to resubmit).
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
RUNS_PER_JOB=${RUNS_PER_JOB:-$SLURM_CPUS_PER_TASK}
MAX_RESUBMIT=${MAX_RESUBMIT:-12}
RESUBMIT=${RESUBMIT:-0}
first=$(( SLURM_ARRAY_TASK_ID * RUNS_PER_JOB ))
echo "$(date -Is) $(hostname) job $SLURM_ARRAY_JOB_ID[$SLURM_ARRAY_TASK_ID] runs $first.. resubmit $RESUBMIT"
"$REPO/hpc/run_tasks.sh" "$CAMPAIGN/tasks.txt" "$first" "$RUNS_PER_JOB" "$SLURM_CPUS_PER_TASK" &
wpid=$!
trap 'kill -USR1 $wpid' USR1 TERM
while :; do wait $wpid; rc=$?; kill -0 $wpid 2>/dev/null || break; done
echo "$(date -Is) worker exit $rc"
if [ "$rc" = 3 ] && [ "$RESUBMIT" -lt "$MAX_RESUBMIT" ]; then
    sbatch --array="$SLURM_ARRAY_TASK_ID" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
        --export=ALL,RESUBMIT=$((RESUBMIT + 1)) "$REPO/hpc/delftblue.sbatch"
fi
python3 "$REPO/hpc/status.py" "$CAMPAIGN" || true
exit "$rc"
