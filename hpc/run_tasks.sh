#!/bin/bash
# Worker: run a slice of a campaign's task list, one single-threaded rfmd per core.
#
#   run_tasks.sh TASKLIST FIRST COUNT [PARALLEL]
#
# TASKLIST has one run directory per line (each holding input.json). Lines
# FIRST .. FIRST+COUNT-1 (0-based) run, PARALLEL at a time (default COUNT). A run
# continues from its checkpoint if one exists. On SIGUSR1/SIGTERM every child gets
# SIGUSR1, writes its checkpoint and exits with code 3.
# Exit status: 0 all runs complete; 3 some interrupted (resubmit); 1 an error.
set -uo pipefail
list=$1; first=$2; count=$3; par=${4:-$count}
here=$(cd "$(dirname "$0")" && pwd)
bin=${RFMD:-$here/bin/rfmd}
mapfile -t dirs < <(sed -n "$((first + 1)),$((first + count))p" "$list")
pids=(); stopping=0; status=0; running=0
declare -A dir_of
forward() { stopping=1; echo "run_tasks: stopping ${#pids[@]} runs"; kill -USR1 "${pids[@]}" 2>/dev/null; }
trap forward USR1 TERM
launch() {
    local d=$1
    [ -f "$d/DONE" ] && return
    ( cd "$d" && exec "$bin" input.json >>stdout.log 2>>stderr.log ) &
    pids+=($!); dir_of[$!]=$d; running=$((running + 1))
}
reap() {
    local pid rc
    while :; do wait -n -p pid; rc=$?; [ -n "${pid:-}" ] && break; done
    running=$((running - 1))
    case $rc in
        0) touch "${dir_of[$pid]}/DONE" ;;
        3) [ "$status" = 1 ] || status=3 ;;
        *) echo "run_tasks: ${dir_of[$pid]} failed ($rc)" >&2; status=1 ;;
    esac
}
for d in "${dirs[@]}"; do
    [ "$running" -ge "$par" ] && reap
    if [ "$stopping" = 1 ]; then [ "$status" = 1 ] || status=3; break; fi
    launch "$d"
done
while [ "$running" -gt 0 ]; do reap; done
exit $status
