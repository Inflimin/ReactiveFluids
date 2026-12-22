#!/bin/bash
# Worker: run a slice of a campaign's task list, one single-threaded rfmd per core.
#
#   run_tasks.sh TASKLIST FIRST COUNT [PARALLEL]
#
# TASKLIST has one run directory per line (each holding input.json). Lines
# FIRST .. FIRST+COUNT-1 (0-based) run as a queue, PARALLEL at a time (default
# COUNT): whenever a run ends, the next one starts. A run continues from its
# checkpoint if one exists. On SIGUSR1/SIGTERM every running rfmd gets SIGUSR1,
# writes its checkpoint and exits with code 3, and no further run starts.
#
# Per run (directory d):
#   * d/DONE exists     -> skipped (finished earlier).
#   * d/.lock is held   -> skipped with a message: another worker runs it
#                          (flock; counts as neither failed nor unfinished).
#   * otherwise a launcher takes the lock and holds it until all the
#     bookkeeping below is written, so no two workers ever run or record the
#     same directory at once. It appends a launch record (time, host, Slurm
#     ids, sha256 of rfmd) to d/launches.jsonl and "=== launch TIME HOST ==="
#     to d/stderr.log, runs `rfmd input.json` in d, appends an exit record
#     (rc, outcome) to d/launches.jsonl, and then
#       rc 0                          -> touch d/DONE (and remove d/FAILED);
#       rc 3, or 137/138/143 after a
#       stop signal                   -> unfinished (resumes from the checkpoint);
#       any other rc                  -> d/FAILED (rc, date, host), reported on stderr.
#     A FAILED run is retried by the next worker that reaches it (the launch
#     removes d/FAILED, so FAILED always describes the latest launch).
#
# Exit status: 3 if any run is unfinished (resubmit), else 1 if any run
# FAILED, else 0 (every run DONE, or busy in another worker).
#
# Needs bash >= 4.3 and flock (util-linux). With bash >= 5.1 patch 10 the
# worker waits with `wait -n -p`; with older bash it polls its launchers every
# second with `kill -0` instead. Patch 10 matters: before it, a `wait -n`
# interrupted by a trapped signal (our USR1/TERM forward) breaks every later
# `wait -n`, and the worker spins forever (seen on DelftBlue, bash 5.1.8 of
# RHEL 9). As a second guard, a `wait -n` that returns without naming a child
# and without a signal switches the worker to polling. RF_WAIT_POLL=1 forces
# the polling path, RF_WAIT_POLL=0 forces `wait -n`.
# RFMD overrides the binary (default hpc/bin/rfmd).
set -uo pipefail

if [ $# -lt 3 ]; then
    echo "usage: run_tasks.sh TASKLIST FIRST COUNT [PARALLEL]" >&2
    exit 2
fi
list=$1; first=$2; count=$3; par=${4:-$count}
here=$(cd "$(dirname "$0")" && pwd)
bin=${RFMD:-$here/bin/rfmd}
command -v flock >/dev/null || { echo "run_tasks: flock not found" >&2; exit 1; }
[ -x "$bin" ] || { echo "run_tasks: no executable $bin (run hpc/build.sh)" >&2; exit 1; }
bin=$(cd "$(dirname "$bin")" && pwd)/$(basename "$bin")   # launchers cd into the run directory
bin_sha=$(sha256sum "$bin" | cut -c1-64)
host=$(hostname)
case ${RF_WAIT_POLL:-} in
    1) poll=1 ;;
    0) poll=0 ;;   # force `wait -n` (tests of the guard below)
    *) poll=$(( BASH_VERSINFO[0] * 10000 + BASH_VERSINFO[1] * 100 + BASH_VERSINFO[2] < 50110 )) ;;
esac
dirs=()
[ "$count" -gt 0 ] && mapfile -t dirs < <(sed -n "$((first + 1)),$((first + count))p" "$list")

readonly BUSY=75            # launcher exit: the directory is locked by another worker
readonly ALREADY_DONE=76    # launcher exit: DONE appeared before we got the lock
declare -A dir_of=()        # launcher pid -> run directory, for the runs still going
stopping=0; running=0; seq=0
n_done=0; n_unfinished=0; n_failed=0; n_busy=0

forward() {
    stopping=1
    echo "run_tasks: stopping ${#dir_of[@]} runs" >&2
    [ ${#dir_of[@]} -gt 0 ] && kill -USR1 "${!dir_of[@]}" 2>/dev/null
}
trap forward USR1 TERM

now() { date -Is; }

# classify RC STOPPED: done, unfinished or failed.
classify() {
    case $1 in
        0) echo done ;;
        3) echo unfinished ;;
        137|138|143) if [ "$2" = 1 ]; then echo unfinished; else echo failed; fi ;;
        *) echo failed ;;
    esac
}

# Optional Slurm fields of a launch record, as `,"key":"value"` pairs.
slurm_fields() {
    local k v out=
    for k in SLURM_JOB_ID SLURM_ARRAY_JOB_ID SLURM_ARRAY_TASK_ID; do
        v=${!k:-}
        [ -n "$v" ] && out+=",\"${k,,}\":\"$v\""
    done
    printf '%s' "$out"
}

# launcher DIR ID: run in a background subshell with DIR/.lock open on fd 9.
# Runs rfmd in DIR and writes all records while holding the lock; forwards
# USR1/TERM to rfmd; exits with rfmd's code (or BUSY / ALREADY_DONE).
launcher() {
    local d=$1 id=$2 t rc outcome child= stopped=0
    flock -n 9 || exit $BUSY
    cd "$d" || exit 1
    [ -f DONE ] && exit $ALREADY_DONE   # finished by another worker meanwhile
    rm -f FAILED
    # Trap first, so a stop that arrives while the launch is recorded is not lost.
    trap 'stopped=1; [ -n "$child" ] && kill -USR1 "$child" 2>/dev/null' USR1 TERM
    t=$(now)
    printf '{"event":"launch","id":"%s","time":"%s","host":"%s"%s,"rfmd":"%s","rfmd_sha256":"%s"}\n' \
        "$id" "$t" "$host" "$(slurm_fields)" "$bin" "$bin_sha" >>launches.jsonl
    echo "=== launch $t $host ===" >>stderr.log
    "$bin" input.json >>stdout.log 2>>stderr.log &
    child=$!
    [ "$stopped" = 1 ] && kill -USR1 "$child" 2>/dev/null   # signal came before child=$!
    # `wait` returns early (rc > 128) when a trapped signal arrives, so wait
    # until rfmd is gone; the last `wait` returns its own status (bash keeps
    # it once the child is reaped; 127 means it was already handed out).
    rc=0
    while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done
    wait "$child"; t=$?; [ "$t" != 127 ] && rc=$t
    outcome=$(classify "$rc" "$stopped")
    printf '{"event":"exit","id":"%s","time":"%s","host":"%s","rc":%d,"outcome":"%s"}\n' \
        "$id" "$(now)" "$host" "$rc" "$outcome" >>launches.jsonl
    case $outcome in
        done) touch DONE ;;
        failed) printf 'rc=%d\ndate=%s\nhost=%s\n' "$rc" "$(now)" "$host" >FAILED ;;
    esac
    exit "$rc"
}

# Start run directory $1 (or count it as DONE / FAILED without starting it).
launch() {
    local d=$1
    if [ -f "$d/DONE" ]; then n_done=$((n_done + 1)); return; fi
    if [ ! -f "$d/input.json" ]; then
        echo "run_tasks: $d: no input.json" >&2
        [ -d "$d" ] && printf 'rc=none (no input.json)\ndate=%s\nhost=%s\n' "$(now)" "$host" >"$d/FAILED"
        n_failed=$((n_failed + 1)); return
    fi
    seq=$((seq + 1))
    ( launcher "$d" "$host:$$:$seq" ) 9>"$d/.lock" &
    dir_of[$!]=$d; running=$((running + 1))
}

# Wait for any launcher to end; set reaped_pid and reaped_rc.
wait_any() {
    local p rc
    reaped_pid=
    while [ -z "$reaped_pid" ]; do
        if [ "$poll" = 0 ]; then
            p=
            wait -n -p p "${!dir_of[@]}"; rc=$?
            if [ -n "${p:-}" ]; then
                reaped_pid=$p; reaped_rc=$rc
            elif [ "$rc" -le 128 ]; then
                # Neither a child nor a trapped signal (rc > 128, wait again):
                # this bash's `wait -n` is broken, so poll from now on.
                echo "run_tasks: wait -n returned $rc without a child; polling instead" >&2
                poll=1
            fi
        else
            for p in "${!dir_of[@]}"; do
                if ! kill -0 "$p" 2>/dev/null; then
                    wait "$p"; reaped_rc=$?; reaped_pid=$p; break
                fi
            done
            # `wait` on a background sleep lets a trapped signal through at once.
            [ -z "$reaped_pid" ] && { sleep 1 & wait $! 2>/dev/null; }
        fi
    done
}

# Reap one launcher and count its run.
reap() {
    local pid rc d
    wait_any
    pid=$reaped_pid; rc=$reaped_rc; d=${dir_of[$pid]}
    unset "dir_of[$pid]"; running=$((running - 1))
    case $rc in
        "$BUSY") echo "run_tasks: $d is locked by another worker, skipped" >&2
                 n_busy=$((n_busy + 1)); return ;;
        "$ALREADY_DONE") n_done=$((n_done + 1)); return ;;
    esac
    case $(classify "$rc" "$stopping") in
        done) n_done=$((n_done + 1)) ;;
        unfinished) n_unfinished=$((n_unfinished + 1)) ;;
        failed) echo "run_tasks: $d FAILED (rc $rc), see $d/stderr.log" >&2
                n_failed=$((n_failed + 1)) ;;
    esac
}

for i in "${!dirs[@]}"; do
    [ "$running" -ge "$par" ] && reap
    if [ "$stopping" = 1 ]; then
        # Runs not started because of the stop are unfinished unless DONE.
        for d in "${dirs[@]:i}"; do
            if [ -f "$d/DONE" ]; then n_done=$((n_done + 1)); else n_unfinished=$((n_unfinished + 1)); fi
        done
        break
    fi
    launch "${dirs[i]}"
done
while [ "$running" -gt 0 ]; do reap; done

echo "run_tasks: done $n_done, unfinished $n_unfinished, FAILED $n_failed, busy $n_busy of ${#dirs[@]}" >&2
if [ "$n_unfinished" -gt 0 ]; then exit 3; fi
if [ "$n_failed" -gt 0 ]; then exit 1; fi
exit 0
