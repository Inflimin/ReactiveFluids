#!/bin/bash
# End-to-end test of the campaign worker scripts on small runs (2-4 minutes on
# an idle-ish machine, at most 3 rfmd at a time):
#
#   RFMD=target/release/rfmd hpc/test_worker.sh [SCRATCH_DIR]
#
#   1. a stop (SIGUSR1) on a worker with one invalid task -> worker exit 3,
#      FAILED in the bad directory, checkpoints in the others; a second worker
#      finishes those with DONE (and exits 1: the bad run fails again), and
#      their series.bin equals that of an unbroken rfmd run of the same input;
#   2. two workers started at once on the same list (one with the polling
#      wait of bash < 5.1) -> each skips the directories the other has locked,
#      every run ends DONE, and series.bin equals an unbroken run;
#   3. status.py counts done/partial/pending/FAILED/locked and lists the
#      unfinished elements;
#   4. delftblue.sbatch as array element 0 with 2 cores runs a packed element
#      of 4 tiny runs to DONE (sbatch is a stub that only logs);
#   5. a stop of delftblue.sbatch -> exit 3 and a resubmit of the same element
#      with the options saved in sbatch_opts;
#   6. submit.sh and resubmit.sh with the sbatch stub: packing, saved options,
#      --array of the pilot and of the unfinished elements.
#
# RF_TEST_TIME sets Production.Time of the runs of tests 1-2 (default 300,
# about 10-30 s each). Exit status: number of failed checks.
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
: "${RFMD:?set RFMD to the rfmd binary to test}"
RFMD=$(cd "$(dirname "$RFMD")" && pwd)/$(basename "$RFMD"); export RFMD
scratch=${1:-$(mktemp -d)}
mkdir -p "$scratch"; scratch=$(cd "$scratch" && pwd)
T=${RF_TEST_TIME:-300}
fails=0

check() {   # check DESCRIPTION COMMAND...
    local what=$1; shift
    if "$@"; then echo "  ok    $what"; else echo "  FAIL  $what"; fails=$((fails + 1)); fi
}

# make_run DIR SEED TIME: a small RATTLE run (the input of tests/restart.rs).
make_run() {
    mkdir -p "$1"
    cat >"$1/input.json" <<EOF
{
 "Potential": {"eps_b": 9.2444, "sigma_b": 0.534539, "r_h": 0.85, "u_h": -0.09,
               "theta_max_deg": 27.0, "dtheta_deg": 3.0, "r_cut": 2.5},
 "Integrator": "Rattle",
 "N": 120, "Density": 0.05, "Temperature": 1.0, "Dimers": 12, "Seed": $2,
 "Dt": 2e-4,
 "Preparation": {"LangevinTime": 2.0},
 "Production": {"Time": $3, "Ensemble": "Nve", "RestoreEvery": 1.0},
 "Sampling": {"ObserveStride": 0.01, "SeriesStride": 0.1, "KineticsStride": 0.002,
              "MsdStride": 0.05, "ModesStride": 0.1, "Modes": [1], "Correlator": [8, 2, 8]},
 "Output": "out"
}
EOF
}

# reference DIR...: an unbroken rfmd run of each DIR's input in $scratch/ref/<name>.
reference() {
    local d
    for d in "$@"; do
        mkdir -p "$scratch/ref/$(basename "$d")"
        cp "$d/input.json" "$scratch/ref/$(basename "$d")/"
    done
    printf '%s\n' "$@" | xargs -n 1 basename | xargs -P 3 -I{} \
        sh -c 'cd "$1" && "$RFMD" input.json >/dev/null 2>&1' _ "$scratch/ref/{}"
}

same_series() { cmp -s "$1/out/series.bin" "$scratch/ref/$(basename "$1")/out/series.bin"; }
status_line() { python3 -I "$repo/hpc/status.py" "$1"; }
all_exist() { local f; for f in "$@"; do [ -e "$f" ] || return 1; done; }
none_exist() { local f; for f in "$@"; do [ ! -e "$f" ] || return 1; done; }

rm -rf "$scratch"/t1 "$scratch"/t2 "$scratch"/t4 "$scratch"/t5 "$scratch"/fakerepo "$scratch"/ref
echo "test_worker: scratch $scratch, rfmd $RFMD, bash $BASH_VERSION, Production.Time $T"

echo "1. stop with an invalid task, then continue"
t1=$scratch/t1
make_run "$t1/a" 1 "$T"; make_run "$t1/b" 2 "$T"; make_run "$t1/c" 3 "$T"; make_run "$t1/pending" 4 "$T"
mkdir -p "$t1/bad"; echo '{"N": "many"}' >"$t1/bad/input.json"
printf '%s\n' "$t1/a" "$t1/bad" "$t1/b" "$t1/c" "$t1/pending" >"$t1/tasks.txt"
mkdir -p "$t1/elements"
printf '%s\n' "$t1/a" "$t1/bad" >"$t1/elements/0.txt"
printf '%s\n' "$t1/b" "$t1/c" >"$t1/elements/1.txt"
printf '%s\n' "$t1/pending" >"$t1/elements/2.txt"
"$repo/hpc/run_tasks.sh" "$t1/tasks.txt" 0 4 3 2>"$t1/worker1.err" &
w=$!
sleep 6
check "status.py sees 3 runs locked while they run" \
    grep -q "locked 3" <(status_line "$t1")
kill -USR1 $w; wait $w; rc=$?
check "stopped worker exits 3 (got $rc)" [ "$rc" = 3 ]
check "FAILED in the bad directory" all_exist "$t1/bad/FAILED"
check "checkpoints, no DONE in the good directories" \
    all_exist "$t1"/{a,b,c}/out/checkpoint.json
check "  ... and no DONE" none_exist "$t1"/{a,b,c}/DONE "$t1/pending/out"
s=$(status_line "$t1"); echo "    status: $s"
check "status: partial 3, pending 1, FAILED 1" \
    grep -q "done 0 partial 3 pending 1 FAILED 1 locked 0" <<<"$s"
"$repo/hpc/run_tasks.sh" "$t1/tasks.txt" 0 4 3 2>"$t1/worker2.err"; rc=$?
check "second worker exits 1, the bad run failed again (got $rc)" [ "$rc" = 1 ]
check "DONE in a, b, c" all_exist "$t1"/{a,b,c}/DONE
check "launches.jsonl: two launches and two exits in a" \
    [ "$(grep -c '"event":"launch"' "$t1/a/launches.jsonl") $(grep -c '"event":"exit"' "$t1/a/launches.jsonl")" = "2 2" ]
check "stderr.log: two launch markers in a" [ "$(grep -c '^=== launch ' "$t1/a/stderr.log")" = 2 ]

echo "2. two workers on the same list"
t2=$scratch/t2
for s in 11 12 13 14; do make_run "$t2/r$s" "$s" "$T"; done
printf '%s\n' "$t2"/r1{1,2,3,4} >"$t2/tasks.txt"
"$repo/hpc/run_tasks.sh" "$t2/tasks.txt" 0 4 1 2>"$t2/workerA.err" & wa=$!
RF_WAIT_POLL=1 "$repo/hpc/run_tasks.sh" "$t2/tasks.txt" 0 4 1 2>"$t2/workerB.err" & wb=$!
wait $wa; ra=$?; wait $wb; rb=$?
check "both workers exit 0 (got $ra, $rb)" [ "$ra $rb" = "0 0" ]
check "some directory was skipped as locked" grep -q "locked by another worker" "$t2"/worker{A,B}.err
check "every run DONE" all_exist "$t2"/r1{1,2,3,4}/DONE
check "each run launched exactly once" \
    [ "$(cat "$t2"/r1{1,2,3,4}/launches.jsonl | grep -c '"event":"launch"')" = 4 ]
echo "    worker A: $(tail -n 1 "$t2/workerA.err")"
echo "    worker B: $(tail -n 1 "$t2/workerB.err")"

echo "   unbroken reference runs"
reference "$t1"/{a,b,c} "$t2"/r1{1,2,3,4}
for d in "$t1"/{a,b,c}; do check "$(basename "$d") (stopped and continued): series.bin equals the unbroken run" same_series "$d"; done
for d in "$t2"/r1{1,2,3,4}; do check "$(basename "$d") (two workers): series.bin equals the unbroken run" same_series "$d"; done

echo "3. status.py"
s=$(status_line "$t1"); echo "    status: $s"
check "status after the continuation: done 3, pending 1, FAILED 1" \
    grep -q "done 3 partial 0 pending 1 FAILED 1 locked 0" <<<"$s"
u=$(python3 -I "$repo/hpc/status.py" "$t1" --unfinished-elements)
check "unfinished elements: '2' (got '$u')" [ "$u" = 2 ]
s=$(status_line "$t2"); echo "    status: $s"
check "status of test 2: done 4" grep -q "done 4 partial 0 pending 0 FAILED 0 locked 0" <<<"$s"

# A Slurm stub: sbatch only appends its arguments to $scratch/sbatch.log.
mkdir -p "$scratch/stub"
printf '#!/bin/sh\necho "sbatch $*" >>"%s/sbatch.log"\necho 12345\n' "$scratch" >"$scratch/stub/sbatch"
chmod +x "$scratch/stub/sbatch"
rm -f "$scratch/sbatch.log"
slurm_env=(CAMPAIGN= REPO="$repo" SLURM_ARRAY_TASK_ID=0 SLURM_CPUS_PER_TASK=2
           SLURM_ARRAY_JOB_ID=999 SLURM_JOB_ID=1000 PATH="$scratch/stub:$PATH")

echo "4. delftblue.sbatch, element 0 of 2 cores, 4 tiny runs"
t4=$scratch/t4
for s in 21 22 23 24; do make_run "$t4/r$s" "$s" 60; done
printf '%s\n' "$t4"/r2{1,2,3,4} >"$t4/tasks.txt"
python3 -I "$repo/hpc/pack.py" "$t4" --cores 2 --elements 1 | sed 's/^/    /'
env "${slurm_env[@]}" CAMPAIGN="$t4" bash "$repo/hpc/delftblue.sbatch" >"$t4/slurm.out" 2>&1; rc=$?
sed 's/^/    /' "$t4/slurm.out"
check "batch script exits 0 (got $rc)" [ "$rc" = 0 ]
check "all 4 runs DONE" all_exist "$t4"/r2{1,2,3,4}/DONE
check "no resubmission" none_exist "$scratch/sbatch.log"
check "launch records carry the Slurm ids" grep -q '"slurm_array_job_id":"999","slurm_array_task_id":"0"' "$t4/r21/launches.jsonl"

echo "5. delftblue.sbatch stopped -> resubmit with the saved options"
t5=$scratch/t5
for s in 31 32; do make_run "$t5/r$s" "$s" "$T"; done
printf '%s\n' "$t5"/r3{1,2} >"$t5/tasks.txt"
printf '%s\n' --account=research-test --time=01:00:00 >"$t5/sbatch_opts"
python3 -I "$repo/hpc/pack.py" "$t5" --cores 2 --elements 1 | sed 's/^/    /'
env "${slurm_env[@]}" CAMPAIGN="$t5" bash "$repo/hpc/delftblue.sbatch" >"$t5/slurm.out" 2>&1 & b=$!
sleep 5; kill -USR1 $b; wait $b; rc=$?
sed 's/^/    /' "$t5/slurm.out"
check "batch script exits 3 (got $rc)" [ "$rc" = 3 ]
check "resubmitted element 0 with the saved options" \
    grep -q -- "--array=0 --cpus-per-task=2 --export=ALL,RESUBMIT=1 --account=research-test --time=01:00:00 $repo/hpc/delftblue.sbatch" "$scratch/sbatch.log"
cat "$scratch/sbatch.log" 2>/dev/null | sed 's/^/    /'

echo "6. submit.sh and resubmit.sh"
fake=$scratch/fakerepo
mkdir -p "$fake/hpc/bin"
cp "$repo"/hpc/*.sh "$repo"/hpc/*.py "$repo/hpc/delftblue.sbatch" "$fake/hpc/"
ln -sf "$RFMD" "$fake/hpc/bin/rfmd"
rm -f "$scratch/sbatch.log" "$t5/sbatch_opts"; rm -rf "$t5/elements" "$t5/packing.json"
PATH="$scratch/stub:$PATH" "$fake/hpc/submit.sh" "$t5" 2 --array=0 --account=research-x --time=2:00:00 | sed 's/^/    /'
check "sbatch_opts holds the options without --array" \
    [ "$(cat "$t5/sbatch_opts")" = "$(printf '%s\n' --account=research-x --time=2:00:00)" ]
check "pilot submission --array=0 with the saved options" \
    grep -q -- "--array=0 --cpus-per-task=2 --export=ALL,CAMPAIGN=$t5,REPO=$fake --account=research-x --time=2:00:00" "$scratch/sbatch.log"
PATH="$scratch/stub:$PATH" "$fake/hpc/resubmit.sh" "$t5" | sed 's/^/    /'
check "resubmit.sh submits the unfinished element 0" \
    grep -q -- "--array=0 --cpus-per-task=2 --export=ALL,CAMPAIGN=$t5,REPO=$fake --account=research-x --time=2:00:00" <(tail -n 1 "$scratch/sbatch.log")
cat "$scratch/sbatch.log" | sed 's/^/    /'

echo "test_worker: $fails failed check(s)"
exit "$fails"
