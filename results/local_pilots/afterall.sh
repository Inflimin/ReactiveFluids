#!/bin/bash
# afterall.sh "PID PID ..." CMD...: run CMD once all listed processes have exited.
pids=$1; shift
for p in $pids; do while kill -0 "$p" 2>/dev/null; do sleep 20; done; done
exec "$@"
