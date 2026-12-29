#!/bin/bash
# after.sh PID CMD...: run CMD once process PID has exited.
pid=$1; shift
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
exec "$@"
