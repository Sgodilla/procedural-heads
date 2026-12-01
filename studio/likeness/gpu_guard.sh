#!/bin/bash
# gpu_guard.sh CMD... -- run one GPU job under the laptop lock, and only while >= 5000 MB GPU memory and >= 3 GiB
# system RAM are free. Waits (up to ~4 h) without holding the lock; takes the lock, re-checks, and runs. Exit 75 if
# it gives up. LK_RSS_LIMIT_KB (optional) kills the job if its resident memory passes the limit (9 GB per Blender).
LOCK=${CHARGEN_GPU_LOCK}
ready() {
  local FREE MEMK
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  MEMK=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  [ "$FREE" -ge 5000 ] && [ "$MEMK" -ge 3145728 ] && return 0
  echo "gpu_guard: waiting (GPU free $FREE MB, RAM available $((MEMK / 1024)) MB) $(date +%T)" >&2
  return 1
}
export -f ready
for i in $(seq 1 1440); do
  if ready; then
    flock $LOCK bash -c '
      ready || exit 75
      "$@" &
      PID=$!
      if [ -n "$LK_RSS_LIMIT_KB" ]; then
        while kill -0 $PID 2>/dev/null; do
          RSS=$(ps -o rss= -p $PID 2>/dev/null | tr -d " ")
          if [ -n "$RSS" ] && [ "$RSS" -gt "$LK_RSS_LIMIT_KB" ]; then echo "gpu_guard: RSS $RSS kB over limit, killing $PID" >&2; kill $PID; fi
          python3 -c "import time; time.sleep(3)"
        done
      fi
      wait $PID' gpu_guard "$@"
    rc=$?
    [ $rc != 75 ] && exit $rc
  fi
  python3 -c "import time; time.sleep(10)"
done
echo "gpu_guard: gave up waiting" >&2
exit 75
