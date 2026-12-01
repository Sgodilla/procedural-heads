#!/bin/bash
# train1 v2: watch MY Blender only (pattern = my live folder). bash memwatch.sh PATTERN RSS_LIMIT_GIB MIN_FREE_GIB LOG
# (the build agent's tools/memwatch.sh with my pattern). Every 3 s: each process named "blender" whose arguments hold
# PATTERN is logged and is stopped (TERM) when it is over RSS_LIMIT_GIB or MemAvailable is under MIN_FREE_GIB.
PAT=$1; LIM=$2; MINFREE=$3; LOG=$4
while [ ! -e $LOG.stop ]; do
  free=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo)
  ps -eo pid=,comm=,args= | awk -v pat="$PAT" '$2=="blender" && index($0, pat) {print $1}' | while read pid; do
    rss=$(awk '/VmRSS/ {printf "%.2f", $2/1048576}' /proc/$pid/status 2>/dev/null)
    [ -z "$rss" ] && continue
    echo "$(date +%T) $pid rss $rss free $free" >> $LOG
    if awk -v r="$rss" -v l="$LIM" -v f="$free" -v m="$MINFREE" 'BEGIN {exit !(r > l || f < m)}'; then
      echo "$(date +%T) KILL $pid (rss $rss > $LIM or free $free < $MINFREE)" >> $LOG
      kill -TERM $pid
    fi
  done
  sleep 3
done
