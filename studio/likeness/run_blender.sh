#!/bin/bash
# run_blender.sh JOB.json LOG -- one Blender job under the laptop lock with the GPU/RAM guards and a 9 GB RSS cap
JOB=$1; LOG=$2
BL=${CHARGEN_BLENDER}
HERE=${CHARGEN_STUDIO}/likeness
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH BLENDER_USER_RESOURCES=/data/chargen_data/agent_tmp/studio/likeness/blender_profile \
LK_RSS_LIMIT_KB=9000000 exec $HERE/gpu_guard.sh $BL -b --factory-startup --offline-mode -t 6 --python-exit-code 1 \
  -P $HERE/lk_render.py -- --spec $JOB > $LOG 2>&1
