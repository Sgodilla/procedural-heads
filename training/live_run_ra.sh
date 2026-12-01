#!/bin/bash
# train1 Round A live: one batch of live episodes on the laptop (the v3 script with the tree as a parameter and its own
# folders; no network inside; nice 19; my own Blender watched for memory).
#   TREE=<worktree> STAGE=<stage root> [REPLAY=<file>] [CHECK_ONLY=1] bash live_run_ra.sh <batch dir> <out dir> <policy name>
#   The final step after each hand-in stays (the tree refuses a Round A build without it; it makes the final front picture). It builds the
#   person once more in a second Blender: about 4-5 GiB on top of the build's 7-9 GiB, so nothing else heavy may run on the laptop beside it.
# The caller holds the shared laptop lock: flock ${CHARGEN_GPU_LOCK} bash live_run_ra.sh ...
set -uo pipefail
B=$1; O=$2; POLICY=$3
P=/data/chargen_data/agent_tmp/train1/live_ra
C=/data/chargen_data/agent_tmp/train1/code_ra
STAGE=${STAGE:?set STAGE to the stage root of the batch}
export TRAIN1_TREE=${TREE:?set TREE to the worktree the training data was built with}
[ -f "$TRAIN1_TREE/runner/r3a_dataset_job.py" ] || { echo "no runner in $TRAIN1_TREE"; exit 2; }
mkdir -p $P/tmp $P/spool $O
export BLENDER_USER_RESOURCES=/data/chargen_data/agent_tmp/train1/live/bl_profile TMPDIR=$P/tmp XDG_CACHE_HOME=$P/tmp/xdg_cache CUDA_CACHE_PATH=$P/tmp/cuda_cache
export CHARGEN_BLENDER=${CHARGEN_BLENDER}
export PYTHONDONTWRITEBYTECODE=1 CHARGEN_BOX_LOCK=$P/tmp/train1-episode.lock
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS R2_INPUTS R2_INPUTS_PIN R2_INPUTS_MODE CHARGEN_BOX CHARGEN_BOX_TEMPLATE
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
export CHARGEN_MEASURE_PYTHON=~/venvs/chargen-tools/bin/python
export CHARGEN_MEASURE_ASSETS=${CHARGEN_REPO}/assets
export CHARGEN_HAIR_STORE=/data/chargen_data/metahuman/hair2_work/store CHARGEN_HAIR_LANE=all
export CHARGEN_EXPR_BASIS=${EXPR_BASIS:-/data/chargen_data/agent_tmp/expr/basis/expr_basis_v1}      # the production run's (rounda/roundb/prod_env.sh)
SB=$(mktemp -d -p $P/tmp sess-XXXXXX)
export CHARGEN_SESSION_BASE=$SB
echo "live job $(basename $B) start $(date '+%F %T %Z') tree $(git -C $TRAIN1_TREE rev-parse --short HEAD 2>/dev/null) session base $SB"
rm -f $O/mem.log.stop
bash $C/memwatch.sh "agent_tmp/train1/live_ra/" 9 3 $O/mem.log &
cd $P/tmp
nice -n 19 unshare -n --map-user=$(id -u) --map-group=$(id -g) ~/venvs/chargen-model/bin/python -I -B \
    $C/live_job.py --batch $B --out $O --stage-root $STAGE --spool $P/spool --policy "$POLICY" ${CHECK_ONLY:+--check-only} ${REPLAY:+--replay $REPLAY} ${SCRIPTED:+--scripted}
rc=$?
touch $O/mem.log.stop; wait
case "$SB" in "$P"/tmp/sess-??????) ;; *) echo "the session base is not $P/tmp/sess-XXXXXX: kept"; exit $rc;; esac
[ -d "$SB" ] && [ ! -L "$SB" ] || { echo "the session base is not a folder: kept"; exit $rc; }
echo "session base before removal: $(find "$SB" -type f | wc -l) files, $(find "$SB" -type s | wc -l) sockets"
rm -rf "$SB"
echo "live job $(basename $B) end $(date '+%F %T %Z') rc $rc"
exit $rc
