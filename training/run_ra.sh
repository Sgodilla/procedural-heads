#!/bin/bash
# train1 Round A on the training machine. One stage per call; state files under /root/train1/out_ra/state/.
#   run_ra.sh build                      every row of train + val + dev built once (no model): stops on any row over the limit
#   run_ra.sh bench                      2-minute speed and memory bench: checkpointing on / off for short rows / off for all
#   run_ra.sh train [train.py args]      the training run (detached by the caller); held-out sets: the train folder's val + dev
#   run_ra.sh driver [ckpt_driver args]  the checks of each numbered checkpoint, beside training (detached by the caller)
#   run_ra.sh gen TAG ADAPTER|- NSHARD SET...   next-step tests on whole sets -> out_ra/eval_<SET>_<TAG>/gen_{tuned|base}.s<i>.jsonl
#   run_ra.sh serve ADAPTER              the model server for the final live builds (127.0.0.1:8765)
set -uo pipefail
B=/root/train1; PY=/venv/main/bin/python; OUT=${OUT_DIR:-$B/out_ra}; CODE=$B/code_ra; DATA=$B/ra; M=/root/models/lfm3
TRAIN=${TRAIN_DIR:-$DATA/train}; DEV=${DEV_DIR:-$DATA/dev}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH
mkdir -p $OUT/state $B/logs; cd $B
stage=$1; shift
st() { echo "$2 $(date '+%F %T')" > $OUT/state/$1; }
HELD=(--eval-set dev=$DEV --sub-from dev)
case $stage in
  build)
    st build RUNNING; $PY -u $CODE/train.py --data $TRAIN --model $M --out $OUT "${HELD[@]}" --build-only && st build DONE || st build FAILED;;
  bench)
    st bench RUNNING; $PY -u $CODE/train.py --data $TRAIN --model $M --out $OUT/bench "${HELD[@]}" --bench 6,12 && st bench DONE || st bench FAILED;;
  train)
    st train RUNNING
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 60 >> $OUT/nvidia_smi.csv 2>&1 &
    SMI=$!
    $PY -u $CODE/train.py --data $TRAIN --model $M --out $OUT "${HELD[@]}" "$@"; rc=$?
    kill $SMI
    [ $rc = 0 ] && st train DONE || st train "FAILED rc $rc";;
  driver)
    st driver RUNNING
    $PY -u $CODE/ckpt_driver.py --out $OUT --model $M --dev $DEV --turns $DATA/ck_turns.json --py $PY "$@"; rc=$?
    [ $rc = 0 ] && st driver DONE || st driver "FAILED rc $rc";;
  gen)
    TAG=$1; AD=$2; NS=$3; shift 3
    name=tuned; args=(--adapter "$AD"); [ "$AD" = - ] && { name=base; args=(); }
    key=gen_${TAG}_$name
    st $key "RUNNING $*"
    bad=0
    for S in "$@"; do
      O=$OUT/eval_${S}_$TAG; mkdir -p $O; pids=()
      extra=(); [ -f $DATA/turns_$S.json ] && extra=(--turns $DATA/turns_$S.json)
      echo "== $(date '+%F %T') $key $S ($NS shards)"
      for i in $(seq 0 $((NS - 1))); do
        $PY -u $CODE/evalgen.py --data $DATA/$S --model $M --out $O/gen_$name.s$i.jsonl --shard $i/$NS "${args[@]}" "${extra[@]}" > $B/logs/${key}_$S.s$i.log 2>&1 &
        pids+=($!)
      done
      for p in "${pids[@]}"; do wait $p || bad=1; done
      echo "== $(date '+%F %T') $key $S done: $(cat $O/gen_$name.s*.jsonl | wc -l) turns, bad=$bad"
      st ${key}_$S "DONE bad=$bad"
    done
    [ $bad = 0 ] && st $key DONE || st $key FAILED;;
  serve)
    st serve "RUNNING $1"
    exec $PY -u $CODE/serve.py --model $M --adapter "$1" --port 8765 --cache $B/live_cache;;
  *) echo "unknown stage $stage"; exit 2;;
esac
