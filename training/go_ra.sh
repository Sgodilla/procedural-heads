#!/bin/bash
# train1 Round A: the laptop's steps of the real run, one per call, in this order. Nothing here runs by itself.
#   go_ra.sh check EXPORT          dry load of train + val + dev (every row through the real loader; exit 1 on any problem)
#   go_ra.sh prep EXPORT           the tars and the checkpoint turn list
#   go_ra.sh preflight BATCHES     the tree's scripted solver builds 14 development people on the laptop; the first 10 that fit its memory are the fixed people
#   go_ra.sh rent                  ONE RTX 5090 (only on the coordinator's word)
#   go_ra.sh setup                 code + python pins + model on the machine
#   go_ra.sh upload                the tars; unpacked under /root/train1/ra
#   go_ra.sh build | bench         on the machine, in the foreground of the ssh call
#   go_ra.sh train [extra args]    training, detached on the machine; then the driver, detached
#   go_ra.sh loops                 the two laptop loops (sync every 2 min, checkpoint checks), detached, with logs
#   go_ra.sh status                one screen: machine, state files, last step, cost
# RUN=ra1 by default. Tree of the live builds: TREE (default roundb_base; the commit the training data was built with).
set -uo pipefail
RUN=${RUN:-ra1}
T=/data/chargen_data/agent_tmp/train1; C=$T/code_ra; U=$T/up_$RUN; L=$T/live_ra
E_DEFAULT=/data/chargen_data/agent_tmp/r3b/export_out/ra1_final
TREE=${TREE:-${CHARGEN_TREE}}      # my own detached worktree at the commit the data run was built with
TREE_COMMIT=${TREE_COMMIT:-141b25696ce467831c0a7e923413bafd1a81efaf}
TABLE_SHA=${TABLE_SHA:-e4706096615538f837f2bc8f75381808734a1327e0bd43e581e0265b4acbc17f}
tree_ok() {       # the tree is at the data run's commit, clean, with the pinned face-reading table; else nothing that uses it runs
  [ "$(git -C $TREE rev-parse HEAD 2>/dev/null)" = "$TREE_COMMIT" ] || { echo "REFUSED: $TREE is not at $TREE_COMMIT"; exit 4; }
  [ -z "$(GIT_OPTIONAL_LOCKS=0 git -C $TREE status --porcelain)" ] || { echo "REFUSED: $TREE has local changes"; exit 4; }
  [ "$(sha256sum $TREE/scene_server/measure/data/readout_table_v1.json | cut -c1-64)" = "$TABLE_SHA" ] || { echo "REFUSED: the face-reading table of $TREE is not the pinned one"; exit 4; }
}
STAGE=${STAGE:-/data/chargen_data/agent_tmp/r3b/b/stage_rv6_dev}      # the re-made development block (solver 7721962c)
MESH=${MESH:-/data/chargen_data/agent_tmp/rounda/roundb/fr/mesh_ra_dev.npz}      # SEEN-FACE points (the old fit-point files are refused)
LOCK=${CHARGEN_GPU_LOCK}
VP=~/venvs/chargen-model/bin/python; BP=~/venvs/chargen-tools/bin/python
box() { $BP -I $C/box.py "$@"; }
bssh() { box ssh "$1"; }
stage=${1:?stage}; shift
case $stage in
  check)
    E=${1:-$E_DEFAULT}
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= nice -n 15 $VP -I -B $C/dryload.py \
      --model ~/models/lfm3-vl-2b --full-check ${FULL_CHECK:-500} --json $T/ra_prep/dryload_$RUN.json \
      $E/train/train.jsonl $E/train/val.jsonl $E/dev/val.jsonl ;;
  prep)
    E=${1:-$E_DEFAULT}
    mkdir -p $U
    bash $C/pack_ra.sh $E $U train dev
    python3 -I -B $C/make_ck_set.py --export $E/dev --out $U/ck_turns.json --short-per-kind ${CK_SHORT:-6} --builds ${CK_BUILDS:-10}
    echo "$E" > $U/export_root; ls -la $U | tail -n +2 ;;
  preflight)        # go_ra.sh preflight BATCHES_DIR [check]   (BATCHES_DIR: my own unpacked copy of the block's packed batches)
                    # The tree's own scripted solver builds the first ${N_CAND:-14} development people (hash order, only people the true-head table
                    # holds) on the laptop under the shared lock: no model, no machine, about 7 min each. The first ${N_PEOPLE:-10} whose build
                    # runs through (hand-in and final step) become the fixed people: batch_$RUN. 'check': the set-up checks only, no Blender.
    tree_ok; BATCHES=$1
    [ -e $L/cand_$RUN ] || $VP -I -B $C/make_live_ra.py --export - --batches $BATCHES --only-in $MESH --out $L/cand_$RUN --run-id train1-$RUN-cand --n ${N_CAND:-14} || exit 1
    if [ "${2:-}" = check ]; then TREE=$TREE STAGE=$STAGE CHECK_ONLY=1 bash $C/live_run_ra.sh $L/cand_$RUN $L/cand_${RUN}_check scripted-preflight 2>&1 | tail -18; exit 0; fi
    flock $LOCK env TREE=$TREE STAGE=$STAGE SCRIPTED=1 nice -n 15 bash $C/live_run_ra.sh $L/cand_$RUN $L/cand_${RUN}_out scripted-preflight > $L/cand_$RUN.log 2>&1
    P=$(python3 -I $C/pick_fit.py $L/cand_$RUN $L/cand_${RUN}_out ${N_PEOPLE:-10}) || echo "FEWER THAN ${N_PEOPLE:-10} PEOPLE FIT: $P"
    [ -e $L/batch_$RUN ] || $VP -I -B $C/make_live_ra.py --export - --batches $BATCHES --out $L/batch_$RUN --run-id train1-$RUN-live --people $P
    echo PREFLIGHT_DONE ;;
  rent)
    TRAIN1_MIN_OFFER_H=24 TRAIN1_DISK=60 TRAIN1_MIN_RAM_MB=64000 TRAIN1_SKIP_GEO=CN box rent "RTX 5090" ${MAX_DPH:-0.66} ${DEADLINE_MIN:-1080} ;;
  setup)
    python3 -I $C/upload_guard.py $C || exit 1
    bssh "mkdir -p /root/train1/logs /root/train1/ra /root/train1/up" && box put -r $C /root/train1/ && bssh "bash /root/train1/code_ra/setup.sh 2>&1 | tail -8" ;;
  upload)
    python3 -I $C/upload_guard.py $U/small.tar $U/img_?.tar $U/ck_turns.json || exit 1
    for f in $U/small.tar $U/img_?.tar $U/ck_turns.json; do box put $f /root/train1/up/ || { echo "UPLOAD FAILED $f"; exit 1; }; done
    bssh "cd /root/train1/ra && for t in ../up/small.tar ../up/img_?.tar; do tar -xf \$t || exit 1; done && cp ../up/ck_turns.json . && ls train/images | wc -l && ls dev/images | wc -l && wc -l train/train.jsonl train/val.jsonl dev/val.jsonl && df -h /root | tail -1" ;;
  build|bench)
    bssh "cd /root/train1 && bash code_ra/run_ra.sh $stage 2>&1 | grep -v Warning | tail -12; cat out_ra/state/$stage" ;;
  train)
    V=$(python3 -I $C/box_price.py) || exit 1
    eval "$V"
    ARGS="--epochs 2 --lr 1e-4 --accum 8 --warmup 0.05 --evals-per-epoch 4 --val-sub 100 --val-sub-full 40 --no-ckpt-under ${NO_CKPT_UNDER:-5000} --workers 6 --save-every 200 --ckpt-epochs 0.25,0.5,1,1.5,2 --run-name $RUN --usd-per-hour $DPH --billing-start $CREATED --usd-stop 20 $*"
    bssh "cd /root/train1 && (setsid nohup bash code_ra/run_ra.sh train $ARGS > logs/train_$RUN.log 2>&1 < /dev/null &) && sleep 2 && (setsid nohup bash code_ra/run_ra.sh driver --mode ${WINDOW_MODE:-small} --shards ${CK_SHARDS:-1} > logs/driver_$RUN.log 2>&1 < /dev/null &) && sleep 3 && cat out_ra/state/train out_ra/state/driver && tail -2 logs/train_$RUN.log" ;;
  loops)
    tree_ok; E=$(cat $U/export_root)
    mkdir -p $L/$RUN
    setsid nohup python3 -I -B $C/sync_live.py --run $RUN --every 120 > $L/$RUN/sync.log 2>&1 < /dev/null &
    echo "sync loop pid $!"
    setsid nohup python3 -I -B $C/ckpt_laptop.py --run $RUN --batch $L/batch_$RUN --stage $STAGE --tree $TREE --mesh $MESH --dev-export $E/dev > $L/$RUN/ckpt_laptop.log 2>&1 < /dev/null &
    echo "checkpoint loop pid $!" ;;
  status)
    box status 2>&1 | grep -vi key | tail -2
    bssh "cd /root/train1 && cat out_ra/state/* 2>/dev/null; tail -1 logs/train_$RUN.log | cut -c1-200; cat out_ra/ck/status.json 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; free -g | sed -n 2p" ;;
  # ---------------- after training: the final evaluation (each step by hand, in this order) ----------------
  final-pack)       # go_ra.sh final-pack NAME=SET_DIR ...   one tar per held-out set (jsonl, system text, pictures) -> up_$RUN/final_NAME.tar
    mkdir -p $U
    for kv in "$@"; do n=${kv%%=*}; d=${kv#*=}; [ -f $d/val.jsonl ] || { echo "no val.jsonl in $d"; exit 1; }
      b=$(basename $d)       # an explicit list: the rows, the system text, the pictures; nothing else of the folder (no stats, no seen_face_gap.json)
      ( cd $(dirname $d) && { echo $b/val.jsonl; echo $b/system_r3a_code.txt; find $b/images -maxdepth 1 -type f -name '*.jpg'; } > $U/final_$n.list &&
        nice -n 15 tar -cf $U/final_$n.tar --transform "s|^$b/|$n/|" -T $U/final_$n.list ) || exit 1
      python3 -I $C/upload_guard.py $U/final_$n.tar || exit 1
      echo "final_$n.tar $(tar -tf $U/final_$n.tar | wc -l) members $(du -m $U/final_$n.tar | cut -f1) MB"; done ;;
  final-upload)     # go_ra.sh final-upload NAME ...   unpacked under /root/train1/ra/NAME; OLDTEXT=1: the set keeps its own (older) system text
    for n in "$@"; do python3 -I $C/upload_guard.py $U/final_$n.tar || exit 1; box put $U/final_$n.tar /root/train1/up/ || exit 1
      bssh "cd /root/train1/ra && tar -xf ../up/final_$n.tar && { [ -n '${OLDTEXT:-}' ] || cp dev/system_r3a_code.txt $n/system_r3a_code.txt; } && wc -l $n/val.jsonl && ls $n/images | wc -l && sha256sum $n/system_r3a_code.txt | cut -c1-12"; done ;;
  final-gen)        # go_ra.sh final-gen ADAPTER_NAME NSHARD SET...   detached on the machine (ADAPTER_NAME under out_ra, e.g. adapter_best; '-' = the base model)
    AD=$1; NS=$2; shift 2; [ "$AD" = - ] || AD=/root/train1/out_ra/$AD
    bssh "cd /root/train1 && (setsid nohup bash code_ra/run_ra.sh gen final $AD $NS $* > logs/gen_final_$RUN.log 2>&1 < /dev/null &) && sleep 2 && cat out_ra/state/gen_final_*" ;;
  final-score)      # go_ra.sh final-score STEP NAME=SET_DIR ...   pulls the outputs and scores them with the Round A scorer -> eval_laptop.jsonl
    tree_ok; STEP=$1; shift; D=/data/chargen_data/agent_tmp/live/train/$RUN
    for kv in "$@"; do n=${kv%%=*}; d=${kv#*=}; G=$L/$RUN/final_gen_$n; mkdir -p $G
      box get -r /root/train1/out_ra/eval_${n}_final $G/ || exit 1
      python3 -I -B $C/score_ra.py --export $d --set $n --step $STEP --table $TREE/scene_server/measure/data/readout_table_v1.json --append $D/eval_laptop.jsonl --json $G/scores.json $G/eval_${n}_final/gen_tuned.s*.jsonl; done ;;
  serve)            # go_ra.sh serve ADAPTER_NAME   the model server on the machine, detached (for final-live and the Try page); serve-stop ends it by its pid
    bssh "cd /root/train1 && (setsid nohup bash code_ra/run_ra.sh serve /root/train1/out_ra/$1 > logs/serve_$RUN.log 2>&1 < /dev/null & echo \$! > out_ra/state/serve.pid) && sleep 45 && tail -2 logs/serve_$RUN.log" ;;
  serve-stop)
    bssh "kill \$(cat /root/train1/out_ra/state/serve.pid) && sleep 3 && nvidia-smi --query-gpu=memory.used --format=csv,noheader" ;;
  final-live)       # go_ra.sh final-live STEP SET_NAME BATCH_DIR STAGE MESH EXPORT_SET_DIR   live builds of one batch with the served adapter (under the laptop lock)
    tree_ok; python3 -I -B $C/ckpt_laptop.py --run $RUN --batch $3 --stage $4 --tree $TREE --mesh $5 --dev-export $6 --once-live $1 --set-name $2 --live-timeout-min ${LIVE_MIN:-600} ;;
  finish)           # go_ra.sh finish "one sentence" [DEFERRED_SET ...]   the page's state becomes done (the sync loop writes it into run.json on its
                    # next pull); sets named here are reported as deferred (not built tonight, not evaluated), never left out silently
    S="$1"; shift
    python3 -I -B $C/finish.py /data/chargen_data/agent_tmp/live/train/$RUN "$S" "$@" ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
