#!/bin/bash
# Training queue of the pending campaign (Priority A), run from tmux:
#   tmux new -d -s pending_train 'bash experiments/pending/queue_train.sh'
# Order: A2 (short) -> A1 (a, b) -> A3 TF-Mamba seeds 1, 2 -> A3 M2c seeds 1, 2. After each run the checkpoint is
# selected on the dev set (scripts/select_ckpt.py) and the run's systems are evaluated (scripts/run_evals.py).
# Resumable: a finished run has DONE; an interrupted one resumes from its last.ckpt. Each training runs in its own
# process group with a stall watchdog that kills the whole group (data-loader workers included), as
# logs/plan16/run_tf_full.sh. GPU memory is sampled every 5 min into <run_dir>/vram.tsv.
cd /home/fred/experiments/CleanUNet2-dev/CleanUNet2
PY=/home/fred/anaconda3/envs/cleanunet-mamba/bin/python
P=experiments/pending
LOG=$P/queue_train.log
STALL=1800
export PYTHONFAULTHANDLER=1
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }

wait_gpu() {
  local n=0 free
  while free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$free" -lt "$1" ]; do
    [ $((n % 60)) -eq 0 ] && log "waiting for GPU memory ($free MiB free, need $1)"
    n=$((n + 1)); sleep 10
  done
}

watch_run() {   # pid run_dir: stall watchdog + VRAM sampling
  local pid=$1 dir=$2 last t n=0
  last=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    n=$((n + 1))
    # memory of the training process itself (MiB; other users of the GPU are not counted), whole-GPU utilization
    [ $((n % 5)) -eq 0 ] && echo -e "$(date '+%F %T')\t$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$pid '$1==p{print $2}')\t$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)" >> $dir/vram.tsv
    t=$(find $dir -name 'events.out.tfevents.*' -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
    t=${t%.*}
    [ -n "$t" ] && [ "$t" -gt "$last" ] && last=$t
    if [ $(($(date +%s) - last)) -gt $STALL ]; then
      log "$dir: no new events for $STALL s, killing group $pid"
      kill -ABRT $pid; sleep 30; kill -KILL -- -$pid 2>/dev/null
      return
    fi
  done
}

train() {       # run_id MiB
  local rid=$1 mem=$2 dir=$P/$1 pid rc t0
  [ -f $dir/DONE ] && return 0
  mkdir -p $dir
  for attempt in 1 2 3 4 5; do
    wait_gpu $mem
    log "start $rid (attempt $attempt)"
    t0=$(date +%s)
    setsid taskset -c 0-1,4-31 $PY train.py --config $dir/config.yaml resume_from_checkpoint=$dir/last.ckpt >> $dir/train.log 2>&1 &
    pid=$!
    watch_run $pid $dir
    wait $pid; rc=$?
    kill -KILL -- -$pid 2>/dev/null
    echo -e "$rid\tattempt$attempt\t$t0\t$(date +%s)\t$rc" >> $P/train_wall.tsv
    if [ $rc -eq 0 ] && grep -q "Training finished" $dir/train.log; then
      $PY $P/scripts/select_ckpt.py $dir >> $LOG 2>&1 || { log "FAILED select $rid"; return 1; }
      touch $dir/DONE
      log "end $rid ($(cat $dir/SELECTED))"
      return 0
    fi
    log "FAILED $rid (attempt $attempt, exit $rc)"
  done
  return 1
}

ev() { $PY $P/scripts/run_evals.py --items "$@" >> $P/queue_eval_A.log 2>&1; }

log "queue start"
train A2_MS_MGAN 6000 && ev A2_MS_MGAN A2_M2c+MS_MGAN
train A1_TFL_VB 16000 && \
  { ev A1_TFL_VB; train A1_TFL_VB_MGAN 17000 && ev A1_TFL_VB_MGAN; }
for s in 1 2; do
  train A3_TF-L_s$s 16000 && ev A3_TF-L_s$s && train A3_TF1_s$s 16000 && ev A3_TF1_s$s && \
    train A3_TF2_s$s 17000 && ev A3_TF2_s$s
done
for s in 1 2; do
  train A3_M1_s$s 23000 && ev A3_M1_s$s && train A3_M2_s$s 23000 && ev A3_M2_s$s && \
    train A3_M2c_s$s 23000 && ev A3_M2c_s$s
done
log "queue done"
