#!/bin/bash
# Evaluation queue of the pending campaign (Priorities B, C, D) on the existing checkpoints, run from tmux:
#   tmux new -d -s pending_eval 'bash experiments/pending/queue_eval.sh'
# Resumable (finished outputs are skipped). Runs next to the training queue: 8 metric workers, and evaluate.py waits
# for 4 GB of free GPU memory.
cd /home/fred/experiments/CleanUNet2-dev/CleanUNet2
PY=/home/fred/anaconda3/envs/cleanunet-mamba/bin/python
P=experiments/pending
LOG=$P/queue_eval.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> $LOG; }
ev() { local t0=$(date +%s); log "eval $*"; $PY $P/scripts/run_evals.py --workers 8 "$@" >> $LOG 2>&1; log "  done $* ($(( $(date +%s) - t0 )) s)"; }
an() { local t0=$(date +%s); log "analysis $*"; $PY $P/scripts/analysis.py "$@" >> $P/analysis.log 2>&1 || log "FAILED analysis $*"; log "  done $* ($(( $(date +%s) - t0 )) s)"; }

log "eval queue start"
ev --items R_noisy
ev --items B1 B2 B3 B4 B5 B6 B7 B8
ev --items R_M1 R_M2 R_M2c R_TF1 R_TF2 --dev_too R_M1
ev --items C4 C5
ev --items C1 C2 C3
ev --items D1 D2 --dev_too D1_base
# D3: oracle resynthesis on the VoiceBank test set (M2 + MS at its published w 0.65, as in IMPROVEMENT_PLAN.md 16.2)
an oracle --run_id R_TF2 --set test
an oracle --run_id C2_M2+MS --set test --w 0.65
# D4: phase error per 500 Hz band, every test set
for s in test dns2020_no_reverb dns2020_with_reverb ears_wham_test libri2mix_test; do
  for r in R_M2 R_M2c R_TF2; do an phase --run_id $r --set $s; done
done
# D2: learned fusion parameters and effective gains
log "fusion_params"; $PY $P/scripts/fusion_params.py >> $P/analysis.log 2>&1 || log "FAILED fusion_params"
$PY $P/scripts/aggregate.py >> $LOG 2>&1
log "eval queue done"
