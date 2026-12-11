#!/usr/bin/env python
"""Write experiments/pending/<run_id>/config.yaml for every training run of the pending campaign.

Every config inherits the repository config of the equivalent run (`base:`) and only overrides what the item needs
(data, seed, initialization, output paths). Decisions where the documentation was silent are in the comments of
each file and in results/REPORT.md. A run initialized from another run of this campaign reads
experiments/pending/<run>/selected.ckpt, a symlink to the checkpoint chosen on the development set
(scripts/select_ckpt.py).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = "../../../configs"
ARCH = {"tf_l": f"{CFG}/model/tfmamba_v2_spec_l.yaml", "ms": f"{CFG}/model/cleanunet2_mamba_spec.yaml",
        "m": f"{CFG}/model/cleanunet_mamba_bidir_e8.yaml"}


def out(run_id, seed=None):
    """Output paths of a run: checkpoints, TensorBoard and (all-data runs) the data-worker stderr."""
    d = f"experiments/pending/{run_id}"
    s = (f"callbacks:\n  best_checkpoint: {{dirpath: {d}}}\n"
         f"logger:\n  tensorboard: {{save_dir: experiments/pending, name: {run_id}/tb}}\n")
    if seed is not None:
        s += f"seed: {seed}\n"
    return s


VB_DATA = """data:
  mixture: null                       # VoiceBank track: no multi-corpus mixture
  data_dir: /home/fred/DATASETS/VoiceBank-DEMAND-16k
  train_list_path: filelists/train.csv        # 10,802 files, 26 speakers (the split of Z4 / W5)
  val_list_path: filelists/val_unseen.csv     # p226 / p287 with unseen DEMAND noise: selection set of the VB track
  num_workers: 16
  batch_size: 8
  segment_size: 32768
  ext_noise: {dir: /home/fred/DATASETS/MUSAN/musan, p: 0.5, snr_db: [-5, 20]}   # as Z4 / W5
"""

CONFIGS = {
    # ---------------------------------------------------------------- A1
    "A1_TFL_VB": f"""# A1 (a): TF-Mamba tf_l (C 96, C0 32, 6 blocks) trained only on VoiceBank-DEMAND, from scratch.
# Losses of tf_l / TF1 (0.9 mse + 0.3 phase + 0.1 complex + 0.1 consistency + 0.2 wave), batch 8 x 2.048 s,
# 300,000 steps (the step count of TF1). LR 3e-4: the from-scratch LR of tf_l (TF1's 2e-4 was a warm start).
# Data pipeline of the VoiceBank track (Z4 / W5): train.csv + MUSAN noise p 0.5, polarity inversion p 0.5 (inherited).
# Validation on val_unseen every 7 epochs (7 x 1,350 = 9,450 steps, ~ the 10,000-step cadence of TF1); the
# checkpoint with the best val/pesq is selected (early stopping), and the run stops if val/pesq has not improved for
# 10 validations (~95k steps).
base: {CFG}/screen/tf_l.yaml
model:
  architecture: {ARCH['tf_l']}
  init: {{}}
  train_cleanunet: false
{VB_DATA}optim: {{lr: 3.0e-4}}
trainer: {{max_epochs: -1, max_steps: 300000, check_val_every_n_epoch: 7}}
callbacks:
  best_checkpoint: {{dirpath: experiments/pending/A1_TFL_VB, save_top_k: 3}}
  early_stopping:
    _target_: pytorch_lightning.callbacks.EarlyStopping
    monitor: val/pesq
    mode: max
    patience: 10
    check_on_train_epoch_end: false
logger:
  tensorboard: {{save_dir: experiments/pending, name: A1_TFL_VB/tb}}
""",
    "A1_TFL_VB_MGAN": f"""# A1 (b): A1_TFL_VB + metric discriminator, the TF2 recipe: weight 0.3, 600 discriminator-only steps, LR 2e-5,
# ~40,000 generator steps: 30 epochs of 1,350 steps = 40,500 (epochs, not max_steps: with two optimizers Lightning's
# global_step counts both, and the cosine schedule is sized from the epochs). Validation every 5 epochs on val_unseen.
base: ../A1_TFL_VB/config.yaml
model:
  architecture: {ARCH['tf_l']}
  init: {{cleanspecnet_checkpoint: experiments/pending/A1_TFL_VB/selected.ckpt}}
loss:
  metric_gan: {{weight: 0.3, pesq_workers: 16, warmup_steps: 600}}
optim: {{lr: 2.0e-5}}
trainer: {{max_epochs: 30, max_steps: -1, check_val_every_n_epoch: 5}}
callbacks:
  best_checkpoint: {{dirpath: experiments/pending/A1_TFL_VB_MGAN, save_top_k: 2}}
  early_stopping: null
logger:
  tensorboard: {{save_dir: experiments/pending, name: A1_TFL_VB_MGAN/tb}}
""",
    # ---------------------------------------------------------------- A2
    "A2_MS_MGAN": f"""# A2: MS (frame-vector CleanSpecNet, 5 bidirectional Mamba layers, 19.5M) + metric discriminator, the TF2 scheme:
# weight 0.3, 600 discriminator-only steps, LR 2e-5, 4 epochs of 10,000 steps of 8 x 2.048 s on the all-data
# mixture (~182 h), polarity inversion p 0.5, validation and selection on the multi-domain dev set (val/pesq).
# MS's own loss is kept (L1 on the log1p magnitude); the discriminator scores the resynthesis with the noisy phase.
# Note: MS itself was trained on 15.36 s crops; the 2.048 s crops of the TF2 scheme are kept so that the
# refinement budget and the discriminator inputs match TF2.
base: {CFG}/all_data/MS_spec_mamba.yaml
model:
  architecture: {ARCH['ms']}
  init: {{cleanspecnet_checkpoint: logs/all/MS_spec_mamba/last.ckpt}}
  train_cleanunet: false
data:
  batch_size: 8
  segment_size: 32768
  val_list_path: filelists/dev_multi.csv
  mixture: {{epoch_size: 80000, worker_stderr: experiments/pending/A2_MS_MGAN/worker_stderr.log}}
loss:
  mode: spec
  metric_gan: {{weight: 0.3, pesq_workers: 16, warmup_steps: 600}}
optim: {{lr: 2.0e-5}}
augment_polarity: 0.5
trainer: {{max_epochs: 4}}
callbacks:
  best_checkpoint:
    monitor: val/pesq
    mode: max
    save_top_k: 2
    filename: "best-epoch{{epoch:03d}}-pesq{{val/pesq:.3f}}"
    dirpath: experiments/pending/A2_MS_MGAN
logger:
  tensorboard: {{save_dir: experiments/pending, name: A2_MS_MGAN/tb}}
""",
}

# ---------------------------------------------------------------- A3: extra seeds, same configuration
for s in (1, 2):
    CONFIGS[f"A3_TF-L_s{s}"] = f"""# A3: tf_l screen (100,000 steps from scratch, configs/screen/tf_l.yaml), seed {s}.
base: {CFG}/screen/tf_l.yaml
model:
  architecture: {ARCH['tf_l']}
data:
  mixture: {{worker_stderr: experiments/pending/A3_TF-L_s{s}/worker_stderr.log}}
""" + out(f"A3_TF-L_s{s}", s)
    CONFIGS[f"A3_TF1_s{s}"] = f"""# A3: TF1 (configs/all_data/TF1_tfmamba_l.yaml), seed {s}, from the selected checkpoint of A3_TF-L_s{s}.
base: {CFG}/all_data/TF1_tfmamba_l.yaml
model:
  architecture: {ARCH['tf_l']}
  init: {{cleanspecnet_checkpoint: experiments/pending/A3_TF-L_s{s}/selected.ckpt}}
data:
  mixture: {{worker_stderr: experiments/pending/A3_TF1_s{s}/worker_stderr.log}}
""" + out(f"A3_TF1_s{s}", s)
    CONFIGS[f"A3_TF2_s{s}"] = f"""# A3: TF2 (configs/all_data/TF2_tfmamba_l_mgan.yaml), seed {s}, from the selected checkpoint of A3_TF1_s{s}.
base: {CFG}/all_data/TF2_tfmamba_l_mgan.yaml
model:
  architecture: {ARCH['tf_l']}
  init: {{cleanspecnet_checkpoint: experiments/pending/A3_TF1_s{s}/selected.ckpt}}
data:
  mixture: {{worker_stderr: experiments/pending/A3_TF2_s{s}/worker_stderr.log}}
""" + out(f"A3_TF2_s{s}", s)
    CONFIGS[f"A3_M1_s{s}"] = f"""# A3: M1 (configs/all_data/M1_wave_mamba.yaml), seed {s}: 133,300 steps of 16 x 15.36 s from scratch.
base: {CFG}/all_data/M1_wave_mamba.yaml
model:
  architecture: {ARCH['m']}
data:
  mixture: {{worker_stderr: experiments/pending/A3_M1_s{s}/worker_stderr.log}}
""" + out(f"A3_M1_s{s}", s)
    CONFIGS[f"A3_M2_s{s}"] = f"""# A3: M2 (configs/all_data/M2_wave_mamba_mgan.yaml), seed {s}, from the selected checkpoint of A3_M1_s{s}.
base: {CFG}/all_data/M2_wave_mamba_mgan.yaml
model:
  architecture: {ARCH['m']}
  init: {{cleanunet_checkpoint: experiments/pending/A3_M1_s{s}/selected.ckpt}}
data:
  mixture: {{worker_stderr: experiments/pending/A3_M2_s{s}/worker_stderr.log}}
""" + out(f"A3_M2_s{s}", s)
    CONFIGS[f"A3_M2c_s{s}"] = f"""# A3: M2c (configs/all_data/M2c_phase.yaml), seed {s}, from the selected checkpoint of A3_M2_s{s}.
base: {CFG}/all_data/M2c_phase.yaml
model:
  architecture: {ARCH['m']}
  init: {{cleanunet_checkpoint: experiments/pending/A3_M2_s{s}/selected.ckpt}}
data:
  mixture: {{worker_stderr: experiments/pending/A3_M2c_s{s}/worker_stderr.log}}
""" + out(f"A3_M2c_s{s}", s)

if __name__ == "__main__":
    for rid, text in CONFIGS.items():
        d = os.path.join(ROOT, rid)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.yaml"), "w") as fh:
            fh.write(text)
        print(d)
