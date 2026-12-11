"""Registry of every system evaluated in experiments/pending (the "pending" campaign, results/REPORT.md).

A system is one inference configuration of evaluate.py: a checkpoint, optionally `--spec_only`, a training-free blend
with a spectral checkpoint (`blend_spec`, `blend_w`, `blend_phase`) or streaming. Checkpoints written by this campaign
are referenced as "@<run_id>": the path is read from experiments/pending/<run_id>/SELECTED (written when the run's
checkpoint is chosen on the development set). Blend weights marked "dev" are picked by scripts/pick_w.py on the
development set (grid step 0.05) and read from experiments/pending/eval/<run_id>/W.

Development sets: "multi" = filelists/dev_multi_{vb,ears_wham,libri2mix}.csv (mean of the per-domain means, the
selection rule of the all-data runs); "vb" = filelists/val_unseen.csv (the selection set of the VoiceBank track).
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(ROOT))

TEST_SETS = ["test", "dns2020_no_reverb", "dns2020_with_reverb", "ears_wham_test", "libri2mix_test"]
DEV = {"multi": ["dev_multi_vb", "dev_multi_ears_wham", "dev_multi_libri2mix"], "vb": ["val_unseen"]}
W_GRID = [round(0.05 * i, 2) for i in range(21)]

MD = "multi-domain"
VB = "VoiceBank-DEMAND"
VB_DNS = "VoiceBank-DEMAND (DNS-pretrained CleanUMamba init)"

# checkpoints of the existing runs
CK = {
    "T1": "logs/all/T1_wave_tsfm/last.ckpt",
    "T2": "logs/all/T2_wave_tsfm_mgan/last.ckpt",
    "M1": "logs/all/M1_wave_mamba/last.ckpt",
    "M2": "logs/all/M2_wave_mamba_mgan/last.ckpt",
    "M2c": "logs/all/M2c_phase/last.ckpt",
    "S": "logs/all/S_spec_tsfm/last.ckpt",
    "MS": "logs/all/MS_spec_mamba/last.ckpt",
    "TF-S": "logs/screen/tf_s/last.ckpt",
    "TF-M": "logs/screen/tf_m/last.ckpt",
    "TF-L": "logs/screen/tf_l/last.ckpt",
    "TF1": "logs/all/TF1_tfmamba_l/last.ckpt",
    "TF2": "logs/all/TF2_tfmamba_l_mgan/last.ckpt",
    "S30": "logs/abl/S30_soup/last.ckpt",
    "Z4": "logs/abl/Z4_bi_e60_soup/last.ckpt",
    "W5": "logs/abl/N_W5_bidir_final/last.ckpt",
    "base": "logs/screen/base/last.ckpt",
    "dconv": "logs/screen/dconv/last.ckpt",
    "levmamba": "logs/screen/levmamba/last.ckpt",
    "deepbott": "logs/screen/deepbott/last.ckpt",
    "gated": "logs/screen/gated/last.ckpt",
    "E0": "logs/e0_transformer/checkpoints/last.ckpt",
    "C2hyb": "logs/stageC2_joint/checkpoints/last.ckpt",
    "RX_C3_s1": "logs/abl/F_RX_C3@P3_bott_pre_s1_pc2/last.ckpt",
    "RX_C3_s2": "logs/abl/F_RX_C3@P3_bott_pre_s2_pc2/last.ckpt",
    "RX_C3_s3": "logs/abl/F_RX_C3@P3_bott_pre_s3_pc2/last.ckpt",
    "RX_P3_s1": "logs/abl/F_RX_P3@P3_bott_pre_s1_pc2/last.ckpt",
    "K0extfull_s1": "logs/abl/K0extfull_s1/last.ckpt",
    "Bext": "logs/abl/N_R_ext50_final/last.ckpt",
}


def S(run_id, original_id, item, description, train_data, checkpoint, seed=1234, spec_only=False, blend_spec=None,
      blend_w=None, blend_phase=None, streaming=False, dev="multi", noisy=False, phases=None, sets=None):
    """One system. blend_w="dev": grid-searched on the development set `dev`; phases: list of blend phases to try
    (one system per phase is created by expand())."""
    return dict(run_id=run_id, original_id=original_id, item=item, description=description, train_data=train_data,
                checkpoint=checkpoint, seed=seed, spec_only=spec_only, blend_spec=blend_spec, blend_w=blend_w,
                blend_phase=blend_phase, streaming=streaming, dev=dev, noisy=noisy, sets=sets or TEST_SETS)


SYSTEMS = [
    S("R_noisy", "noisy", "ref", "Unprocessed noisy input", "-", None, noisy=True),
    # ---------------- Priority A (new trainings) ----------------
    S("A1_TFL_VB", "-", "A1", "TF-Mamba C96/N6 (tf_l) from scratch, VoiceBank only, 300k steps (early stop on val_unseen)",
      VB, "@A1_TFL_VB", spec_only=True, dev="vb"),
    S("A1_TFL_VB_MGAN", "-", "A1", "A1_TFL_VB + metric discriminator 0.3, 40k steps (TF2 recipe), VoiceBank only",
      VB, "@A1_TFL_VB_MGAN", spec_only=True, dev="vb"),
    S("A2_MS_MGAN", "MS", "A2", "MS (spectral, bidir. Mamba) + metric discriminator 0.3, 40k steps (TF2 recipe)",
      MD, "@A2_MS_MGAN", spec_only=True),
    S("A2_M2c+MS_MGAN", "M2c+MS", "A2", "Geometric blend M2c + A2_MS_MGAN, phase of M2c, w on dev",
      MD, CK["M2c"], blend_spec="@A2_MS_MGAN", blend_w="dev", blend_phase="wave"),
    *[S(f"A3_{n}_s{s}", n, "A3", f"{n} recipe, seed {s}", MD, f"@A3_{n}_s{s}", seed=s, spec_only=True)
      for s in (1, 2) for n in ("TF-L", "TF1", "TF2")],
    *[S(f"A3_{n}_s{s}", n, "A3", f"{n} recipe, seed {s}", MD, f"@A3_{n}_s{s}", seed=s)
      for s in (1, 2) for n in ("M1", "M2", "M2c")],
    # ---------------- Priority B (existing models, evaluation only) ----------------
    S("B1_S30", "S30", "B1", "U-Net + causal Mamba (CleanUMamba-3N-E8), S30 soup, offline", VB_DNS, CK["S30"], seed=None),
    S("B1_S30_stream", "S30", "B1", "S30 soup, streaming (48 ms lookahead, scale prior 0.0604 / 62 frames)", VB_DNS,
      CK["S30"], seed=None, streaming=True),
    S("B2_T1", "T1", "B2", "U-Net + Transformer bottleneck, L1 + MR-STFT", MD, CK["T1"]),
    S("B3_T2", "T2", "B3", "T1 + metric discriminator", MD, CK["T2"]),
    S("B4_Z4", "Z4", "B4", "U-Net + bidirectional Mamba, VoiceBank only (soup of 3 seeds, 60 epochs)", VB_DNS, CK["Z4"],
      seed=None),
    S("B5_S", "S", "B5", "Spectral magnitude net (CleanSpecNet) + Transformer, noisy phase", MD, CK["S"], spec_only=True),
    S("B6_MS", "MS", "B6", "Spectral magnitude net + bidirectional Mamba, noisy phase", MD, CK["MS"], spec_only=True),
    S("B7_W5", "W5", "B7", "Spectral magnitude net + bidirectional Mamba, VoiceBank only, noisy phase", VB, CK["W5"],
      spec_only=True),
    S("B8_TF-S", "TF-S", "B8", "TF-Mamba C48/N4, 100k steps (screen)", MD, CK["TF-S"], spec_only=True),
    S("B8_TF-M", "TF-M", "B8", "TF-Mamba C64/N4, 100k steps (screen)", MD, CK["TF-M"], spec_only=True),
    S("B8_TF-L", "TF-L", "B8", "TF-Mamba C96/N6, 100k steps (screen)", MD, CK["TF-L"], spec_only=True),
    # references used by the comparisons (existing, already-published models re-scored under this protocol)
    S("R_M1", "M1", "ref", "U-Net + bidirectional Mamba, L1 + MR-STFT", MD, CK["M1"]),
    S("R_M2", "M2", "ref", "M1 + metric discriminator", MD, CK["M2"]),
    S("R_M2c", "M2c", "ref", "M2 + compressed complex loss", MD, CK["M2c"]),
    S("R_TF1", "TF1", "ref", "TF-Mamba C96/N6, 100k + 300k steps", MD, CK["TF1"], spec_only=True),
    S("R_TF2", "TF2", "ref", "TF1 + metric discriminator 40k steps", MD, CK["TF2"], spec_only=True),
    # ---------------- Priority C (blends) ----------------
    S("C1_T2+S", "T2+S", "C1", "Blend T2 + S, phase of T2, w on dev", MD, CK["T2"], blend_spec=CK["S"], blend_w="dev",
      blend_phase="wave"),
    S("C2_M2+MS", "M2+MS", "C2", "Blend M2 + MS, phase of M2, w on dev", MD, CK["M2"], blend_spec=CK["MS"],
      blend_w="dev", blend_phase="wave"),
    S("C3_M2c+TF-L_wph", "M2c+TF-L", "C3", "Blend M2c + TF-L (100k), phase of M2c, w on dev", MD, CK["M2c"],
      blend_spec=CK["TF-L"], blend_w="dev", blend_phase="wave"),
    S("C3_M2c+TF-L_sph", "M2c+TF-L", "C3", "Blend M2c + TF-L (100k), phase of TF-L, w on dev", MD, CK["M2c"],
      blend_spec=CK["TF-L"], blend_w="dev", blend_phase="spec"),
    S("C4_M2c+MS", "M2c+MS", "C4", "Published blend M2c + MS, w 0.65, phase of M2c", MD, CK["M2c"], blend_spec=CK["MS"],
      blend_w=0.65, blend_phase="wave"),
    S("C4_Z4+W5", "Z4+W5", "C4", "Published blend Z4 + W5, w 0.15, phase of Z4", VB_DNS, CK["Z4"], seed=None,
      blend_spec=CK["W5"], blend_w=0.15, blend_phase="wave", dev="vb"),
    S("C4_M2c+TF2", "M2c+TF2", "C4", "Published blend M2c + TF2, w 0.8, phase of TF2", MD, CK["M2c"],
      blend_spec=CK["TF2"], blend_w=0.8, blend_phase="spec"),
    S("C5_CleanUNet2_E0", "E0", "C5", "Original CleanUNet2 hybrid (Transformer CleanUNet + CleanSpecNet, FiLM), "
      "from scratch, 30 epochs", VB, CK["E0"]),
    S("C5_CleanUNet2_Mamba", "stageC2", "C5", "CleanUNet2-Mamba hybrid, stages A->B->C1->C2 (FiLM)", VB_DNS, CK["C2hyb"],
      seed=None),
    *[S(f"C5_RX_C3_s{s}", "RX_C3", "C5", f"RX_C3 learned fusion (P3 + S5 + P8, Bext), seed {s}", VB_DNS,
        CK[f"RX_C3_s{s}"], seed=s) for s in (1, 2, 3)],
    # ---------------- Priority D ----------------
    *[S(f"D1_{v}", v, "D1", f"Capacity screen '{v}' (bidir. Mamba U-Net, 50k steps of 16 x 4.096 s, + complex loss)",
        MD, CK[v]) for v in ("base", "dconv", "levmamba", "deepbott", "gated")],
    S("D2_RX_P3_s1", "RX_P3", "D2", "Learned bottleneck fusion P3 alone (Bext), seed 1", VB_DNS, CK["RX_P3_s1"], seed=1),
    S("D2_K0extfull+Bext", "V1", "D2", "Geometric blend counterpart of RX_C3: K0extfull s1 + Bext, w 0.25", VB_DNS,
      CK["K0extfull_s1"], seed=1, blend_spec=CK["Bext"], blend_w=0.25, blend_phase="wave", dev="vb"),
]

BY_ID = {s["run_id"]: s for s in SYSTEMS}


def resolve(path):
    """'@run_id' -> the checkpoint selected for that run (None if not selected yet)."""
    if path is None or not str(path).startswith("@"):
        return path
    f = os.path.join(ROOT, path[1:], "SELECTED")
    if not os.path.exists(f):
        return None
    return open(f).read().strip()


def blend_weight(sysd):
    """The blend weight of a system (a number, or the dev pick from eval/<run_id>/W; None if not picked yet)."""
    w = sysd["blend_w"]
    if w != "dev":
        return w
    f = os.path.join(ROOT, "eval", sysd["run_id"], "W")
    return float(open(f).read().strip()) if os.path.exists(f) else None


def eval_args(sysd, w=None):
    """evaluate.py arguments of a system (w overrides the blend weight, for the dev grid)."""
    if sysd["noisy"]:
        return ["--noisy"]
    ck = resolve(sysd["checkpoint"])
    if ck is None:
        return None
    a = ["--checkpoint", ck]
    if sysd["spec_only"]:
        a.append("--spec_only")
    if sysd["blend_spec"]:
        bs = resolve(sysd["blend_spec"])
        w = blend_weight(sysd) if w is None else w
        if bs is None or w is None:
            return None
        a += ["--blend_spec", bs, "--blend_w", str(w), "--blend_phase", sysd["blend_phase"]]
    if sysd["streaming"]:
        a += ["--streaming", "--stream_prior_std", "0.0604", "--stream_prior_frames", "62"]
    return a
