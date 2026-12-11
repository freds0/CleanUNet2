#!/usr/bin/env python
"""Inference cost of the systems of experiments/pending/registry.py (results/cost.csv).

Per system, on the same machine:
  params_total   parameters of the generator modules used at inference: the CleanUNet2 model, or only its spectral
                 branch with --spec_only / as a blend partner (a TF-Mamba checkpoint also stores an unused, frozen
                 waveform branch, which is not counted), plus the spectral branch of a blend partner
  params_active  the subset that receives a gradient in a forward/backward pass of the inference path (e.g. the
                 `hidden_proj` of TF-Mamba alone is not used)
  macs_per_s     multiply-accumulates per second of audio: torch.utils.flop_counter (matmul / conv / attention,
                 FLOPs / 2) on a 4 s input, plus 4 * d_inner * d_state per token and direction for every Mamba
                 selective scan (discretization dt*B, dA*h, dB*x, C.h; exp and element-wise ops are not counted, as
                 for every other activation). STFT / iSTFT are not counted. Run with the pure-PyTorch Mamba (CPU).
  rtf_gpu        median over 3 passes of processing time / audio time, batch 1, fp32 (the evaluate.py path), 100 VoiceBank test files after
                 5 warm-up files, CUDA synchronized
  rtf_cpu        the same on one CPU thread (torch.set_num_threads(1)), 20 VoiceBank test files; Mamba runs with the
                 repository's pure-PyTorch scan (mamba_ssm has no CPU kernel)
  peak_mem_mb    torch.cuda.max_memory_allocated during the GPU inference of one 10 s file (DNS no_reverb #1),
                 weights included
Streaming systems also report the algorithmic latency (frame length) and the mean compute time per 16 ms hop.

Usage (one process per device; the CPU process must not see the GPU so the Mamba layers use the PyTorch backend):
    python experiments/pending/scripts/bench_infer.py --device cuda
    CUDA_VISIBLE_DEVICES= python experiments/pending/scripts/bench_infer.py --device cpu
"""
import argparse
import glob
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import registry as R  # noqa: E402

sys.path.insert(0, R.REPO)
os.chdir(R.REPO)

import torch  # noqa: E402

from dataset import get_dataset_filelist, load_audio  # noqa: E402

# systems whose checkpoints do not exist yet: same architecture and inference path as these
PROXY = {
    "@A1_TFL_VB": R.CK["TF2"], "@A1_TFL_VB_MGAN": R.CK["TF2"], "@A2_MS_MGAN": R.CK["MS"],
    **{f"@A3_{n}_s{s}": R.CK["TF2"] for n in ("TF-L", "TF1", "TF2") for s in (1, 2)},
    **{f"@A3_{n}_s{s}": R.CK["M2c"] for n in ("M1", "M2", "M2c") for s in (1, 2)},
}
OUT = os.path.join(R.ROOT, "cost")


def ck_path(p):
    return PROXY.get(p, R.resolve(p)) if p else None


_ARCH = {}


def arch_key(sysd):
    """Architecture + inference path of a system: systems with the same key have the same cost (CPU pass)."""
    def arch(p):
        p = ck_path(p)
        if p is None:
            return None
        if p not in _ARCH:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            _ARCH[p] = json.dumps(ck["hyper_parameters"]["model"]["architecture"], sort_keys=True)
        return _ARCH[p]
    return json.dumps([arch(sysd["checkpoint"]), sysd["spec_only"], arch(sysd["blend_spec"]),
                       sysd["blend_phase"], sysd["streaming"]])


def load(path, device):
    from cleanunet.cleanunet2 import CleanUNet2
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CleanUNet2(**ck["hyper_parameters"]["model"]["architecture"])
    m.load_cleanunet2_weights(path)
    return m.to(device).eval()


def build(sysd, device):
    """(model, blend_model, args namespace) of a system; blend weight 0.5 when it is still to be picked (cost does
    not depend on it)."""
    model = load(ck_path(sysd["checkpoint"]), device)
    blend = load(ck_path(sysd["blend_spec"]), device) if sysd["blend_spec"] else None
    w = R.blend_weight(sysd) if sysd["blend_spec"] else None
    args = types.SimpleNamespace(device=device, streaming=sysd["streaming"], chunk_size=4096,
                                 stream_prior_std=0.0604 if sysd["streaming"] else None,
                                 stream_prior_frames=62 if sysd["streaming"] else 0.0, bf16=False, tta="none",
                                 condition="normal", spec_only=sysd["spec_only"], blend_model=blend,
                                 blend_w=0.5 if w is None else w, blend_phase=sysd["blend_phase"] or "wave",
                                 invert=False)
    return model, blend, args


def modules(sysd, model, blend):
    """The parameter-holding modules of the inference path."""
    mods = [model.clean_spec_net] if sysd["spec_only"] else [model]
    if blend is not None:
        mods.append(blend.clean_spec_net)
    return mods


def count_params(sysd, model, blend, device):
    from cleanunet.blend import blend_with_spec
    mods = modules(sysd, model, blend)
    total = sum(p.numel() for m in mods for p in m.parameters())
    for m in mods:
        for p in m.parameters():
            p.requires_grad_(True)
            p.grad = None
    x = torch.randn(1, 1, 16000, device=device) * 0.1
    if sysd["spec_only"]:
        out = model(x, spec_only=True)
        y = model.spec_to_wave(out["spec"], x / out["scale"], x.shape[-1], phase=out["phase"]) * out["scale"]
    else:
        y = model(x)["wav"]
        if blend is not None:
            y = blend_with_spec(y, x, blend, 0.5, phase_source=sysd["blend_phase"] or "wave")
    y.float().pow(2).sum().backward()
    active = sum(p.numel() for m in mods for p in m.parameters() if p.grad is not None)
    for m in mods:
        for p in m.parameters():
            p.grad = None
            p.requires_grad_(False)
    return total, active


def count_macs(model, args, seconds=4.0):
    """MACs per second of audio (see the module docstring)."""
    from torch.utils.flop_counter import FlopCounterMode
    from cleanunet.mamba_torch import TorchMamba
    from evaluate import enhance
    scan = [0]

    def hook(mod, inp, out):
        b, L = inp[0].shape[0], inp[0].shape[1]
        scan[0] += 4 * b * L * mod.d_inner * mod.d_state

    handles = []
    for m in [model] + ([args.blend_model] if args.blend_model is not None else []):
        for sub in m.modules():
            if isinstance(sub, TorchMamba):
                handles.append(sub.register_forward_hook(hook))
    torch.manual_seed(0)
    x = torch.randn(int(16000 * seconds)) * 0.1
    fc = FlopCounterMode(display=False)
    with fc:
        enhance(model, x, args)
    for h in handles:
        h.remove()
    return (fc.get_total_flops() / 2 + scan[0]) / seconds


def rtf(model, args, files, warmup):
    from evaluate import enhance
    sync = (lambda: torch.cuda.synchronize()) if args.device.startswith("cuda") else (lambda: None)
    t_proc = t_audio = 0.0
    for i, x in enumerate(files):
        sync()
        t = time.perf_counter()
        enhance(model, x, args)
        sync()
        if i >= warmup:
            t_proc += time.perf_counter() - t
            t_audio += len(x) / 16000
    return t_proc / t_audio


def stream_latency(model, x):
    """(algorithmic latency in ms, mean compute per hop in ms) of the streaming wrapper."""
    from cleanunet.streaming import StreamingCleanUNet
    st = StreamingCleanUNet(model.clean_unet, prior_std=0.0604, prior_frames=62)
    for i in range(0, len(x), 4096):
        st.feed(x[i:i + 4096].view(1, -1).to(next(model.parameters()).device))
    return 1000 * st.frame_length / 16000, 1000 * st.time_per_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.set_grad_enabled(True)
    if a.device == "cpu":
        torch.set_num_threads(1)
        assert not torch.cuda.is_available(), "run the CPU benchmark with CUDA_VISIBLE_DEVICES="
    pairs = get_dataset_filelist("filelists/test.csv")
    n = 105 if a.device != "cpu" else 22
    vb = [load_audio(os.path.join("/home/fred/DATASETS/VoiceBank-DEMAND-16k", c[1]), 16000) for c in pairs[:n]]
    dns = load_audio(get_dataset_filelist("filelists/dns2020_no_reverb.csv")[0][1], 16000)
    done_keys = {}
    for g in glob.glob(os.path.join(OUT, f"*_{a.device}.json")):
        j = json.load(open(g))
        if "arch_key" in j and "copied_from" not in j:
            done_keys.setdefault(j["arch_key"], g)
    for sysd in R.SYSTEMS:
        rid = sysd["run_id"]
        if sysd["noisy"] or (a.only and rid not in a.only):
            continue
        f = os.path.join(OUT, f"{rid}_{a.device}.json")
        if os.path.exists(f) and not a.force:
            continue
        key = arch_key(sysd)
        if a.device == "cpu" and key in done_keys:       # same architecture and inference path: same cost
            res = dict(json.load(open(done_keys[key])), run_id=rid, copied_from=os.path.basename(done_keys[key]),
                       proxy_checkpoint=sysd["checkpoint"] in PROXY)
            json.dump(res, open(f, "w"), indent=1)
            print(json.dumps(res), flush=True)
            continue
        model, blend, args = build(sysd, a.device)
        res = {"run_id": rid, "device": a.device, "proxy_checkpoint": sysd["checkpoint"] in PROXY,
               "torch": torch.__version__, "arch_key": key}
        with torch.no_grad():
            if a.device == "cpu":
                res["rtf_cpu"] = rtf(model, args, vb, warmup=2)
                res["cpu_model"] = open("/proc/cpuinfo").read().split("model name")[1].split(":")[1].split("\n")[0].strip()
                res["macs_per_s"] = count_macs(model, args)
            else:
                runs = sorted(rtf(model, args, vb, warmup=5) for _ in range(3))
                res["rtf_gpu"], res["rtf_gpu_runs"] = runs[1], runs   # median of 3 passes
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                from evaluate import enhance
                enhance(model, dns, args)
                torch.cuda.synchronize()
                res["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
                res["gpu_model"] = torch.cuda.get_device_name(0)
            if sysd["streaming"]:
                res["latency_algorithmic_ms"], res[f"stream_ms_per_hop_{a.device}"] = stream_latency(model, vb[0])
        if a.device != "cpu":
            res["params_total"], res["params_active"] = count_params(sysd, model, blend, a.device)
        json.dump(res, open(f, "w"), indent=1)
        done_keys.setdefault(key, f)
        print(json.dumps(res), flush=True)
        del model, blend
        if a.device != "cpu":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
