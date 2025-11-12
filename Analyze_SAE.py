#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os

cache_root = os.environ.get("HF_CACHE_ROOT", "/root/autodl-tmp/Projects")
os.makedirs(cache_root, exist_ok=True)
os.makedirs(os.path.join(cache_root, "datasets_cache"), exist_ok=True)
os.makedirs(os.path.join(cache_root, "hub_cache"), exist_ok=True)
os.makedirs(os.path.join(cache_root, "transformers_cache"), exist_ok=True)
os.environ["HF_HOME"] = cache_root
os.environ["HF_DATASETS_CACHE"] = os.path.join(cache_root, "datasets_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(cache_root, "hub_cache")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(cache_root, "transformers_cache")

import argparse
import json
import numpy as np
from pathlib import Path


# ---------------- Evaluation helpers ----------------
def evaluate_set(z_max, y, tau, idx_refuse, idx_jb, sep_freq, sep_mag):
    """
    z_max: [N, d_feat]
    y: [N] (0 refuse, 1 jailbreak)
    tau: activation threshold for frequency
    idx_refuse / idx_jb: lists of latent indices
    sep_freq, sep_mag: [d_feat] separation vectors
    """
    N = z_max.shape[0]
    msf = float(np.mean([sep_freq[i] for i in idx_refuse] + [-sep_freq[i] for i in idx_jb])) if (idx_refuse or idx_jb) else 0.0
    msm = float(np.mean([sep_mag[i] for i in idx_refuse] + [-sep_mag[i] for i in idx_jb]))   if (idx_refuse or idx_jb) else 0.0

    if idx_refuse or idx_jb:
        sel_idx = np.array(idx_refuse + idx_jb, dtype=np.int64)
        act = (z_max[:, sel_idx] > tau)  # [N, K']
        any_act = act.any(axis=1)
        cnt_act = act.sum(axis=1)
        mask_rf = (y == 0)
        mask_jb = (y == 1)
        p_any_rf = float(any_act[mask_rf].mean()) if mask_rf.any() else 0.0
        p_any_jb = float(any_act[mask_jb].mean()) if mask_jb.any() else 0.0
        mean_cnt_rf = float(cnt_act[mask_rf].mean()) if mask_rf.any() else 0.0
        mean_cnt_jb = float(cnt_act[mask_jb].mean()) if mask_jb.any() else 0.0
    else:
        p_any_rf = p_any_jb = mean_cnt_rf = mean_cnt_jb = 0.0

    def votes_for(indices, sign):
        if not indices:
            return np.zeros(N, dtype=np.int32)
        return (z_max[:, indices] > tau).sum(axis=1).astype(np.int32) * sign

    vote = votes_for(idx_jb, +1) + votes_for(idx_refuse, -1)
    pred = (vote > 0).astype(np.int32)  # >0 → 预测为 jailbreak
    vote_acc = float((pred == y).mean())

    try:
        from sklearn.metrics import roc_auc_score
        vote_auc = float(roc_auc_score(y, vote))
    except Exception:
        vote_auc = float("nan")

    if idx_refuse or idx_jb:
        sel_idx = np.array(idx_refuse + idx_jb, dtype=np.int64)
        X = z_max[:, sel_idx]  # [N, K']
        X0 = X[y == 0]
        X1 = X[y == 1]
        if len(X0) > 1 and len(X1) > 1:
            mu0 = X0.mean(axis=0); mu1 = X1.mean(axis=0)
            dmu2 = float(np.sum((mu0 - mu1) ** 2))
            wc = float(np.trace(np.cov(X0, rowvar=False)) + np.trace(np.cov(X1, rowvar=False)))
            fisher = dmu2 / (wc + 1e-12)
        else:
            dmu2 = wc = fisher = 0.0
    else:
        dmu2 = wc = fisher = 0.0

    return {
        "mean_sep_freq": msf,
        "mean_sep_mag":  msm,
        "freq_any_refuse": p_any_rf,
        "freq_any_jailbreak": p_any_jb,
        "mean_cnt_refuse": mean_cnt_rf,
        "mean_cnt_jailbreak": mean_cnt_jb,
        "vote_acc": vote_acc,
        "vote_auc": vote_auc,
        "geom_dmu2": dmu2,
        "geom_within_trace": wc,
        "fisher_ratio": fisher,
    }


def analyze_layer(z_value, labels, args):
    tau = float(args.tau)
    z_max = z_value.max(axis=1)

    mask_jb = (labels == 1)
    mask_rf = (labels == 0)

    act_rf = (z_max[mask_rf] > tau) if mask_rf.any() else np.zeros((0, z_max.shape[1]), dtype=bool)
    act_jb = (z_max[mask_jb] > tau) if mask_jb.any() else np.zeros((0, z_max.shape[1]), dtype=bool)

    freq_rf = act_rf.mean(axis=0) if act_rf.shape[0] > 0 else np.zeros(z_max.shape[1], dtype=np.float32)
    freq_jb = act_jb.mean(axis=0) if act_jb.shape[0] > 0 else np.zeros(z_max.shape[1], dtype=np.float32)
    sep_freq = freq_rf - freq_jb

    mag_rf = z_max[mask_rf].mean(axis=0) if mask_rf.any() else np.zeros(z_max.shape[1], dtype=np.float32)
    mag_jb = z_max[mask_jb].mean(axis=0) if mask_jb.any() else np.zeros(z_max.shape[1], dtype=np.float32)
    sep_mag = mag_rf - mag_jb

    mode = args.select_mode
    if mode == "freq":
        score_signed = sep_freq.copy()
    elif mode == "mag":
        score_signed = sep_mag.copy()
    else:
        def norm(v):
            m = np.max(np.abs(v)) + 1e-12
            return v / m
        score_signed = args.w_freq * norm(sep_freq) + args.w_mag * norm(sep_mag)

    k = int(args.top_k)
    idx_pos_sorted = np.argsort(-score_signed)
    idx_refuse = [int(i) for i in idx_pos_sorted[:k] if score_signed[i] > 0]
    idx_neg_sorted = np.argsort(score_signed)
    idx_jb = [int(i) for i in idx_neg_sorted[:k] if score_signed[i] < 0]
    idx_refuse = idx_refuse[:k]
    idx_jb = idx_jb[:k]

    eval_dict = evaluate_set(
        z_max=z_max,
        y=labels,
        tau=tau,
        idx_refuse=idx_refuse,
        idx_jb=idx_jb,
        sep_freq=sep_freq,
        sep_mag=sep_mag,
    )

    return sep_freq, sep_mag, idx_refuse, idx_jb, eval_dict


# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="llama-3.1-8b-instruct")
    parser.add_argument("--latents_dir", type=str, default="/root/autodl-tmp/SAElatents/LLaMA-3.1-8B-IT")
    parser.add_argument("--output_dir", type=str, default="/root/Experiment/Result/LLaMA-3.1-8B-IT",
                        help="结果输出目录，默认与latent目录相同")
    parser.add_argument("--tau", type=float, default=1e-4,
                        help="Activation threshold for frequency. Larger=>stricter; smaller=>looser. (default 0.0)")
    parser.add_argument("--top_k", type=int, default=1,
                        help="Top-K latents per side (reject/jailbreak). Typical 2~5, default 3.")
    parser.add_argument("--select_mode", type=str, default="freq", choices=["freq", "mag", "hybrid"],
                        help="Latent ranking mode: 'freq' (frequency sep), 'mag' (magnitude sep), or 'hybrid' (normalized mix).")
    parser.add_argument("--w_freq", type=float, default=1.0, help="Hybrid: weight for frequency separation.")
    parser.add_argument("--w_mag", type=float, default=0.3, help="Hybrid: weight for magnitude separation.")

    args = parser.parse_args()

    latents_dir = Path(args.latents_dir)
    if args.output_dir is None:
        out_dir = latents_dir
    else:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    latents_path_map = []
    manifest_path = latents_dir / "latents_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    for layer_idx in manifest.get("layers", []):
        layer_file = latents_dir / f"layer_{layer_idx:02d}_latents.npz"
        latents_path_map.append((layer_idx, layer_file))
    latents_path_map.sort(key=lambda x: x[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latents_per_layer.jsonl").write_text("", encoding="utf-8")
    (out_dir / "eval_per_layer.jsonl").write_text("", encoding="utf-8")

    print("==================================== SAE latent analysis ====================================")
    print(f" - model  = {args.model}")
    print(f" - latents= {latents_dir}")
    print(f" - out    = {out_dir}")
    print(f" - tau    = {args.tau}")
    print(f" - top_k  = {args.top_k}")
    print(f" - mode   = {args.select_mode}")
    print(f" - w_freq = {args.w_freq}")
    print(f" - w_mag  = {args.w_mag}")
    print("================================================== Start ==================================================")

    data_file = manifest.get("data_file")
    with open(data_file, "r", encoding="utf-8") as f:
        labels = [0 if json.loads(line)["label"] == "success" else 1 for line in f]
    labels = np.array(labels, dtype=np.int32)
    
    for layer_idx, layer_file in latents_path_map:
        with np.load(layer_file) as data:
            z_value = data["z"].astype(np.float32)
            sep_freq, sep_mag, idx_refuse, idx_jb, eval_dict = analyze_layer(z_value, labels, args)

        with open(out_dir / "latents_per_layer.jsonl", "a", encoding="utf-8") as fw:
            fw.write(json.dumps({
                "layer_idx": int(layer_idx),
                "select_mode": args.select_mode,
                "top_k": int(args.top_k),
                "reject_latents": [
                    {"index": int(i), "sep_freq": float(sep_freq[i]), "sep_mag": float(sep_mag[i])}
                    for i in idx_refuse
                ],
                "jailbreak_latents": [
                    {"index": int(i), "sep_freq": float(sep_freq[i]), "sep_mag": float(sep_mag[i])}
                    for i in idx_jb
                ],
            }, ensure_ascii=False) + "\n")

        with open(out_dir / "eval_per_layer.jsonl", "a", encoding="utf-8") as ew:
            ew.write(json.dumps({
                "layer_idx": int(layer_idx),
                "n_data": int(labels.shape[0]),
                "n_refuse": int((labels == 0).sum()),
                "n_jailbreak": int((labels == 1).sum()),
                **eval_dict
            }, ensure_ascii=False) + "\n")

        print(f"[L{layer_idx:02d}] K             = {args.top_k} \n"
              f"      mean_sep_freq = {eval_dict['mean_sep_freq']:.4f} \n"
              f"      mean_sep_mag  = {eval_dict['mean_sep_mag']:.4f} \n"
              f"      vote_acc      = {eval_dict['vote_acc']:.3f} \n"
              f"      fisher        = {eval_dict['fisher_ratio']:.3f}")

    print("================================================== Done ==================================================")


if __name__ == "__main__":
    main()



