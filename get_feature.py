#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从指定模型的 SAE+probe 实验结果中，自动筛选“可能的拒答方向”，并导出成统一文件。

用法示例：
    python select_refusal_dirs.py \
        --model_name gemma-2-9b-it \
        --map_json /root/Experiment/model_sae_map.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch
from sae_lens import SAE


# ---------------------------
# 基础工具
# ---------------------------

def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def median_abs_deviation(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return float(mad)


def robust_select(values: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """
    用 median + factor * MAD 的自适应方式选出“高于正常水平”的部分。
    这里保留给特征筛选用，位置筛选不用它。
    """
    if values.size == 0:
        return np.zeros_like(values, dtype=bool)
    med = np.median(values)
    mad = median_abs_deviation(values)
    thr = med + factor * mad
    return values >= thr


# ---------------------------
# 收集所有 (layer, pos)
# ---------------------------

def collect_all_positions(exp_dir: Path) -> List[Dict[str, Any]]:
    entries = []
    for layer_dir in sorted(exp_dir.glob("layer_*")):
        if not layer_dir.is_dir():
            continue
        summary_path = layer_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = read_json(summary_path)
        layer_idx = int(summary.get("layer_idx", -1))
        positions = summary.get("positions", {})
        for pos_str, pdata in positions.items():
            pos = int(pos_str)
            pos_dir = layer_dir / f"pos_{pos:02d}"
            entries.append({
                "layer": layer_idx,
                "pos": pos,
                "train_acc": float(pdata.get("acc", 0.0)),
                "train_auc": float(pdata.get("auc", 0.5)),
                "test_acc": float(pdata.get("test_acc", 0.0)),
                "test_auc": float(pdata.get("test_auc", 0.5)),
                "N": int(pdata.get("N", 0)),
                "layer_dir": str(layer_dir),
                "pos_dir": str(pos_dir),
                "topk_stats_path": pdata.get("topk_stats_path", str(pos_dir / "topk_stats.json")),
            })
    return entries


# ---------------------------
# 干净的层/位置筛选
# ---------------------------

def select_good_positions(all_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    三步：
      0. 先看整层：层内 test_auc 的 0.75 分位若低于全局中位数，则整层不要
      1. 层内只留 test_auc ≥ 层内 0.75 分位的位置
      2. 再在这一层剩下的位置里，留 gap <= 这一层 gap 的 0.75 分位
      3. 再在这一层剩下的位置里，留 N >= 这一层 N 的 0.25 分位
    """
    if not all_entries:
        return []

    # 全局中位数，用来踢掉整体弱层
    all_test_aucs = np.array([e["test_auc"] for e in all_entries], dtype=np.float32)
    global_test_med = float(np.median(all_test_aucs))

    # 按层分组
    by_layer: Dict[int, List[Dict[str, Any]]] = {}
    for e in all_entries:
        by_layer.setdefault(e["layer"], []).append(e)

    selected: List[Dict[str, Any]] = []

    for layer, items in by_layer.items():
        test_aucs = np.array([it["test_auc"] for it in items], dtype=np.float32)
        train_aucs = np.array([it["train_auc"] for it in items], dtype=np.float32)
        Ns = np.array([it["N"] for it in items], dtype=np.float32)
        gaps = np.maximum(0.0, train_aucs - test_aucs)

        # 0) 层级过滤：这一层的上四分位如果都低于全局中位数，这一层不要
        layer_q75 = float(np.quantile(test_aucs, 0.75)) if test_aucs.size > 0 else 0.0
        if layer_q75 < global_test_med:
            continue

        # 1) 位置过滤：只保留这一层里 test_auc ≥ 层内 0.75 分位的位置
        pos_mask_1 = test_aucs >= layer_q75
        if not pos_mask_1.any():
            continue

        # 取出第一轮留下的
        test_aucs_1 = test_aucs[pos_mask_1]
        gaps_1 = gaps[pos_mask_1]
        Ns_1 = Ns[pos_mask_1]
        items_1 = [it for it, m in zip(items, pos_mask_1) if m]

        # 2) 在这一批里去掉相对过拟合的：gap > 这一批 gap 的 0.75 分位的不要
        gap_q75 = float(np.quantile(gaps_1, 0.75)) if gaps_1.size > 0 else 0.0
        pos_mask_2 = gaps_1 <= gap_q75
        if not pos_mask_2.any():
            continue

        test_aucs_2 = test_aucs_1[pos_mask_2]
        Ns_2 = Ns_1[pos_mask_2]
        items_2 = [it for it, m in zip(items_1, pos_mask_2) if m]

        # 3) 在这一批里去掉样本量太低的：N < 这一批 N 的 0.25 分位的不要
        N_q25 = float(np.quantile(Ns_2, 0.25)) if Ns_2.size > 0 else 0.0
        final_mask = Ns_2 >= N_q25

        for keep, it, ta in zip(final_mask, items_2, test_aucs_2):
            if keep:
                it2 = dict(it)
                # pqs 不再搞复杂，直接记录这个位置的 test_auc，方便之后排序
                it2["pqs"] = float(ta)
                selected.append(it2)

    return selected


# ---------------------------
# 位置内选特征
# ---------------------------

def select_features_for_position(pos_dir: Path, topk_stats_path: str) -> List[Dict[str, Any]]:
    stats_path = Path(topk_stats_path)
    if not stats_path.exists():
        stats_path = pos_dir / "topk_stats.json"
    if not stats_path.exists():
        return []

    stats = read_json(stats_path)
    # 只取倾向拒答的
    neg_feats = [s for s in stats if float(s.get("coef", 0.0)) < 0.0]
    if not neg_feats:
        return []

    # 再用一次自适应，挑本位置里 z_value 高的
    z_vals = np.array([abs(float(s.get("z_value", 0.0))) for s in neg_feats], dtype=np.float32)
    mask = robust_select(z_vals, factor=0.5)

    selected_feats: List[Dict[str, Any]] = []
    for keep, feat in zip(mask, neg_feats):
        if keep:
            selected_feats.append({
                "feature_id": int(feat["feature_id"]),
                "coef": float(feat["coef"]),
                "z_value": float(feat["z_value"]),
                "p_value": float(feat.get("p_value", 1.0)),
                "odds_ratio": float(feat.get("odds_ratio", 1.0)),
                "CI_95_low": float(feat.get("CI_95_low", 0.0)),
                "CI_95_high": float(feat.get("CI_95_high", 0.0)),
            })
    return selected_feats


# ---------------------------
# 加载 SAE 并取 decoder
# ---------------------------

def load_sae_for_layer(model_cfg: Dict[str, Any], layer: int, device: torch.device) -> SAE:
    release = model_cfg["release"]
    layers_map: Dict[str, str] = model_cfg["layers"]
    key = str(layer)
    if key not in layers_map:
        raise ValueError(f"layer {layer} not found in sae_map for model")
    sae_id = layers_map[key]
    sae, _, _ = SAE.from_pretrained(release, sae_id, device="cuda" if torch.cuda.is_available() else "cpu")
    sae.eval()
    return sae


# ---------------------------
# 主程序
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="llama-3.1-8b-instruct",
                        help="映射文件中定义的模型名字")
    parser.add_argument("--map_json", type=str, default="/root/Experiment/model_sae_map.json",
                        help="包含多个模型配置的映射 JSON 文件")
    parser.add_argument("--out_name", type=str, default="selected_refusal_dirs",
                        help="输出子目录名")
    args = parser.parse_args()

    map_json = read_json(Path(args.map_json))
    if args.model_name not in map_json:
        raise ValueError(f"model_name '{args.model_name}' not found in map_json")

    model_cfg = map_json[args.model_name]
    exp_dir = Path(model_cfg["exp_dir"])
    if not exp_dir.exists():
        raise FileNotFoundError(f"exp_dir not found: {exp_dir}")

    out_dir = exp_dir / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 收集所有层/位置
    all_entries = collect_all_positions(exp_dir)
    if not all_entries:
        raise RuntimeError("no layer_*/summary.json found or no positions parsed")

    # 2) 干净的三步筛选
    good_positions = select_good_positions(all_entries)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae_cache: Dict[int, SAE] = {}
    vectors: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []

    for entry in good_positions:
        layer = entry["layer"]
        pos = entry["pos"]
        pos_dir = Path(entry["pos_dir"])
        topk_stats_path = entry["topk_stats_path"]

        feats = select_features_for_position(pos_dir, topk_stats_path)
        if not feats:
            continue

        if layer not in sae_cache:
            sae_cache[layer] = load_sae_for_layer(model_cfg, layer, device)
        sae = sae_cache[layer]
        W_dec = sae.W_dec.detach().cpu().to(torch.float32).numpy()

        for feat in feats:
            fid = feat["feature_id"]
            if fid < 0 or fid >= W_dec.shape[0]:
                continue
            vec = W_dec[fid]
            vectors.append(vec)
            meta.append({
                "layer": layer,
                "position_rel": pos,
                "feature_id": fid,
                "coef": feat["coef"],
                "z_value": feat["z_value"],
                "p_value": feat["p_value"],
                "train_auc": entry["train_auc"],
                "test_auc": entry["test_auc"],
                "N": entry["N"],
                "pqs": entry.get("pqs", 0.0),
                "sae_id": model_cfg["layers"][str(layer)],
                "release": model_cfg["release"],
                "model_name": args.model_name,
            })

    if vectors:
        arr = np.stack(vectors, axis=0)
    else:
        arr = np.zeros((0, 0), dtype=np.float32)

    np.save(out_dir / "vectors.npy", arr)
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[done] model={args.model_name}, selected {len(meta)} refusal feature vectors")
    print(f"[save] vectors.npy -> {out_dir / 'vectors.npy'}")
    print(f"[save] meta.json   -> {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
