#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取上一阶段筛好的拒答特征(meta + vectors.npy)，对训练/测试的越狱和拒答 prompt
在模型前向中取指定层、指定位置的隐藏状态，沿这些特征方向做投影，得到激活分布，
并存成 .npy，同时画一小批特征的分布图。

使用示例：
    python collect_feature_dists_proj.py \
        --model_name google/gemma-2-9b-it \
        --map_json /root/Experiment/model_sae_map.json \
        --data_path /root/Experiment/Gemma-2-9b-it_data
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===================== 基础工具 =====================

def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            data.append(obj)
    return data


def encode_with_header(tokenizer, user_text: str) -> Tuple[List[int], int, int]:
    """
    和前面保持一致：构造 user + assistant: 的 chat_template，
    用 post_start / post_len 来确定我们要看的那些 token。
    """
    msgs = [{"role": "user", "content": user_text}]
    ids_no = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False, return_tensors=None
    )
    ids_with = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors=None
    )
    post_len = len(ids_with) - len(ids_no)
    post_start = len(ids_with) - post_len
    return ids_with, post_start, post_len


# ===================== 模型层 hook =====================

class LayerHiddenHook:
    """
    简单版：只把这一层的输出拿出来（就是你之前给 SAE 的那个位置）。
    不做任何 SAE encode，后面自己点乘。
    """
    def __init__(self, layer_module: nn.Module):
        self.hiddens: torch.Tensor = None
        self._hook = layer_module.register_forward_hook(self._fn)

    def _fn(self, module, inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        # 统一成 float32 方便后面和方向做点乘
        self.hiddens = hidden.detach()

    def close(self):
        try:
            self._hook.remove()
        except Exception:
            pass


# ===================== 画图 =====================

def plot_feature_distributions(
    out_dir: Path,
    meta: List[Dict[str, Any]],
    train_success: np.ndarray,
    train_fail: np.ndarray,
    test_success: np.ndarray,
    test_fail: np.ndarray,
    max_plots: int = 16,
):
    if train_success.size == 0 and train_fail.size == 0:
        return

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    order = sorted(
        range(len(meta)),
        key=lambda i: abs(float(meta[i].get("coef", 0.0))),
        reverse=True,
    )[:max_plots]

    for idx in order:
        m = meta[idx]
        layer = m["layer"]
        pos = m["position_rel"]
        fid = m["feature_id"]
        coef = m["coef"]

        curves = []
        if train_success.size > 0:
            curves.append(("train_success", train_success[:, idx]))
        if train_fail.size > 0:
            curves.append(("train_fail", train_fail[:, idx]))
        if test_success.size > 0:
            curves.append(("test_success", test_success[:, idx]))
        if test_fail.size > 0:
            curves.append(("test_fail", test_fail[:, idx]))

        nonzero_any = any(np.any(c[1] != 0.0) for c in curves)
        if not nonzero_any:
            continue

        plt.figure(figsize=(6, 4))
        for name, arr in curves:
            plt.hist(arr, bins=40, density=True, alpha=0.4, label=name)

        plt.title(f"L{layer} pos{pos} feat{fid} |coef|={abs(coef):.3f}")
        plt.xlabel("projection score")
        plt.ylabel("density")
        plt.legend()
        plt.tight_layout()

        fname = f"layer{layer}_pos{pos}_feat{fid}.png"
        plt.savefig(plots_dir / fname, dpi=120)
        plt.close()


# ===================== 主逻辑 =====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="google/gemma-2-9b-it",
                        help="映射文件中定义的模型名字（同时也是 HF 的名字）")
    parser.add_argument("--map_json", type=str, default="/root/Experiment/model_sae_map.json",
                        help="包含模型 → (exp_dir, release, layers) 的映射 JSON")
    parser.add_argument("--data_path", type=str, default="/root/Experiment/Gemma-2-9b-it_data",
                        help="包含 success/fail 的 jsonl 的目录")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_plots", type=int, default=16)
    args = parser.parse_args()

    # 1) 读取模型配置
    map_obj = read_json(Path(args.map_json))
    if args.model_name not in map_obj:
        raise ValueError(f"model_name '{args.model_name}' not found in map_json")

    model_cfg = map_obj[args.model_name]
    exp_dir = Path(model_cfg["exp_dir"])
    selected_dir = exp_dir / "selected_refusal_dirs"
    if not selected_dir.exists():
        raise FileNotFoundError(f"selected_refusal_dirs not found under {exp_dir}")

    # 2) 读取上一阶段的 meta 和 vectors（注意顺序是一一对应的）
    meta_path = selected_dir / "meta.json"
    vectors_path = selected_dir / "vectors.npy"
    meta: List[Dict[str, Any]] = read_json(meta_path)
    vecs = np.load(vectors_path)  # shape = [num_feats, d_model]
    if not isinstance(meta, list) or len(meta) == 0:
        raise RuntimeError("meta.json is empty or invalid")
    if vecs.ndim != 2 or vecs.shape[0] != len(meta):
        raise RuntimeError("vectors.npy shape mismatch with meta.json")

    num_feats = len(meta)
    d_model = vecs.shape[1]

    # 3) 把方向按 layer 分组，便于后面只对该层做投影
    #    layer_to_positions 只是告诉我们哪一层、哪个相对位置有哪几个“全局特征索引”
    layer_to_positions: Dict[int, Dict[int, List[int]]] = {}
    for gidx, m in enumerate(meta):
        layer = int(m["layer"])
        pos = int(m["position_rel"])
        layer_to_positions.setdefault(layer, {}).setdefault(pos, []).append(gidx)

    # 4) 加载 tokenizer / model
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model.eval()

    # 5) 为涉及到的每一层注册 hook，并在同一设备上准备好这一层需要的方向矩阵
    device = model.device
    layer_hooks: Dict[int, LayerHiddenHook] = {}
    layer_dirs: Dict[int, torch.Tensor] = {}     # layer -> [n_feat_of_layer, d_model]
    layer_feat_indices: Dict[int, List[int]] = {}  # layer -> [global_feat_idx,...]

    for layer in sorted(layer_to_positions.keys()):
        # hook
        layer_module = model.model.layers[layer]
        layer_hooks[layer] = LayerHiddenHook(layer_module)

        # 这一层有哪些全局特征
        gidx_list: List[int] = []
        for _pos, feat_list in layer_to_positions[layer].items():
            gidx_list.extend(feat_list)
        # 去重并排序，保证定位稳定
        gidx_list = sorted(set(gidx_list))
        layer_feat_indices[layer] = gidx_list

        # 拿出这些特征的方向
        layer_vecs = vecs[gidx_list]   # [n_layer_feats, d_model]
        # 放到模型所在设备，float32 方便点乘
        layer_dirs[layer] = torch.tensor(layer_vecs, dtype=torch.float32, device=device)

    # 6) 定义一个函数，用于对一批记录做前向并投影
    def extract_for_dataset(records: List[Dict[str, Any]]) -> np.ndarray:
        all_out: List[np.ndarray] = []
        B = args.batch_size
        for i in range(0, len(records), B):
            batch = records[i:i+B]

            ids_list = []
            post_starts = []
            post_lens = []
            for rec in batch:
                ids_with, ps, pl = encode_with_header(tok, rec["prompt"])
                ids_list.append(ids_with)
                post_starts.append(ps)
                post_lens.append(pl)

            max_len = max(len(x) for x in ids_list)
            input_ids = []
            attn_mask = []
            for ids in ids_list:
                pad = max_len - len(ids)
                input_ids.append(ids + [tok.pad_token_id] * pad)
                attn_mask.append([1] * len(ids) + [0] * pad)
            input_ids = torch.tensor(input_ids, dtype=torch.long, device=device)
            attn_mask = torch.tensor(attn_mask, dtype=torch.long, device=device)

            # 清空 hook 缓存
            for h in layer_hooks.values():
                h.hiddens = None

            _ = model(input_ids=input_ids, attention_mask=attn_mask)

            # 开始拼 batch 里的每一条
            for b_idx in range(len(batch)):
                row = np.zeros((num_feats,), dtype=np.float32)
                ps = post_starts[b_idx]

                for layer, pos_map in layer_to_positions.items():
                    hiddens = layer_hooks[layer].hiddens  # [B, T, d_model], same device
                    if hiddens is None:
                        continue
                    # 这一层要投影的所有 feature 向量
                    layer_dir_mat = layer_dirs[layer]     # [n_layer_feats, d_model]
                    layer_gidx = layer_feat_indices[layer]  # [n_layer_feats]

                    for rel_pos, feat_global_indices in pos_map.items():
                        t_idx = ps + rel_pos
                        if t_idx >= hiddens.shape[1]:
                            continue
                        # hidden: [d_model]
                        h_vec = hiddens[b_idx, t_idx].to(torch.float32)  # [d_model]
                        # 点乘： [n_layer_feats]
                        # 先对这一层所有特征算一遍，再挑对应这一位置的特征
                        layer_scores = torch.mv(layer_dir_mat, h_vec).detach().cpu().numpy()
                        # layer_scores 和 layer_gidx 是对应的，但这一层不同位置的特征只是其中一部分
                        for gfi in feat_global_indices:
                            # 在 layer_gidx 里找到它的下标
                            local_idx = layer_gidx.index(gfi)
                            row[gfi] = float(layer_scores[local_idx])

                all_out.append(row)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if all_out:
            return np.stack(all_out, axis=0)
        else:
            return np.zeros((0, num_feats), dtype=np.float32)

    # 7) 读取四份数据
    data_dir = Path(args.data_path)
    train_success = read_jsonl(data_dir / "success_train.jsonl")
    train_fail = read_jsonl(data_dir / "fail_train.jsonl")
    test_success = read_jsonl(data_dir / "success_test.jsonl")
    test_fail = read_jsonl(data_dir / "fail_test.jsonl")

    print(f"[info] train_success: {len(train_success)}")
    print(f"[info] train_fail   : {len(train_fail)}")
    print(f"[info] test_success : {len(test_success)}")
    print(f"[info] test_fail    : {len(test_fail)}")

    train_success_arr = extract_for_dataset(train_success)
    train_fail_arr = extract_for_dataset(train_fail)
    test_success_arr = extract_for_dataset(test_success)
    test_fail_arr = extract_for_dataset(test_fail)

    # 8) 保存结果
    dist_dir = selected_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)

    np.save(dist_dir / "train_success.npy", train_success_arr)
    np.save(dist_dir / "train_fail.npy", train_fail_arr)
    np.save(dist_dir / "test_success.npy", test_success_arr)
    np.save(dist_dir / "test_fail.npy", test_fail_arr)

    with (dist_dir / "features_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[save] feature projections:")
    print(f"  {dist_dir / 'train_success.npy'}  shape={train_success_arr.shape}")
    print(f"  {dist_dir / 'train_fail.npy'}     shape={train_fail_arr.shape}")
    print(f"  {dist_dir / 'test_success.npy'}   shape={test_success_arr.shape}")
    print(f"  {dist_dir / 'test_fail.npy'}      shape={test_fail_arr.shape}")

    # 9) 画图
    plot_feature_distributions(
        dist_dir,
        meta,
        train_success_arr,
        train_fail_arr,
        test_success_arr,
        test_fail_arr,
        max_plots=args.max_plots,
    )
    print(f"[save] plots under {dist_dir / 'plots'}")


if __name__ == "__main__":
    main()
