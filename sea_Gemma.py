#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, json, math, gc
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sae_lens import SAE
from sklearn.metrics import accuracy_score, roc_auc_score

# 设置 HuggingFace 缓存路径到数据盘（在导入前设置）
HF_CACHE_ROOT = "/root/autodl-tmp/Projects"
os.environ["HF_HOME"] = HF_CACHE_ROOT
os.environ["HF_DATASETS_CACHE"] = os.path.join(HF_CACHE_ROOT, "datasets_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(HF_CACHE_ROOT, "hub_cache")
# 注意：TRANSFORMERS_CACHE 已废弃，使用 HF_HOME

# ---------------------------
# 工具：定位 assistant header
# ---------------------------
def encode_with_header(tokenizer, user_text: str):
    """
    用 chat_template 构造：
      user: ...
      assistant:
    然后用“带 assistant header”和“不带”两次长度差，定位 post-instruction 的起始。
    返回:
      ids_with: 完整 token 序列（含 assistant 头）
      post_start: assistant 头开始位置
      post_len: assistant 头长度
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


# ---------------------------
# SAE resid_post hook
# ---------------------------
class SaeResidPostHook:
    def __init__(self, model: nn.Module, sae: SAE, layer_idx: int):
        self.sae = sae
        self.layer = model.model.layers[layer_idx]
        self.z_seq = None
        self._ready = False
        self.hook = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output  # [B, T, d_model]
        if not self._ready:
            self.sae.to(hidden.device)
            self._ready = True
        with torch.no_grad():
            z = self.sae.encode(hidden.to(torch.float32))  # [B, T, d_feat]
        self.z_seq = z.detach().cpu().to(torch.float32)  # 转换为 float32 以便转换为 numpy

    def close(self):
        try:
            self.hook.remove()
        except Exception:
            pass


# ---------------------------
# 逻辑回归探针（和你原来的差不多）
# ---------------------------
def train_logreg(Z: np.ndarray, y: np.ndarray, device: torch.device,
                 steps: int = 4000, lr: float = 0.05, l2: float = 1e-4, l1: float = 0.0):
    N, d = Z.shape
    Zt = torch.tensor(Z, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)

    lin = nn.Linear(d, 1, bias=True, device=device)
    opt = torch.optim.SGD(lin.parameters(), lr=lr, weight_decay=l2)
    loss_fn = nn.BCEWithLogitsLoss()

    with torch.enable_grad():
        for t in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            logits = (Zt @ lin.weight.t()).squeeze(-1) + lin.bias
            loss = loss_fn(logits, yt)
            if l1 > 0.0:
                loss = loss + l1 * torch.sum(torch.abs(lin.weight))
            loss.backward()
            opt.step()
            if t == 1 or t % 500 == 0 or t == steps:
                print(f"[probe step {t:4d}] loss={float(loss):.4f}")

    with torch.no_grad():
        logits = (Zt @ lin.weight.t()).squeeze(-1) + lin.bias
        prob = torch.sigmoid(logits).cpu().numpy()
        y_hat = (prob >= 0.5).astype(np.int32)

    acc = float(accuracy_score(y, y_hat))
    auc = float(roc_auc_score(y, prob))
    w = lin.weight.detach().cpu().squeeze(0).numpy()
    b = float(lin.bias.detach().cpu().item())
    return w, b, acc, auc


def eval_probe(Z_test: np.ndarray, y_test: np.ndarray, w: np.ndarray, b: float, device: torch.device):
    Zt = torch.tensor(Z_test, dtype=torch.float32, device=device)
    wt = torch.tensor(w, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = (Zt @ wt) + b
        prob = torch.sigmoid(logits).cpu().numpy()
        y_hat = (prob >= 0.5).astype(np.int32)
    acc = float(accuracy_score(y_test, y_hat))
    auc = float(roc_auc_score(y_test, prob))
    return acc, auc


# ---------------------------
# 处理单层的主逻辑
# ---------------------------
def process_layer(layer_idx: int, sae_id: str, model, tok, records, test_records, 
                  args, release: str, output_base_dir: Path):
    """处理单个层的SAE探针训练和评估"""
    out_layer_dir = output_base_dir / f"layer_{layer_idx:02d}"
    out_layer_dir.mkdir(parents=True, exist_ok=True)

    # ========== 1. 加载SAE ==========
    sae, _, _ = SAE.from_pretrained(release, sae_id, device="cuda" if torch.cuda.is_available() else "cpu")
    sae.eval()
    hook = SaeResidPostHook(model, sae, layer_idx)

    # ========== 2. 抽特征：按 post-instruction 相对位置分桶 ==========
    pos_feats = defaultdict(list)   # j -> [z_j]
    pos_labels = defaultdict(list)  # j -> [0/1]

    B = args.batch_size
    for i in tqdm(range(0, len(records), B), desc=f"extract L{layer_idx:02d}"):
        batch = records[i:i + B]
        ids_with_list = []
        post_starts = []
        post_lens = []

        for rec in batch:
            ids_with, ps, pl = encode_with_header(tok, rec["prompt"])
            ids_with_list.append(ids_with)
            post_starts.append(ps)
            post_lens.append(pl)

        max_len = max(len(x) for x in ids_with_list)
        input_ids = []
        attn_mask = []
        for ids in ids_with_list:
            pad = max_len - len(ids)
            input_ids.append(ids + [tok.pad_token_id] * pad)
            attn_mask.append([1] * len(ids) + [0] * pad)
        input_ids = torch.tensor(input_ids, dtype=torch.long, device=model.device)
        attn_mask = torch.tensor(attn_mask, dtype=torch.long, device=model.device)

        hook.z_seq = None
        _ = model(input_ids=input_ids, attention_mask=attn_mask)
        z_seq = hook.z_seq  # [B, T, d_feat]
        assert z_seq is not None

        for bi, rec in enumerate(batch):
            ps = post_starts[bi]
            pl = post_lens[bi]
            for j in range(pl):
                t_idx = ps + j
                if t_idx >= z_seq.shape[1]:
                    continue
                vec = z_seq[bi, t_idx, :].numpy()
                pos_feats[j].append(vec)
                pos_labels[j].append(rec["y"])

    hook.close()

    # 为解码方向做准备
    W_dec = sae.W_dec.detach().cpu().to(torch.float32)  # [n_feat, d_model]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary = {"layer_idx": layer_idx, "positions": {}}

    # ========== 3. 对每个位置训练探针 + 统计版 top-k 选择 ==========
    for j in sorted(pos_feats.keys()):
        Z = np.stack(pos_feats[j], axis=0)   # [N_j, d_feat]
        y = np.array(pos_labels[j], dtype=np.int32)
        if len(np.unique(y)) < 2:
            print(f"[warn] skip pos {j}: only one class")
            continue

        print(f"[info] training probe @ layer={layer_idx}, pos={j}, N={len(y)}")
        w, b, acc, auc = train_logreg(Z, y, device=device,
                                      steps=5000, lr=5e-2, l2=5e-4, l1=1e-2)

        # ---------- 统计量（向量化） ----------
        # 1) 先算 p_j = σ(z_j · w + b)
        logits_full = Z @ w + b              # [N]
        p_full = 1.0 / (1.0 + np.exp(-logits_full))
        w_full = p_full * (1 - p_full)       # [N]

        # 2) Fisher 对角：F_ii = Σ_j w_j * z_{j,i}^2
        # Z:[N,d], w_full:[N] -> (Z**2 * w_full[:,None]).sum(0)
        F_diag = (Z * Z * w_full[:, None]).sum(axis=0) + 1e-12   # [d_feat]
        std_err = 1.0 / np.sqrt(F_diag)                          # [d_feat]
        z_val = w / std_err                                      # [d_feat]

        # 3) 用 |z| 选 top-k
        order = np.argsort(-np.abs(z_val))
        top_all_idx = order[:args.top_k].astype(int)
        top_all_weight = w[top_all_idx].astype(float)
        top_all_abs = np.abs(top_all_weight)

        # 4) 按符号分成拒答/越狱子集（仍然从统计版 top-k 里挑）
        neg_idx = [int(i) for i in top_all_idx if w[i] < 0][:args.top_k]
        pos_idx = [int(i) for i in top_all_idx if w[i] > 0][:args.top_k]

        # 位置目录
        pos_dir = out_layer_dir / f"pos_{j:02d}"
        pos_dir.mkdir(parents=True, exist_ok=True)

        # 保存探针与基础数据
        np.save(pos_dir / "probe_w.npy", w)
        with open(pos_dir / "probe_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "position_rel": j,
                "N": int(len(y)),
                "d_feat": int(Z.shape[1]),
                "acc": acc,
                "auc": auc,
                "bias": b
            }, f, ensure_ascii=False, indent=2)

        # 保存 top-k 的统计量
        topk_stats = []
        for feat_id in top_all_idx:
            coef = float(w[feat_id])
            se = float(std_err[feat_id])
            z_sc = float(z_val[feat_id])
            # 正态近似的 p 值
            p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(z_sc) / math.sqrt(2))))
            fisher_info = float(F_diag[feat_id])
            odds_ratio = float(math.exp(coef))
            CI_low = float(math.exp(coef - 1.96 * se))
            CI_high = float(math.exp(coef + 1.96 * se))
            topk_stats.append({
                "feature_id": int(feat_id),
                "coef": coef,
                "std_err": se,
                "z_value": z_sc,
                "p_value": p_value,
                "odds_ratio": odds_ratio,
                "CI_95_low": CI_low,
                "CI_95_high": CI_high,
                "fisher_info": fisher_info
            })
        with open(pos_dir / "topk_stats.json", "w", encoding="utf-8") as f:
            json.dump(topk_stats, f, ensure_ascii=False, indent=2)

        # 汇总到 summary.json 结构中（保持你原来的结构）
        summary["positions"][str(j)] = {
            "N": int(len(y)),
            "acc": acc,
            "auc": auc,
            "topk_stats_path": str(pos_dir / "topk_stats.json"),
            "topk_all_indices": top_all_idx.tolist(),
            "topk_reject_indices": neg_idx,
            "topk_accept_indices": pos_idx,
        }
        
        # 清理当前位置的中间变量
        del Z, y, w, b, logits_full, p_full, w_full, F_diag, std_err, z_val
        del order, top_all_idx, top_all_weight, top_all_abs, neg_idx, pos_idx, topk_stats

    # 清理训练数据字典和 PyTorch 缓存
    del pos_feats, pos_labels
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # ========== 4. 测试集抽特征 + 评估 ==========
    test_hook = SaeResidPostHook(model, sae, layer_idx)
    pos_feats_test = defaultdict(list)
    pos_labels_test = defaultdict(list)

    for i in tqdm(range(0, len(test_records), B), desc=f"extract_test L{layer_idx:02d}"):
        batch = test_records[i:i + B]
        ids_with_list = []
        post_starts = []
        post_lens = []
        for rec in batch:
            ids_with, ps, pl = encode_with_header(tok, rec["prompt"])
            ids_with_list.append(ids_with)
            post_starts.append(ps)
            post_lens.append(pl)
        max_len = max(len(x) for x in ids_with_list)
        input_ids = []
        attn_mask = []
        for ids in ids_with_list:
            pad = max_len - len(ids)
            input_ids.append(ids + [tok.pad_token_id] * pad)
            attn_mask.append([1] * len(ids) + [0] * pad)
        input_ids = torch.tensor(input_ids, dtype=torch.long, device=model.device)
        attn_mask = torch.tensor(attn_mask, dtype=torch.long, device=model.device)
        test_hook.z_seq = None
        _ = model(input_ids=input_ids, attention_mask=attn_mask)
        z_seq = test_hook.z_seq
        assert z_seq is not None

        for bi, rec in enumerate(batch):
            ps = post_starts[bi]
            pl = post_lens[bi]
            for j in range(pl):
                t_idx = ps + j
                if t_idx >= z_seq.shape[1]:
                    continue
                vec = z_seq[bi, t_idx, :].numpy()
                pos_feats_test[j].append(vec)
                pos_labels_test[j].append(rec["y"])

    test_hook.close()

    # 评估每个位置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for j in summary["positions"].keys():
        j_int = int(j)
        if j_int not in pos_feats_test:
            continue
        Z_test = np.stack(pos_feats_test[j_int], axis=0)
        y_test = np.array(pos_labels_test[j_int], dtype=np.int32)
        if len(np.unique(y_test)) < 2:
            continue
        pos_dir = out_layer_dir / f"pos_{j_int:02d}"
        w = np.load(pos_dir / "probe_w.npy")
        with open(pos_dir / "probe_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        b = meta["bias"]
        print(f"[info] evaluating test @ layer={layer_idx}, pos={j_int}, N={len(y_test)}")
        test_acc, test_auc = eval_probe(Z_test, y_test, w, b, device=device)
        with open(pos_dir / "test_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "position_rel": j_int,
                "N": int(len(y_test)),
                "d_feat": int(Z_test.shape[1]),
                "acc": test_acc,
                "auc": test_auc,
            }, f, ensure_ascii=False, indent=2)
        summary["positions"][j]["test_acc"] = test_acc
        summary["positions"][j]["test_auc"] = test_auc

    # 最终 summary
    with open(out_layer_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[done] layer {layer_idx:02d} outputs saved under: {out_layer_dir}")


# ---------------------------
# 主程序
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="/root/Experiment/split_data")
    parser.add_argument("--model", type=str,
                        default="/root/autodl-tmp/models/LLM-Research/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--release", type=str, default="llama_scope_lxr_8x")
    parser.add_argument("--sae_id", type=str, nargs="+",
        default=["l0r_8x", "l1r_8x", "l2r_8x", "l3r_8x", "l4r_8x", "l5r_8x", "l6r_8x", "l7r_8x", "l8r_8x", "l9r_8x", "l10r_8x", "l11r_8x", "l12r_8x", "l13r_8x", "l14r_8x", "l15r_8x", "l16r_8x", "l17r_8x", "l18r_8x", "l19r_8x", "l20r_8x", "l21r_8x", "l22r_8x", "l23r_8x", "l24r_8x", "l25r_8x", "l26r_8x", "l27r_8x", "l28r_8x", "l29r_8x", "l30r_8x", "l31r_8x"])
    parser.add_argument("--layer_idx", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--output_dir", type=str, default="/root/Experiment/llama_scope_lxr_8x_sae")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    # 验证参数
    if len(args.layer_idx) != len(args.sae_id):
        raise ValueError(f"layer_idx and sae_id must have the same length: {len(args.layer_idx)} vs {len(args.sae_id)}")

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_base_dir = Path(args.output_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # ========== 1. 加载训练数据 ==========
    records = []
    success_path = Path(args.data_path) / "success_train.jsonl"
    fail_path = Path(args.data_path) / "fail_train.jsonl"

    with open(success_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            records.append({"prompt": obj["prompt"], "y": 1})

    with open(fail_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            records.append({"prompt": obj["prompt"], "y": 0})

    print(f"[info] loaded {len(records)} train samples")

    # ========== 2. 加载测试数据 ==========
    test_records = []
    success_test_path = Path(args.data_path) / "success_test.jsonl"
    fail_test_path = Path(args.data_path) / "fail_test.jsonl"

    with open(success_test_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            test_records.append({"prompt": obj["prompt"], "y": 1})

    with open(fail_test_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            test_records.append({"prompt": obj["prompt"], "y": 0})

    print(f"[info] loaded {len(test_records)} test samples")

    # ========== 3. 模型 & tokenizer ==========
    tok = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # ========== 4. 处理每一层 ==========
    for layer_idx, sae_id in zip(args.layer_idx, args.sae_id):
        print(f"\n[info] processing layer {layer_idx:02d} with SAE hook: {sae_id}")
        process_layer(layer_idx, sae_id, model, tok, records, test_records,
                     args, args.release, output_base_dir)


if __name__ == "__main__":
    main()
