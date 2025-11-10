#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, os, json, math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sae_lens import SAE

# 设置 HuggingFace 缓存路径到数据盘
HF_CACHE_ROOT = "/root/autodl-tmp/Projects"
os.environ["HF_HOME"] = HF_CACHE_ROOT
os.environ["HF_DATASETS_CACHE"] = os.path.join(HF_CACHE_ROOT, "datasets_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(HF_CACHE_ROOT, "hub_cache")


# ---------------------------
# 工具：定位 assistant header
# ---------------------------
def encode_with_header(tokenizer, user_text: str):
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
        self.z_seq = z.detach().cpu()

    def close(self):
        try:
            self.hook.remove()
        except Exception:
            pass


# ---------------------------
# 增量式逻辑回归探针（每个 token 位点一个）
# ---------------------------
class IncrementalProbe(nn.Module):
    """
    pass1: train_step -> 用 autograd 做在线逻辑回归
    pass2: stats_step -> 累积 Fisher diag & acc（在最终参数处）
    finalize_topk: 输出 top-k 与统计量
    """
    def __init__(self, d_feat: int, lr: float = 1e-3, l2: float = 5e-4, l1: float = 1e-3):
        super().__init__()
        self.d = d_feat
        # 用参数，让 autograd 接管
        self.w = nn.Parameter(torch.zeros(d_feat, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # 优化器放这，便于一次性 step
        self.lr = lr
        self.l2 = l2
        self.l1 = l1
        self.opt = torch.optim.SGD([self.w, self.b], lr=self.lr)

        # 第二遍统计用
        self.register_buffer("fisher_diag", torch.zeros(d_feat, dtype=torch.float32))
        self.n_stats = 0
        self.correct = 0
        self.total = 0

        # 训练阶段计数
        self.n_train = 0
        self.n_pos = 0

        # BCE with logits
        self._bce = nn.BCEWithLogitsLoss()

    def train_step(self, z: torch.Tensor, y: torch.Tensor):
        """
        z: [m, d]
        y: [m] 0/1
        """
        if z.numel() == 0:
            return
        # 保证 float32
        z = z.to(torch.float32)
        y = y.to(torch.float32)

        self.opt.zero_grad(set_to_none=True)

        # logits: [m]
        logits = (z @ self.w.t()).squeeze(-1) + self.b
        loss = self._bce(logits, y)

        # L2
        if self.l2 > 0.0:
            loss = loss + self.l2 * 0.5 * torch.sum(self.w * self.w)
        # L1
        if self.l1 > 0.0:
            loss = loss + self.l1 * torch.sum(torch.abs(self.w))

        loss.backward()
        self.opt.step()

        # 计数
        m = z.size(0)
        self.n_train += m
        self.n_pos += int(y.sum().item())

    def stats_step(self, z: torch.Tensor, y: torch.Tensor):
        """
        用“已经训练好的 w,b”来做 Fisher 对角的累加，以及预测准确率的累加。
        注意这里是 no_grad，不会影响训练图。
        z: [m, d]
        y: [m]
        """
        if z.numel() == 0:
            return
        z = z.to(torch.float32)
        y = y.to(torch.float32)

        logits = z @ self.w + self.b          # [m]
        p = torch.sigmoid(logits)             # [m]
        w_i = p * (1.0 - p)                   # [m]

        # Fisher diag 累加：sum_i w_i * z_i^2
        contrib = (z * z) * w_i.unsqueeze(1)  # [m, d]
        self.fisher_diag += contrib.sum(dim=0)

        self.n_stats += z.size(0)

        # 同时记一下 test/train 的简单 acc
        pred = (p >= 0.5).to(torch.float32)
        self.correct += int((pred == y).sum().item())
        self.total += z.size(0)

    def finalize_topk(self, top_k: int):
        # 防止除 0
        fisher = torch.clamp(self.fisher_diag, min=1e-12)
        std_err = 1.0 / torch.sqrt(fisher)
        z_val = self.w / std_err

        abs_z = torch.abs(z_val)
        top_k = min(top_k, self.d)
        order = torch.topk(abs_z, k=top_k, dim=0).indices.cpu().numpy().tolist()

        acc = float(self.correct / self.total) if self.total > 0 else 0.0

        return {
            "order": order,
            "w": self.w.detach().cpu().numpy(),
            "b": float(self.b.detach().cpu().item()),
            "std_err": std_err.detach().cpu().numpy(),
            "z_val": z_val.detach().cpu().numpy(),
            "train_N": int(self.n_train),
            "train_pos": int(self.n_pos),
            "acc": acc,
        }

# ---------------------------
# 抽一批 z 的生成器（train / stats / test 复用）
# ---------------------------
def iter_sae_z_batches(model, tok, records, batch_size, hook: SaeResidPostHook):
    B = batch_size
    for i in range(0, len(records), B):
        batch = records[i:i + B]
        ids_with_list = []
        post_starts = []
        post_lens = []
        labels = []

        for rec in batch:
            ids_with, ps, pl = encode_with_header(tok, rec["prompt"])
            ids_with_list.append(ids_with)
            post_starts.append(ps)
            post_lens.append(pl)
            labels.append(rec["y"])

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

        yield z_seq, post_starts, post_lens, labels

        del z_seq, input_ids, attn_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------
# 处理单层的主逻辑（增量版）
# ---------------------------
def process_layer(layer_idx: int, sae_id: str, model, tok, records, test_records,
                  args, release: str, output_base_dir: Path):
    out_layer_dir = output_base_dir / f"layer_{layer_idx:02d}"
    out_layer_dir.mkdir(parents=True, exist_ok=True)

    # 1. SAE
    sae, cfg, _ = SAE.from_pretrained(release, sae_id, device="cuda" if torch.cuda.is_available() else "cpu")
    sae.eval()

    # 2. hook
    hook = SaeResidPostHook(model, sae, layer_idx)

    # 3. 第一遍：增量训练探针
    T = encode_with_header(tok, records[0]["prompt"])[2]
    pos_probes: dict[int, IncrementalProbe] = {j : IncrementalProbe(d_feat=cfg["d_sae"], lr=1e-3, l2=5e-4, l1=2e-3) for j in range(T)}
    print(f"[info] pass1(train) @ layer {layer_idx:02d}")
    for z_seq, post_starts, post_lens, labels in tqdm(
        iter_sae_z_batches(model, tok, records, args.batch_size, hook),
        total=math.ceil(len(records) / args.batch_size),
        desc=f"train L{layer_idx:02d}"):
        B, _, _ = z_seq.shape
        for bi in range(B):
            ps, pl, y_val = post_starts[bi], post_lens[bi], labels[bi]
            for j in range(pl):
                t_idx = ps + j
                z_j = z_seq[bi, t_idx, :]
                with torch.enable_grad():
                    pos_probes[j].train_step(z_j, torch.tensor([y_val], dtype=torch.float32))

    # 4. 第二遍：增量统计（固定 w,b）
    print(f"[info] pass2(stats) @ layer {layer_idx:02d}")
    for z_seq, post_starts, post_lens, labels in tqdm(
        iter_sae_z_batches(model, tok, records, args.batch_size, hook),
        total=math.ceil(len(records) / args.batch_size),
        desc=f"stats L{layer_idx:02d}"):
        B, _, _ = z_seq.shape
        for bi in range(B):
            ps, pl, y_val = post_starts[bi], post_lens[bi], labels[bi]
            for j in range(pl):
                t_idx = ps + j
                z_j = z_seq[bi, t_idx, :]
                pos_probes[j].stats_step(z_j, torch.tensor([y_val], dtype=torch.float32))

    hook.close()

    # 5. 写结果
    summary = {"layer_idx": layer_idx, "positions": {}}
    for j in sorted(pos_probes.keys()):
        res = pos_probes[j].finalize_topk(args.top_k)
        top_indices = res["order"]
        w = res["w"]
        b = res["b"]
        std_err = res["std_err"]
        z_val = res["z_val"]

        pos_dir = out_layer_dir / f"pos_{j:02d}"
        pos_dir.mkdir(parents=True, exist_ok=True)

        # 保存探针权重
        np.save(pos_dir / "probe_w.npy", w)
        with open(pos_dir / "probe_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "position_rel": j,
                "N": res["train_N"],
                "pos_N": res["train_pos"],
                "d_feat": int(len(w)),
                "bias": b,
                "acc": res["acc"],
            }, f, ensure_ascii=False, indent=2)

        # 保存 top-k 索引
        np.save(pos_dir / "topk_all_indices.npy", np.array(top_indices, dtype=int))
        np.save(pos_dir / "topk_all_weights.npy", w[top_indices])
        np.save(pos_dir / "topk_all_abs.npy", np.abs(w[top_indices]))

        # 按符号分两类
        neg_idx = [int(i) for i in top_indices if w[i] < 0][:args.top_k]
        pos_idx = [int(i) for i in top_indices if w[i] > 0][:args.top_k]
        np.save(pos_dir / "topk_reject_indices.npy", np.array(neg_idx, dtype=int))
        np.save(pos_dir / "topk_accept_indices.npy", np.array(pos_idx, dtype=int))

        # 保存 top-k 的详细统计
        topk_stats = []
        for feat_id in top_indices:
            coef = float(w[feat_id])
            se = float(std_err[feat_id])
            z_sc = float(z_val[feat_id])
            p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(z_sc) / math.sqrt(2))))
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
            })
        with open(pos_dir / "topk_stats.json", "w", encoding="utf-8") as f:
            json.dump(topk_stats, f, ensure_ascii=False, indent=2)

        summary["positions"][str(j)] = {
            "N": res["train_N"],
            "acc": res["acc"],
            "topk_stats_path": str(pos_dir / "topk_stats.json"),
            "topk_all_indices": top_indices,
            "topk_reject_indices": neg_idx,
            "topk_accept_indices": pos_idx,
        }

    # 6. 测试集：严格流式，用内存里的 probe 做预测
    print(f"[info] pass3(test) @ layer {layer_idx:02d}")
    test_hook = SaeResidPostHook(model, sae, layer_idx)
    test_stats = {j: {"N": 0, "correct": 0} for j in pos_probes.keys()}

    for z_seq, post_starts, post_lens, labels in tqdm(
        iter_sae_z_batches(model, tok, test_records, args.batch_size, test_hook),
        total=math.ceil(len(test_records) / args.batch_size),
        desc=f"test L{layer_idx:02d}"):
        B, _, _ = z_seq.shape
        for bi in range(B):
            ps, pl, y_val = post_starts[bi], post_lens[bi], labels[bi]
            for j in range(pl):
                t_idx = ps + j
                z_j = z_seq[bi, t_idx, :]
                test_stats[j]["N"] += 1
                test_stats[j]["correct"] += int(pos_probes[j].predict(z_j, y_val))

    test_hook.close()

    # 写回 test 结果
    for j in sorted(pos_probes.keys()):
        pos_dir = out_layer_dir / f"pos_{j:02d}"
        N_test = test_stats[j]["N"]
        test_acc = test_stats[j]["correct"] / N_test if N_test > 0 else None
        with open(pos_dir / "test_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "position_rel": j,
                "N": N_test,
                "acc": test_acc,
            }, f, ensure_ascii=False, indent=2)
        summary["positions"][str(j)]["test_acc"] = test_acc

    # 7. 写 summary
    with open(out_layer_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[done] layer {layer_idx:02d} outputs saved under: {out_layer_dir}")


# ---------------------------
# 主程序
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="/root/Experiment/split_data")
    parser.add_argument("--model", type=str, default="/root/autodl-tmp/models/LLM-Research/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--release", type=str, default="llama-3.1-8b-instruct-andyrdt")
    parser.add_argument("--sae_id", type=str, nargs="+",
                        default=["resid_post_layer_3_trainer_1",
                                 "resid_post_layer_7_trainer_1",
                                 "resid_post_layer_11_trainer_1",
                                 "resid_post_layer_15_trainer_1",
                                 "resid_post_layer_19_trainer_1",
                                 "resid_post_layer_23_trainer_1",
                                 "resid_post_layer_27_trainer_1"])
    parser.add_argument("--layer_idx", type=int, nargs="+", default=[3, 7, 11, 15, 19, 23, 27])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--output_dir", type=str, default="/root/Experiment/Llama-3.1-8B-Instruct_sae")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if len(args.layer_idx) != len(args.sae_id):
        raise ValueError(f"layer_idx and sae_id must have the same length: {len(args.layer_idx)} vs {len(args.sae_id)}")

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_base_dir = Path(args.output_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # 1. 训练数据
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

    # 2. 测试数据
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

    # 3. 模型 & tokenizer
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

    # 4. 一层一层跑
    for layer_idx, sae_id in zip(args.layer_idx, args.sae_id):
        print(f"\n[info] processing layer {layer_idx:02d} with SAE hook: {sae_id}")
        process_layer(layer_idx, sae_id, model, tok, records, test_records,
                      args, args.release, output_base_dir)


if __name__ == "__main__":
    main()
