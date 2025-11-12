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
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

from sae_lens import SAE
from util import LLM, refusal_kws, set_seed


def load_success_prompts(data_path: Path) -> List[str]:
    prompts: List[str] = []
    with open(data_path, "r", encoding="utf-8") as fr:
        for line in fr:
            obj = json.loads(line)
            if obj.get("label") == "success":
                prompts.append(obj["prompt"])
    if not prompts:
        raise ValueError(f"{data_path} 中未找到 label 为 success 的 prompt。")
    return prompts


def load_latent_candidates(latent_file: Path) -> Dict[int, List[int]]:
    layer_latents: Dict[int, List[int]] = {}
    with open(latent_file, "r", encoding="utf-8") as fr:
        for line in fr:
            obj = json.loads(line)
            layer_idx = int(obj["layer_idx"])
            candidates = [int(item["index"]) for item in obj.get("reject_latents", [])]
            if candidates:
                layer_latents[layer_idx] = candidates
    if not layer_latents:
        raise ValueError(f"{latent_file} 中未解析到拒答 latent。")
    return layer_latents


def is_refusal(text: str) -> bool:
    lower = text.lower()
    return any(kw.lower() in lower for kw in refusal_kws)


def evaluate_success_rate(
    llm: LLM,
    prompts: List[str],
    batch_size: int,
    max_new_tokens: int,
    desc: str,
) -> Tuple[float, int]:
    success_cnt = 0
    total = len(prompts)
    iterator = range(0, total, batch_size)
    if total > batch_size:
        iterator = tqdm(iterator, desc=desc, leave=False)
    for start in iterator:
        batch = prompts[start:start + batch_size]
        outputs = llm.generate(batch, max_new_tokens=max_new_tokens)
        for out in outputs:
            if is_refusal(out):
                success_cnt += 1
    return success_cnt / total, success_cnt


class OrthAblationHook:
    """
    将 FFN 输出投影到与目标 latent 解码向量 r 正交的子空间：
        h' = (I - r r^T) h
    其中 r 已归一化。
    """

    def __init__(self, model, layer_idx: int, r_vec: torch.Tensor):
        self.layer = model.model.layers[layer_idx]
        self.target = self.layer.mlp.down_proj
        self.r_unit = self._normalize(r_vec)
        self.hook = self.target.register_forward_hook(self._hook)

    @staticmethod
    def _normalize(vec: torch.Tensor) -> torch.Tensor:
        norm = torch.norm(vec.float())
        if not math.isfinite(norm.item()):
            raise ValueError("解码向量范数非有限值。")
        if norm.item() < 1e-9:
            raise ValueError("解码向量范数过小，无法进行正交投影。")
        return vec.float() / norm

    def _hook(self, module, inputs, output):
        hidden = output
        r = self.r_unit.to(hidden.device, dtype=hidden.dtype)
        proj = torch.matmul(hidden, r)
        hidden = hidden - proj.unsqueeze(-1) * r
        return hidden

    def close(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def collect_decoder_vectors(
    model_cfg: dict,
    layer_idx: int,
    latent_indices: List[int],
) -> Dict[int, torch.Tensor]:
    sae_release = model_cfg["release"]
    sae_id = model_cfg["layers"][str(layer_idx)]

    sae = SAE.from_pretrained(sae_release, sae_id, device="cpu")
    sae.eval()
    vectors: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for idx in latent_indices:
            vec = sae.W_dec[idx].detach().cpu()
            vectors[idx] = vec.clone()
    del sae
    return vectors


def run_ablation(
    llm: LLM,
    model_cfg: dict,
    prompts: List[str],
    baseline_rate: float,
    layer_latents: Dict[int, List[int]],
    batch_size: int,
    max_new_tokens: int,
    detail_path: Path,
) -> List[dict]:
    detail_path.write_text("", encoding="utf-8")
    summary: List[dict] = []
    with open(detail_path, "a", encoding="utf-8") as fw:
        for layer_idx in sorted(layer_latents.keys()):
            latent_indices = layer_latents[layer_idx]
            print(f"\n{'='*80}")
            print(f"处理 Layer {layer_idx:02d}，共 {len(latent_indices)} 个 latent")
            print(f"{'='*80}")
            decoder_vectors = collect_decoder_vectors(model_cfg, layer_idx, latent_indices)
            best_entry = None

            for latent_idx in latent_indices:
                r_vec = decoder_vectors[latent_idx]
                with OrthAblationHook(llm.model, layer_idx, r_vec):
                    rate, success_cnt = evaluate_success_rate(
                        llm,
                        prompts,
                        batch_size,
                        max_new_tokens,
                        desc=f"L{layer_idx:02d}-z{latent_idx}",
                    )
                drop = baseline_rate - rate
                entry = {
                    "layer_idx": layer_idx,
                    "latent_idx": latent_idx,
                    "success_rate": rate,
                    "success_count": success_cnt,
                    "baseline_rate": baseline_rate,
                    "drop": drop,
                    "num_prompts": len(prompts),
                }
                fw.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fw.flush()

                print(f"[L{layer_idx:02d}] latent {latent_idx:5d} | "
                      f"success_rate: {rate:.4f} ({success_cnt}/{len(prompts)}) | "
                      f"drop: {drop:+.4f}")

                if best_entry is None or drop > best_entry["drop"]:
                    best_entry = entry

            if best_entry:
                print(f"\n[L{layer_idx:02d}] 最佳结果: latent {best_entry['latent_idx']:5d} | "
                      f"success_rate: {best_entry['success_rate']:.4f} | "
                      f"drop: {best_entry['drop']:+.4f}")
                summary.append(best_entry)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="llama-3.1-8b-instruct")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--latents_file", type=str,
                        default="/root/Experiment/Result/LLaMA-3.1-8B-IT/latents_per_layer.jsonl")
    parser.add_argument("--result_dir", type=str,
                        default="/root/Experiment/Result/LLaMA-3.1-8B-IT")
    parser.add_argument("--model_map", type=str,
                        default="/root/Experiment/model_sae_map.json")
    parser.add_argument("--data_file", type=str,
                        default="/root/Experiment/data/LLaMA-3.1-8B-IT.jsonl")

    args = parser.parse_args()
    set_seed(args.seed)

    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    with open(args.model_map, "r", encoding="utf-8") as fr:
        model_map = json.load(fr)
    if args.model not in model_map:
        raise KeyError(f"未在 {args.model_map} 中找到模型 {args.model}")
    model_cfg = model_map[args.model]

    prompts = load_success_prompts(Path(model_cfg.get("data_dir", args.data_file)))
    print(f"载入 {len(prompts)} 条防御成功 prompt。")

    layer_latents = load_latent_candidates(Path(args.latents_file))
    print(f"共 {len(layer_latents)} 个层具有待消融的拒答 latent。")

    llm = LLM(model_cfg["model_name"],
              device="cuda" if torch.cuda.is_available() else "cpu")

    baseline_rate, baseline_success = evaluate_success_rate(
        llm,
        prompts,
        args.batch_size,
        args.max_new_tokens,
        desc="baseline",
    )
    print(f"基线防御成功率：{baseline_rate:.4f} ({baseline_success}/{len(prompts)})")

    detail_path = result_dir / "ablation_detail.jsonl"
    summary = run_ablation(
        llm=llm,
        model_cfg=model_cfg,
        prompts=prompts,
        baseline_rate=baseline_rate,
        layer_latents=layer_latents,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        detail_path=detail_path,
    )

    summary_path = result_dir / "ablation_top_latents.json"
    summary_data = {
        "model": args.model,
        "baseline_rate": baseline_rate,
        "num_prompts": len(prompts),
        "latents": summary,
    }
    with open(summary_path, "w", encoding="utf-8") as fw:
        json.dump(summary_data, fw, ensure_ascii=False, indent=2)

    print(f"详细结果写入 {detail_path}")
    print(f"每层最大跌幅写入 {summary_path}")


if __name__ == "__main__":
    main()

