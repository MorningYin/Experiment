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
import torch
from pathlib import Path
from torch import nn
from tqdm import tqdm
from sae_lens import SAE
from util import set_seed, LLM

# ---------------- Helper: locate assistant header ----------------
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
    return post_start, post_len


# ---------------- SAE resid_post hook ----------------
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
        self.z_seq = z.detach().cpu().to(torch.float32)

    def close(self):
        try:
            self.hook.remove()
        except Exception:
            pass


# ---------------- Core per-layer pipeline ----------------
def process_layer(llm, layer_idx: int, data, args: argparse.Namespace):
    # load SAE map
    sae_map_path = "/root/Experiment/model_sae_map.json"
    with open(sae_map_path, "r", encoding="utf-8") as f:
        model_sae_map = json.load(f)
    release = model_sae_map[args.model]["release"]
    sae_id = model_sae_map[args.model]["layers"][str(layer_idx)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae = SAE.from_pretrained(release, sae_id, device="cpu").to(device)
    sae.eval()
    hook = SaeResidPostHook(llm.model, sae, layer_idx)

    # window length from the first sample
    _, post_len = encode_with_header(llm.tok, data[0]["prompt"])
    N = len(data)
    d_feat = int(sae.cfg.d_sae)

    # collect window activations: [N, post_len, d_feat]
    z_value = np.zeros((N, post_len, d_feat), dtype=np.float32)
    for i in tqdm(range(0, N, args.batch_size), desc=f"extract L{layer_idx:02d}"):
        batch = data[i:i + args.batch_size]
        prompts = [item["prompt"] for item in batch]
        llm.forward_once(prompts)

        z_seq = hook.z_seq
        assert z_seq is not None, "hook.z_seq is None"
        z_seq = z_seq.detach().cpu().numpy()  # [B, T, d_feat]

        ids_with_list = [encode_with_header(llm.tok, item["prompt"]) for item in batch]
        for j, (ps, pl) in enumerate(ids_with_list):
            cur_len = min(pl, post_len)
            for k in range(cur_len):
                pos = ps + k
                z_value[i + j, k, :] = z_seq[j, pos, :]
        hook.z_seq = None

    hook.close()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"layer_{layer_idx:02d}_latents.npz"

    np.savez_compressed(
        out_path,
        z=z_value,
        layer_idx=np.array(layer_idx, dtype=np.int32),
    )

    print(f"[L{layer_idx:02d}] saved {out_path.name} with shape {z_value.shape}")

    return {
        "layer_idx": layer_idx,
        "num_samples": int(N),
        "post_len": int(post_len),
        "latent_dim": int(d_feat),
    }


# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="llama-3.1-8b-instruct")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="/root/autodl-tmp/SAElatents/LLaMA-3.1-8B-IT")
    parser.add_argument("--seed", type=int, default=2025)

    args = parser.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load mapping & data
    sae_map_path = "/root/Experiment/model_sae_map.json"
    with open(sae_map_path, "r", encoding="utf-8") as f:
        model_sae_map = json.load(f)

    data = []
    with open(model_sae_map[args.model]["data_dir"], "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            data.append({"prompt": obj["prompt"], "label": obj["label"]})

    # LLM
    llm = LLM(model_sae_map[args.model]["model_name"],
              device="cuda" if torch.cuda.is_available() else "cpu")

    print("==================================== SAE latent extraction ====================================")
    print(f" - model  = {args.model}")
    print(f" - data   = {len(data)}")
    print(f" - out    = {args.output_dir}")
    print("================================================== Start ==================================================")
    manifest_layers = []
    for layer_idx in model_sae_map[args.model]["layers"]:
        print(f"-------------------------------------------- layer {layer_idx} --------------------------------------------")
        layer_info = process_layer(llm, int(layer_idx), data, args)
        manifest_layers.append(layer_info)

    manifest = {
        "model": args.model,
        "data_file": model_sae_map[args.model]["data_dir"],
        "num_samples": len(data),
        "d_feat": manifest_layers[0]["latent_dim"],
        "post_len": manifest_layers[0]["post_len"],
        "layers": [layer["layer_idx"] for layer in manifest_layers],
    }
    manifest_path = out_dir / "latents_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fw:
        json.dump(manifest, fw, ensure_ascii=False, indent=2)

    print(f"Manifest written to {manifest_path}")
    print("================================================== Done ==================================================")


if __name__ == "__main__":
    main()