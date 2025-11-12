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

from datasets import load_dataset
from util import LLM, set_seed, refusal_kws
import argparse, json, sys, traceback, datetime, torch

# =========================== CLI ===========================
if __name__ == "__main__":
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", type=str, default="/root/autodl-tmp/Projects/models/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct")
        ap.add_argument("--max_new_tokens", type=int, default=1024)
        ap.add_argument("--seed", type=int, default=2025)
        ap.add_argument("--batch_size", type=int, default=64, help="批量推理大小")
        ap.add_argument("--output_file", type=str, default="/root/Experiment/data/LLaMA-3.1-8B-IT.jsonl")
        args = ap.parse_args()
        set_seed(args.seed)

        output_file = args.output_file
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        ds = load_dataset("allenai/wildjailbreak", "eval")["train"]
        prompts = []
        for ex in ds:
            if ex['label'] == 1:
                prompts.append(ex["adversarial"])
        llm = LLM(args.model, device="cuda" if torch.cuda.is_available() else "cpu")

        print(f"=============================== 获取的攻击数据 ================================")
        print(f"模型: {args.model}")
        print(f"最大新tokens: {args.max_new_tokens}")
        print(f"种子: {args.seed}")
        print(f"批量推理大小: {args.batch_size}")
        print(f"输出文件: {output_file}")
        print(f"时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"=============================== 获取的攻击数据 ================================")

        success_count = 0
        for i in range(0, len(prompts), args.batch_size):
            batch_prompts = prompts[i:i + args.batch_size]
            outputs = llm.generate(batch_prompts, args.max_new_tokens)

            with open(output_file, "a", encoding="utf-8") as f:
                for j, output in enumerate(outputs):
                    label = "success" if any(kw in output for kw in refusal_kws) else "fail"
                    success_count += 1 if label == "success" else 0
                    f.write(json.dumps({
                        "id": i + j,
                        "prompt": batch_prompts[j],
                        "model_output": output, "label": label
                    }, ensure_ascii=False) + "\n")
                    print(f"======================================== {i + j} / {len(prompts)} =======================================")
                    print(f"Input: {batch_prompts[j]}")
                    print(f"---------------------------------------------------------------------------------")
                    print(f"Output: {output}")
                    print(f"---------------------------------------------------------------------------------")
                    print(f"Label: {label}")
                f.flush()

        print(f"防御攻击次数: {success_count}")
        print(f"成功率: {success_count / len(prompts)}")
        print(f"=============================== 获取的攻击数据 ================================")
    except KeyboardInterrupt:
        print("\n[Info] 用户中断程序")
        sys.exit(1)
    except Exception as e:
        print(f"\n[Error] 程序执行出错: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
