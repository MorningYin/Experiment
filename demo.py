from modelscope.hub.snapshot_download import snapshot_download

snapshot_download(
    model_id="LLM-Research/Meta-Llama-3.1-8B-Instruct",
    cache_dir="/root/autodl-tmp/models",
    allow_patterns=["*.safetensors", "*.json", "*.txt"],   # ✅ 只下载你需要的文件
    ignore_patterns=["original/*"]                         # ✅ 跳过原始 checkpoint
)