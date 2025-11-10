#!/usr/bin/env python3
"""
HuggingFace模型自动下载工具
自动配置模型路径并下载模型到 /root/autodl-tmp/Projects
"""

import os
from pathlib import Path

# 配置模型存储路径
MODEL_BASE_PATH = Path("/root/autodl-tmp/Projects")
MODEL_BASE_PATH.mkdir(parents=True, exist_ok=True)

# 设置HuggingFace相关环境变量
os.environ["HF_HOME"] = str(MODEL_BASE_PATH)
os.environ["TRANSFORMERS_CACHE"] = str(MODEL_BASE_PATH / "transformers_cache")
os.environ["HF_DATASETS_CACHE"] = str(MODEL_BASE_PATH / "datasets_cache")
os.environ["HF_HUB_CACHE"] = str(MODEL_BASE_PATH / "hub_cache")
os.environ["HF_ASSETS_CACHE"] = str(MODEL_BASE_PATH / "assets_cache")


def setup_huggingface_paths(use_mirror: bool = True):
    """
    配置HuggingFace的所有路径到指定目录
    
    Args:
        use_mirror: 是否使用国内镜像站 (hf-mirror.com)
    """
    cache_dirs = {
        "transformers_cache": MODEL_BASE_PATH / "transformers_cache",
        "datasets_cache": MODEL_BASE_PATH / "datasets_cache",
        "hub_cache": MODEL_BASE_PATH / "hub_cache",
        "assets_cache": MODEL_BASE_PATH / "assets_cache",
    }
    
    for path in cache_dirs.values():
        path.mkdir(parents=True, exist_ok=True)
        print(f"✓ 已创建缓存目录: {path}")
    
    # 设置环境变量
    env_vars = {
        "HF_HOME": str(MODEL_BASE_PATH),
        "TRANSFORMERS_CACHE": str(cache_dirs["transformers_cache"]),
        "HF_DATASETS_CACHE": str(cache_dirs["datasets_cache"]),
        "HF_HUB_CACHE": str(cache_dirs["hub_cache"]),
        "HF_ASSETS_CACHE": str(cache_dirs["assets_cache"]),
    }
    
    # 配置镜像站
    if use_mirror:
        env_vars["HF_ENDPOINT"] = "https://hf-mirror.com"
        print(f"✓ 已启用 HuggingFace 镜像站: https://hf-mirror.com")
    else:
        # 如果之前设置了镜像，清除它
        if "HF_ENDPOINT" in os.environ:
            del os.environ["HF_ENDPOINT"]
    
    for key, value in env_vars.items():
        os.environ[key] = value
    
    print(f"\n✓ HuggingFace路径已配置到: {MODEL_BASE_PATH}")
    return cache_dirs

if __name__ == "__main__":
    setup_huggingface_paths()