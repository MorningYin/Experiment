# safe_sae_loader.py
# 用法：
#   from safe_sae_loader import safe_load_sae
#   sae = safe_load_sae("andyrdt/saes-qwen2.5-7b-instruct", "resid_post_layer_3/trainer_1")

from pathlib import Path
import json, re, torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from sae_lens import SAE

# 尝试导入 SimpleSAE（如果存在）
try:
    from simple_sae import SimpleSAE
    HAS_SIMPLE_SAE = True
except ImportError:
    HAS_SIMPLE_SAE = False
    SimpleSAE = None

def _find_W_dec(ckpt: dict):
    """在 checkpoint 字典里尽最大可能找到 W_dec（或 decoder.weight）。"""
    cand = [
        "W_dec", "decoder.W_dec", "sae.W_dec", "model.W_dec",
        "autoencoder.W_dec", "W_dec.weight", "decoder.weight",
        "sae.decoder.weight", "autoencoder.decoder.weight",
    ]
    for k in cand:
        v = ckpt.get(k, None)
        if isinstance(v, torch.Tensor):
            return v
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        for k, v in ckpt["state_dict"].items():
            if isinstance(v, torch.Tensor) and ("W_dec" in k or "decoder.weight" in k):
                return v
    for top in ["model", "sae", "autoencoder"]:
        inner = ckpt.get(top, None)
        if isinstance(inner, dict) and isinstance(inner.get("state_dict"), dict):
            for k, v in inner["state_dict"].items():
                if isinstance(v, torch.Tensor) and ("W_dec" in k or "decoder.weight" in k):
                    return v
    return None

def _guess_hook_point(p: Path) -> str:
    s = str(p).lower()
    return "resid_post" if re.search(r"resid[_\-]?post", s) else "resid_post"

def _load_json_if_exists(p: Path):
    try:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

def _find_all_weights(ckpt: dict):
    """从 checkpoint 中提取所有 SAE 权重。"""
    weights = {}
    # 常见的权重键名
    weight_keys = [
        "W_enc", "W_dec", "b_enc", "b_dec",
        "encoder.weight", "decoder.weight", "encoder.bias", "decoder.bias",
        "W_enc.weight", "W_dec.weight", "W_enc.bias", "W_dec.bias",
    ]
    
    # 直接查找
    for key in weight_keys:
        if key in ckpt and isinstance(ckpt[key], torch.Tensor):
            weights[key] = ckpt[key]
    
    # 在 state_dict 中查找
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        for key, value in ckpt["state_dict"].items():
            if isinstance(value, torch.Tensor):
                # 移除前缀（如 "sae." 或 "model."）
                clean_key = key.split(".", 1)[-1] if "." in key else key
                if clean_key in weight_keys or any(wk in clean_key for wk in ["W_enc", "W_dec", "b_enc", "b_dec", "encoder", "decoder"]):
                    weights[clean_key] = value
    
    # 在嵌套结构中查找
    for top in ["model", "sae", "autoencoder"]:
        if top in ckpt and isinstance(ckpt[top], dict):
            if "state_dict" in ckpt[top]:
                for key, value in ckpt[top]["state_dict"].items():
                    if isinstance(value, torch.Tensor):
                        clean_key = key.split(".", 1)[-1] if "." in key else key
                        if clean_key not in weights:
                            weights[clean_key] = value
    
    return weights

def _ensure_cfg_json(dir_path: Path) -> Path:
    """若缺 cfg.json，则基于 ae.pt / config.json 自动生成最小可用 cfg.json。"""
    cfg = dir_path / "cfg.json"
    if cfg.exists():
        return cfg

    ae = dir_path / "ae.pt"
    if not ae.exists():
        raise FileNotFoundError(f"缺少 {ae}")

    ckpt = torch.load(ae, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise ValueError("ae.pt 不是字典格式")

    W_dec = _find_W_dec(ckpt)
    if W_dec is None:
        raise KeyError("未在 ae.pt 中找到 W_dec（或 decoder.weight）")

    d_sae, d_in = int(W_dec.shape[0]), int(W_dec.shape[1])

    # 推断 dtype
    dtype_str = str(W_dec.dtype).replace("torch.", "")
    # 将 torch dtype 转换为 sae_lens 期望的格式
    dtype_map = {
        "float32": "float32",
        "float16": "float16",
        "bfloat16": "bfloat16",
    }
    inferred_dtype = dtype_map.get(dtype_str, "float32")

    conf = _load_json_if_exists(dir_path / "config.json")
    cfg_data = {
        "hook_point": conf.get("hook_point") or conf.get("hook_name") or _guess_hook_point(dir_path),
        "activation_fn": conf.get("activation_fn") or "relu",
        "d_in": d_in,
        "d_sae": d_sae,
        "scaling_factor": conf.get("scaling_factor", 1.0),
        "dtype": conf.get("dtype") or inferred_dtype,  # 添加 dtype 字段
    }
    if "normalize_activations" in conf:
        cfg_data["normalize_activations"] = conf["normalize_activations"]

    cfg.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg

def _load_from_ae_pt(dir_path: Path):
    """直接从 ae.pt 文件加载 SAE（当没有 sae_weights.safetensors 时）。"""
    ae = dir_path / "ae.pt"
    if not ae.exists():
        raise FileNotFoundError(f"缺少 {ae}")
    
    cfg_path = dir_path / "cfg.json"
    if not cfg_path.exists():
        _ensure_cfg_json(dir_path)
    
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ae, map_location="cpu")
    
    # 提取权重
    weights = _find_all_weights(ckpt)
    
    # 标准化权重键名（sae_lens 期望的格式）
    state_dict = {}
    if "W_enc" in weights:
        state_dict["W_enc"] = weights["W_enc"]
    elif "encoder.weight" in weights:
        state_dict["W_enc"] = weights["encoder.weight"]
    
    if "W_dec" in weights:
        state_dict["W_dec"] = weights["W_dec"]
    elif "decoder.weight" in weights:
        state_dict["W_dec"] = weights["decoder.weight"]
    
    if "b_enc" in weights:
        state_dict["b_enc"] = weights["b_enc"]
    elif "encoder.bias" in weights:
        state_dict["b_enc"] = weights["encoder.bias"]
    
    if "b_dec" in weights:
        state_dict["b_dec"] = weights["b_dec"]
    elif "decoder.bias" in weights:
        state_dict["b_dec"] = weights["decoder.bias"]
    
    # 如果权重键名不标准，尝试从原始 checkpoint 中提取
    if not state_dict:
        # 尝试直接使用整个 checkpoint 作为 state_dict
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    
    # 创建 SAE 对象（from_dict 只需要 config_dict）
    sae = SAE.from_dict(cfg_dict)
    
    # 加载权重
    if state_dict:
        # 尝试加载权重，忽略不匹配的键
        sae.load_state_dict(state_dict, strict=False)
    
    return sae

def safe_load_sae(release: str, sae_id: str):
    """
    先按原方式加载；若因缺 cfg.json 404，则：
      1) 仅下载该子目录到本地缓存
      2) 自动生成 cfg.json
      3) 用本地加载（from_pretrained_local）返回 SAE
    """
    try:
        return SAE.from_pretrained(release, sae_id)
    except (EntryNotFoundError, RepositoryNotFoundError) as e:
        # 只处理 "缺 cfg.json" 这类情况；其它错误继续抛出
        msg = str(e).lower()
        if "cfg.json" not in msg:
            raise

        # 将指定子目录快照到本地
        local_root = Path(snapshot_download(
            repo_id=release,
            allow_patterns=[f"{sae_id}/*"],  # 只抓相关子目录
        ))
        local_dir = local_root / sae_id
        if not local_dir.exists():
            # 某些仓库结构里目录可能有前缀；兜底再找一层
            # 但尽量不写“屎山逻辑”，保持干净：若不存在就报错提示路径
            raise FileNotFoundError(f"本地未找到子目录: {local_dir}")

        # 生成 cfg.json（仅当缺失）
        _ensure_cfg_json(local_dir)

        # 检查是否有 sae_weights.safetensors（标准格式）
        safetensors_path = local_dir / "sae_weights.safetensors"
        if safetensors_path.exists():
        # 优先使用 SAE 的本地加载 API
        if hasattr(SAE, "from_pretrained_local"):
            return SAE.from_pretrained_local(local_dir)
        # 兼容旧版本：有的版本叫 load_from_pretrained / load_from_disk
        if hasattr(SAE, "load_from_pretrained"):
            return SAE.load_from_pretrained(local_dir)
        if hasattr(SAE, "load_from_disk"):
            return SAE.load_from_disk(local_dir)

        # 如果没有 safetensors，尝试从 ae.pt 直接加载
        ae_pt_path = local_dir / "ae.pt"
        if ae_pt_path.exists():
            # 优先尝试使用 SimpleSAE（更简单直接）
            if HAS_SIMPLE_SAE:
                try:
                    return SimpleSAE.from_pt_file(ae_pt_path)
                except Exception as e:
                    print(f"[warn] SimpleSAE 加载失败: {e}，尝试其他方法...")
            
            # 备选方案：使用 sae_lens 的加载方法
            try:
                return _load_from_ae_pt(local_dir)
            except Exception as e:
                # 如果直接加载失败，尝试使用标准 API（可能会失败，但至少尝试一下）
                if hasattr(SAE, "load_from_disk"):
                    try:
                        return SAE.load_from_disk(local_dir)
                    except:
                        pass
                raise RuntimeError(f"无法从 ae.pt 加载 SAE: {e}")

        # 若以上方法都失败
        raise RuntimeError(
            f"未找到有效的 SAE 权重文件。"
            f"期望找到 sae_weights.safetensors 或 ae.pt，但在 {local_dir} 中未找到。"
        )
