import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SAE(nn.Module):
    """ReLU -> (可选SoftThreshold) -> (可选TopK) 的 SAE（推理版）"""
    def __init__(self, d_in: int, d_sae: int, k: int = 0, threshold: float = 0.0):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = int(k)
        self.threshold = float(threshold)

        # 参数与你的 ckpt 对齐后的名字
        self.W_enc = nn.Parameter(torch.empty(d_sae, d_in))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_in, d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))

    @torch.no_grad()
    def _apply_topk(self, z: torch.Tensor) -> torch.Tensor:
        if self.k <= 0 or self.k >= z.shape[-1]:
            return z
        kth = torch.topk(z, self.k, dim=-1).values[..., -1].unsqueeze(-1)
        return torch.where(z >= kth, z, z.new_zeros(()))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.relu(x @ self.W_enc.T + self.b_enc)
        if self.threshold > 0:
            # 软阈值 (soft-shrink)，与部分实现的 threshold 含义一致
            z = torch.sign(z) * F.relu(z.abs() - self.threshold)
        z = self._apply_topk(z)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec.T + self.b_dec

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


def load_sae_from_pt(pt_path: str) -> SAE:
    """从 ae.pt 加载并构造 SAE（自动推断维度并映射键名）"""
    state_raw = torch.load(pt_path, map_location="cpu")
    # 尺寸推断：优先用 decoder.weight
    W_dec = state_raw["decoder.weight"]  # [d_sae, d_in]
    d_in, d_sae = W_dec.shape

    # 超参（可选）
    k = int(state_raw.get("k", 0))
    threshold = float(state_raw.get("threshold", 0.0))

    sae = SAE(d_in=d_in, d_sae=d_sae, k=k, threshold=threshold)

    # 键名映射
    remapped = {
        "W_enc": state_raw["encoder.weight"],   # [d_in, d_sae]
        "b_enc": state_raw["encoder.bias"],     # [d_sae]
        "W_dec": state_raw["decoder.weight"],   # [d_sae, d_in]
        "b_dec": state_raw["b_dec"],            # [d_in]
    }

    sae.load_state_dict(remapped, strict=False)
    print("[SAE] shapes: d_in =", d_in, "d_sae =", d_sae, "k =", k, "threshold =", threshold)

    return sae
