"""Dual-Injection Soft Prompt Style Adapter, Style Bank & Offline Text Bridge."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HiTNeuralGIV2Config


class SoftPromptStyleAdapter(nn.Module):
    """Maps a compact external style tensor `[B, N_p, prompt_dim]` to:
      1. Deep Prefix K/V tensors `[B, active_layers, 2, N_p, D_b]` for Bottleneck attention
      2. Global style conditioning vector `style_cond [B, D_s]` for ZeroInitFiLM2d in Decoder

    Uses a lean low-rank bottleneck (`prompt_dim -> 64 -> depth*2*D_b`, ~0.75M total params)
    and supports `start_layer` slicing so Delta frames only project active tail layers.
    """

    def __init__(self, config: HiTNeuralGIV2Config, rank_dim: int = 64) -> None:
        super().__init__()
        self.prompt_tokens = config.prompt_tokens
        self.prompt_dim = config.prompt_dim
        self.depth = config.bottleneck_depth
        self.d_bottleneck = config.d_bottleneck
        self.d_shallow = config.d_shallow
        self.rank_dim = rank_dim

        # Low-rank per-layer K/V projection from external prompt tokens [B, N_p, prompt_dim]
        self.kv_down = nn.Linear(config.prompt_dim, rank_dim, bias=False)
        self.kv_up = nn.Linear(
            rank_dim,
            config.bottleneck_depth * 2 * config.d_bottleneck,
            bias=False,
        )
        nn.init.normal_(self.kv_down.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.kv_up.weight, mean=0.0, std=0.02)

        # Pooled conditioning vector for Stage 4 Decoder ZeroInitFiLM2d
        self.cond_mlp = nn.Sequential(
            nn.Linear(config.prompt_dim, config.d_shallow),
            nn.GELU(),
            nn.Linear(config.d_shallow, config.d_shallow),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def forward(
        self,
        style_prompt: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        start_layer: int = 0,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Return `(prompt_kv [B, active_layers, 2, N_p, D_b] or None, prompt_bias, style_cond)`."""
        if style_prompt is None:
            zeros_cond = torch.zeros(batch_size, self.d_shallow, device=device, dtype=dtype)
            return None, None, zeros_cond

        sp = style_prompt.to(device=device, dtype=dtype)
        if sp.shape[0] == 1 and batch_size > 1:
            sp = sp.expand(batch_size, -1, -1)

        active_layers = self.depth - start_layer
        h_rank = self.kv_down(sp)  # [B, N_p, rank_dim]
        if start_layer == 0:
            kv = self.kv_up(h_rank)
        else:
            stride = 2 * self.d_bottleneck
            w_slice = self.kv_up.weight[start_layer * stride : self.depth * stride]
            kv = F.linear(h_rank, w_slice)
        kv = kv.view(batch_size, sp.shape[1], active_layers, 2, self.d_bottleneck)
        prompt_kv = kv.permute(0, 2, 3, 1, 4).contiguous()

        # Smooth magnitude gate: when sp == 0, bias ≈ -9.21 suppresses prefix softmax mass to < 2e-6
        mag = sp.float().pow(2).mean(dim=(1, 2)).clamp_min(1e-12).sqrt()
        alpha = torch.tanh(mag * 20.0).clamp(min=1e-4, max=1.0)
        prompt_bias = torch.log(alpha).view(batch_size, 1, 1, 1).expand(-1, -1, -1, sp.shape[1])

        pooled = sp.mean(dim=1)  # [B, prompt_dim]
        cond_gate = torch.tanh(mag * 20.0).to(dtype=dtype).view(batch_size, 1)
        style_cond = self.cond_mlp(pooled) * cond_gate  # [B, D_s]
        return prompt_kv, prompt_bias, style_cond


class OfflineTextPromptBridge(nn.Module):
    """Reserved offline text-embedding -> Soft Prompt projector (zero online engine cost).

    Generates `[B, N_p, prompt_dim]` style packs from frozen CLIP/text embeddings offline;
    resulting tensors can be saved as lightweight `.safetensors` style packs or baked into TRT.
    """

    def __init__(
        self,
        text_dim: int = 512,
        prompt_tokens: int = 8,
        prompt_dim: int = 512,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.prompt_tokens = prompt_tokens
        self.prompt_dim = prompt_dim
        self.net = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, prompt_tokens * prompt_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        out = self.net(text_emb)
        return out.view(text_emb.shape[0], self.prompt_tokens, self.prompt_dim)


def _save_single_tensor_safetensors(path: Path, name: str, tensor: torch.Tensor) -> None:
    """Zero-dependency single-tensor Safetensors writer matching repo safetensors_io format."""
    t_cpu = tensor.detach().contiguous().cpu().to(torch.float16)
    raw = t_cpu.numpy().tobytes()
    header = {
        name: {
            "dtype": "F16",
            "shape": list(t_cpu.shape),
            "data_offsets": [0, len(raw)],
        }
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb = hb + b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(raw)


def _load_single_tensor_safetensors(path: Path) -> Tuple[str, torch.Tensor]:
    import numpy as np

    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        name, meta = next(iter(header.items()))
        start, end = meta["data_offsets"]
        buf = f.read(end)[start:end]
    dtype_map = {"F16": np.float16, "F32": np.float32}
    arr = np.frombuffer(buf, dtype=dtype_map[meta["dtype"]]).reshape(meta["shape"]).copy()
    return name, torch.from_numpy(arr)


class StylePromptBank(nn.Module):
    """Stores named Soft Prompt style packs (`pbr_default` + artistic styles) and blends smoothly."""

    def __init__(self, prompt_tokens: int = 8, prompt_dim: int = 512) -> None:
        super().__init__()
        self.prompt_tokens = prompt_tokens
        self.prompt_dim = prompt_dim
        self.register_buffer(
            "pbr_default",
            torch.zeros(1, prompt_tokens, prompt_dim, dtype=torch.float32),
            persistent=True,
        )
        self.prompts = nn.ParameterDict()

    def add_style(self, name: str, init_std: float = 0.02) -> nn.Parameter:
        if name == "pbr_default":
            raise ValueError("'pbr_default' is reserved as exact-zero lossless PBR baseline")
        param = nn.Parameter(
            torch.randn(1, self.prompt_tokens, self.prompt_dim, dtype=torch.float32) * init_std
        )
        self.prompts[name] = param
        return param

    def get(self, name: str) -> torch.Tensor:
        if name == "pbr_default":
            return self.pbr_default
        return self.prompts[name]

    def blend(self, name_a: str, name_b: str, alpha: float) -> torch.Tensor:
        pa = self.get(name_a)
        pb = self.get(name_b).to(device=pa.device, dtype=pa.dtype)
        return (1.0 - float(alpha)) * pa + float(alpha) * pb

    def save_style(self, name: str, path: Union[str, Path]) -> int:
        p = Path(path)
        _save_single_tensor_safetensors(p, f"style.{name}", self.get(name))
        return p.stat().st_size

    def load_style(self, name: str, path: Union[str, Path]) -> nn.Parameter:
        _, t = _load_single_tensor_safetensors(Path(path))
        param = nn.Parameter(t.float())
        self.prompts[name] = param
        return param
