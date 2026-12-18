
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ToyConfig:
    num_layers: int = 4
    num_experts: int = 8
    top_k: int = 2
    hidden_size: int = 128
    intermediate_size: int = 256
    vocab_size: int = 64


class ToyExpert(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyMoEBlock(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [ToyExpert(cfg.hidden_size, cfg.intermediate_size)
             for _ in range(cfg.num_experts)])
        self.shared_expert = None
        self.shared_expert_gate = None

    def forward(self, hidden_states):
        # 供"未接入引擎"时使用；接入 OffloadEngine 后会被替换
        B, S, D = hidden_states.shape
        x = hidden_states.reshape(-1, D)
        logits = self.gate(x)
        probs = torch.softmax(logits.float(), dim=-1)
        topw, topi = torch.topk(probs, self.top_k, dim=-1)
        topw = (topw / topw.sum(dim=-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)
        for ti in range(x.shape[0]):
            xt = x[ti:ti + 1]
            for j in range(self.top_k):
                e = int(topi[ti, j])
                out[ti:ti + 1] += topw[ti, j] * self.experts[e](xt)
        return out.reshape(B, S, D), logits


class ToyDecoderLayer(nn.Module):
    def __init__(self, cfg: ToyConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size)
        self.norm2 = nn.LayerNorm(cfg.hidden_size)
        self.attn = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp = ToyMoEBlock(cfg)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h)
        h = self.norm2(x)
        mlp_out = self.mlp(h)
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        x = x + mlp_out
        return x


class ToyModel(nn.Module):
    def __init__(self, cfg: ToyConfig | None = None):
        super().__init__()
        self.config = cfg or ToyConfig()
        c = self.config
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [ToyDecoderLayer(c) for _ in range(c.num_layers)])
        self.norm = nn.LayerNorm(c.hidden_size)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, past_key_values=None,
                use_cache: bool = True, **kwargs):
        x = self.embed(input_ids)             # [B, S, D]
        for layer in self.model.layers:
            x = layer(x)
        logits = self.lm_head(self.norm(x))
        return SimpleNamespace(logits=logits, past_key_values=None)
