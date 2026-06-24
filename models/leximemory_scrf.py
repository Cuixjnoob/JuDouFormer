from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .semicrf import NEG_INF, semi_crf_nll, viterbi_decode
from .transformer_blocks import PreNormTransformerBlock


@dataclass
class LexiMemoryConfig:
    vocab_size: int
    pad_id: int = 0
    d_model: int = 256
    num_layers: int = 4
    num_heads: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1
    max_char_len: int = 256
    memory_hidden: int = 128
    lmax_span: int = 32
    span_len_emb_dim: int = 32
    gap_aux_weight: float = 0.05

    @classmethod
    def from_dict(cls, data: dict[str, Any], vocab_size: int, pad_id: int) -> "LexiMemoryConfig":
        merged = dict(data)
        merged["vocab_size"] = vocab_size
        merged["pad_id"] = pad_id
        return cls(**{k: v for k, v in merged.items() if k in cls.__annotations__})

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class LexiMemorySCRF(nn.Module):
    def __init__(self, config: LexiMemoryConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.char_embedding = nn.Embedding(config.vocab_size, d, padding_idx=config.pad_id)
        self.position_embedding = nn.Embedding(config.max_char_len, d)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [PreNormTransformerBlock(d, config.num_heads, config.ffn_dim, config.dropout) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(d)
        self.bimemory = nn.GRU(
            input_size=d,
            hidden_size=config.memory_hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.mem_proj = nn.Linear(2 * config.memory_hidden, d)
        self.len_embedding = nn.Embedding(config.lmax_span, config.span_len_emb_dim)
        span_dim = d * 5 + config.span_len_emb_dim
        self.span_mlp = nn.Sequential(
            nn.LayerNorm(span_dim),
            nn.Linear(span_dim, d),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, 1),
        )
        gap_dim = d * 4
        self.gap_mlp = nn.Sequential(
            nn.LayerNorm(gap_dim),
            nn.Linear(gap_dim, d),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, 1),
        )
        self.mlm_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.vocab_size))

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n = input_ids.shape
        if n > self.config.max_char_len:
            raise ValueError(f"sequence length {n} exceeds max_char_len {self.config.max_char_len}")
        pos = torch.arange(n, device=input_ids.device)[None, :].expand(bsz, n)
        x = self.char_embedding(input_ids) + self.position_embedding(pos)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, attention_mask)
        h = self.final_norm(x)
        mem, _ = self.bimemory(h)
        mem = self.mem_proj(mem)
        h = h * attention_mask.unsqueeze(-1).to(h.dtype)
        mem = mem * attention_mask.unsqueeze(-1).to(mem.dtype)
        return h, mem

    def compute_span_scores(self, h: torch.Tensor, mem: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, n, d = h.shape
        lmax = min(self.config.lmax_span, n)
        scores = h.new_full((bsz, n, self.config.lmax_span), NEG_INF)
        prefix = torch.cat([h.new_zeros((bsz, 1, d)), h.cumsum(dim=1)], dim=1)
        for l in range(1, lmax + 1):
            count = n - l + 1
            starts = torch.arange(0, count, device=h.device)
            ends = starts + l - 1
            h_start = h[:, starts, :]
            h_end = h[:, ends, :]
            mem_start = mem[:, starts, :]
            mem_end = mem[:, ends, :]
            span_sum = prefix[:, l:, :] - prefix[:, :count, :]
            span_mean = span_sum / float(l)
            len_ids = torch.full((count,), l - 1, dtype=torch.long, device=h.device)
            len_emb = self.len_embedding(len_ids)[None, :, :].expand(bsz, count, -1)
            span_repr = torch.cat([h_start, h_end, span_mean, mem_start, mem_end, len_emb], dim=-1)
            raw = self.span_mlp(span_repr).squeeze(-1)
            valid = attention_mask[:, starts] & attention_mask[:, ends]
            raw = raw.masked_fill(~valid, NEG_INF)
            scores[:, ends, l - 1] = raw.to(scores.dtype)
        return scores

    def compute_gap_logits(self, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if h.size(1) <= 1:
            return h.new_zeros((h.size(0), 0))
        left = h[:, :-1, :]
        right = h[:, 1:, :]
        gap_repr = torch.cat([left, right, left - right, left * right], dim=-1)
        logits = self.gap_mlp(gap_repr).squeeze(-1)
        valid = attention_mask[:, :-1] & attention_mask[:, 1:]
        return logits.masked_fill(~valid, 0.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        spans: list[list[tuple[int, int]]] | None = None,
        gap_labels: torch.Tensor | None = None,
        gap_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | list[list[tuple[int, int]]]]:
        h, mem = self.encode(input_ids, attention_mask)
        span_scores = self.compute_span_scores(h, mem, attention_mask)
        gap_logits = self.compute_gap_logits(h, attention_mask)
        out: dict[str, Any] = {"span_scores": span_scores, "gap_logits": gap_logits}
        if spans is not None:
            semicrf_loss, aux = semi_crf_nll(span_scores, attention_mask, spans)
            gap_loss = span_scores.new_tensor(0.0)
            if gap_labels is not None and gap_mask is not None and gap_logits.numel() > 0:
                bce = F.binary_cross_entropy_with_logits(gap_logits, gap_labels, reduction="none")
                gap_loss = (bce * gap_mask.to(bce.dtype)).sum() / gap_mask.to(bce.dtype).sum().clamp_min(1.0)
            total_loss = semicrf_loss + self.config.gap_aux_weight * gap_loss
            out.update(
                {
                    "loss": total_loss,
                    "semicrf_loss": semicrf_loss.detach(),
                    "gap_bce_loss": gap_loss.detach(),
                    **aux,
                }
            )
        return out

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> list[list[tuple[int, int]]]:
        self.eval()
        h, mem = self.encode(input_ids, attention_mask)
        span_scores = self.compute_span_scores(h, mem, attention_mask)
        return viterbi_decode(span_scores, attention_mask)

    def forward_mlm(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h, _ = self.encode(input_ids, attention_mask)
        return self.mlm_head(h)
