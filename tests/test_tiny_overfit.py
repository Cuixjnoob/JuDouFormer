from __future__ import annotations

import torch

from judou.data import JudouDataset, collate_batch
from judou.vocab import build_vocab_from_texts
from models.leximemory_scrf import LexiMemoryConfig, LexiMemorySCRF


def test_one_training_step() -> None:
    examples = [
        "小则获邑大则得城",
        "非蛇鳝之穴无可寄托者用心躁也",
        "臣闻吏议逐客窃以为过矣",
    ]
    vocab = build_vocab_from_texts(examples)
    ds = JudouDataset("data/sample/tiny_train.jsonl", vocab, max_char_len=96)
    batch = collate_batch([ds[0], ds[1]], vocab.pad_id)
    cfg = LexiMemoryConfig(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        d_model=32,
        num_layers=1,
        num_heads=4,
        ffn_dim=64,
        dropout=0.0,
        max_char_len=96,
        memory_hidden=16,
        lmax_span=12,
        span_len_emb_dim=8,
    )
    model = LexiMemorySCRF(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = model(
        batch["input_ids"],
        batch["attention_mask"],
        spans=batch["spans"],
        gap_labels=batch["gap_labels"],
        gap_mask=batch["gap_mask"],
    )
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
