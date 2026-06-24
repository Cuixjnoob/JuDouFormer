from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judou.data import spans_to_segmented
from judou.vocab import CharVocab
from models.leximemory_scrf import LexiMemoryConfig, LexiMemorySCRF


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocab", default="")
    p.add_argument("--text", required=True)
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab = CharVocab(ckpt["vocab"]["token_to_id"]) if not args.vocab else CharVocab.load(args.vocab)
    cfg = LexiMemoryConfig.from_dict(ckpt["config"], len(vocab), vocab.pad_id)
    model = LexiMemorySCRF(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    text = args.text.strip().replace("/", "")
    ids = vocab.encode(text, max_len=cfg.max_char_len)
    used_text = text[: len(ids)]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(input_ids, dtype=torch.bool)
    spans = model.decode(input_ids, mask)[0]
    print(spans_to_segmented(used_text, spans))


if __name__ == "__main__":
    main()
