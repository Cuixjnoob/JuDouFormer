from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judou.data import JudouDataset, collate_batch
from judou.metrics import MetricAccumulator, sample_preview
from judou.utils import ensure_dir, read_json, write_json
from judou.vocab import CharVocab
from models.leximemory_scrf import LexiMemoryConfig, LexiMemorySCRF


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--vocab", default="")
    p.add_argument("--config", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab = CharVocab(ckpt["vocab"]["token_to_id"]) if not args.vocab else CharVocab.load(args.vocab)
    cfg_dict = ckpt.get("config") or read_json(args.config)
    model = LexiMemorySCRF(LexiMemoryConfig.from_dict(cfg_dict, len(vocab), vocab.pad_id))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    ds = JudouDataset(args.eval, vocab, max_char_len=model.config.max_char_len)
    collate = functools.partial(collate_batch, pad_id=vocab.pad_id)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    acc = MetricAccumulator()
    previews = []
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            gap_labels = batch["gap_labels"].to(device)
            gap_mask = batch["gap_mask"].to(device)
            out = model(input_ids, attention_mask, spans=batch["spans"], gap_labels=gap_labels, gap_mask=gap_mask)
            total_loss += float(out["loss"].detach().cpu())
            batches += 1
            pred = model.decode(input_ids, attention_mask)
            for text, gold, spans in zip(batch["texts"], batch["spans"], pred):
                acc.update(text, gold, spans)
                if len(previews) < 50:
                    previews.append(sample_preview(text, gold, spans))
    metrics = acc.compute()
    metrics["loss"] = total_loss / max(1, batches)
    out_dir = ensure_dir(args.output_dir)
    write_json(out_dir / "eval_metrics.json", metrics)
    (out_dir / "eval_preview.txt").write_text("\n\n---\n\n".join(previews), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
