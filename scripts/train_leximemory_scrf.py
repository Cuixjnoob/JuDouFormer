from __future__ import annotations

import argparse
import functools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judou.data import JudouDataset, collate_batch
from judou.metrics import MetricAccumulator, sample_preview
from judou.utils import Timer, WarmupCosineScheduler, append_jsonl, ensure_dir, get_lr, read_json, set_seed, write_json
from judou.vocab import CharVocab
from models.leximemory_scrf import LexiMemoryConfig, LexiMemorySCRF


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Pool-sort batches by sequence length while keeping epoch-level randomness."""

    def __init__(self, lengths: list[int], batch_size: int, pool_size: int, seed: int = 42, drop_last: bool = False):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = max(pool_size, batch_size)
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            pool = indices[start : start + self.pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])
            for batch_start in range(0, len(pool), self.batch_size):
                batch = pool[batch_start : batch_start + self.batch_size]
                if len(batch) == self.batch_size or (batch and not self.drop_last):
                    batches.append(batch)
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--pretrained-encoder", default="")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--bucket-by-length", action="store_true")
    p.add_argument("--bucket-pool-size", type=int, default=4096)
    return p.parse_args()


def filter_by_lmax(ds: JudouDataset, lmax: int) -> None:
    kept = []
    dropped = 0
    for ex in ds.examples:
        if all((b - a + 1) <= lmax for a, b in ex.spans):
            kept.append(ex)
        else:
            dropped += 1
    ds.examples = kept
    ds.stats["skipped_span_too_long"] = dropped
    ds.stats["valid_after_lmax"] = len(kept)
    if not kept:
        raise ValueError(f"all examples filtered by lmax_span={lmax}")


def make_model(config_path: str, vocab: CharVocab) -> LexiMemorySCRF:
    cfg_dict = read_json(config_path)
    cfg = LexiMemoryConfig.from_dict(cfg_dict, vocab_size=len(vocab), pad_id=vocab.pad_id)
    return LexiMemorySCRF(cfg)


def autocast_context(device: torch.device, bf16: bool, fp16: bool):
    if device.type != "cuda" or not (bf16 or fp16):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    if bf16 and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if bf16 and not torch.cuda.is_bf16_supported():
        print("warning: bf16 requested but unsupported; falling back to fp16 autocast")
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16)


@torch.no_grad()
def evaluate(model: LexiMemorySCRF, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> tuple[dict[str, float], list[str]]:
    model.eval()
    acc = MetricAccumulator()
    total_loss = 0.0
    total_batches = 0
    previews: list[str] = []
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        gap_labels = batch["gap_labels"].to(device)
        gap_mask = batch["gap_mask"].to(device)
        out = model(input_ids, attention_mask, spans=batch["spans"], gap_labels=gap_labels, gap_mask=gap_mask)
        total_loss += float(out["loss"].detach().cpu())
        total_batches += 1
        pred = model.decode(input_ids, attention_mask)
        for text, gold, spans in zip(batch["texts"], batch["spans"], pred):
            acc.update(text, gold, spans)
            if len(previews) < 20:
                previews.append(sample_preview(text, gold, spans))
    metrics = acc.compute()
    metrics["loss"] = total_loss / max(1, total_batches)
    return metrics, previews


def save_checkpoint(path: Path, model: LexiMemorySCRF, optimizer: torch.optim.Optimizer, scheduler: WarmupCosineScheduler, step: int, config: dict[str, Any], vocab: CharVocab, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "step": step,
            "config": config,
            "vocab": vocab.to_dict(),
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    vocab = CharVocab.load(args.vocab)
    cfg_dict = read_json(args.config)
    set_seed(int(cfg_dict.get("seed", 42)))
    model = make_model(args.config, vocab)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    elif args.pretrained_encoder:
        ckpt = torch.load(args.pretrained_encoder, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(f"loaded pretrained encoder with missing={len(missing)} unexpected={len(unexpected)}")

    train_ds = JudouDataset(args.train, vocab, max_char_len=model.config.max_char_len)
    valid_ds = JudouDataset(args.valid, vocab, max_char_len=model.config.max_char_len)
    filter_by_lmax(train_ds, model.config.lmax_span)
    filter_by_lmax(valid_ds, model.config.lmax_span)
    collate = functools.partial(collate_batch, pad_id=vocab.pad_id)
    if args.bucket_by_length:
        lengths = [len(ex.unsegmented) for ex in train_ds.examples]
        batch_sampler = LengthBucketBatchSampler(
            lengths,
            batch_size=args.batch_size,
            pool_size=args.bucket_pool_size,
            seed=int(cfg_dict.get("seed", 42)),
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            collate_fn=collate,
            pin_memory=device.type == "cuda",
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate,
            pin_memory=device.type == "cuda",
        )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = WarmupCosineScheduler(optimizer, max_steps=max(1, args.max_steps), warmup_steps=args.warmup_steps)
    start_step = 0
    best_f1 = -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_f1 = float(ckpt.get("metrics", {}).get("best_valid_f1", -1.0))

    use_fp16_scaler = device.type == "cuda" and args.fp16 and not args.bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    write_json(out_dir / "config.json", {"args": vars(args), "model_config": model.config.to_dict(), "train_stats": train_ds.stats, "valid_stats": valid_ds.stats})

    timer = Timer()
    step = start_step
    micro = 0
    running = {"loss": 0.0, "semicrf": 0.0, "gap": 0.0, "count": 0}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_steps:
        for batch in train_loader:
            if step >= args.max_steps:
                break
            if args.max_hours and timer.elapsed > args.max_hours * 3600:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            gap_labels = batch["gap_labels"].to(device)
            gap_mask = batch["gap_mask"].to(device)
            with autocast_context(device, args.bf16, args.fp16):
                out = model(input_ids, attention_mask, spans=batch["spans"], gap_labels=gap_labels, gap_mask=gap_mask)
                loss = out["loss"] / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            running["loss"] += float(out["loss"].detach().cpu())
            running["semicrf"] += float(out["semicrf_loss"].detach().cpu())
            running["gap"] += float(out["gap_bce_loss"].detach().cpu())
            running["count"] += 1
            if micro % args.grad_accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % 10 == 0 or step == 1:
                    denom = max(1, running["count"])
                    append_jsonl(
                        out_dir / "train_log.jsonl",
                        {
                            "step": step,
                            "lr": get_lr(optimizer),
                            "loss": running["loss"] / denom,
                            "semicrf_loss": running["semicrf"] / denom,
                            "gap_bce_loss": running["gap"] / denom,
                            "elapsed_sec": timer.elapsed,
                        },
                    )
                    running = {"loss": 0.0, "semicrf": 0.0, "gap": 0.0, "count": 0}

                if step % args.eval_every == 0 or step == args.max_steps:
                    metrics, previews = evaluate(model, valid_loader, device)
                    metrics["step"] = step
                    metrics["best_valid_f1"] = max(best_f1, metrics["boundary_f1"])
                    append_jsonl(out_dir / "train_log.jsonl", {"eval": metrics})
                    (out_dir / "predictions_valid_preview.txt").write_text("\n\n---\n\n".join(previews), encoding="utf-8")
                    if metrics["boundary_f1"] > best_f1:
                        best_f1 = metrics["boundary_f1"]
                        save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, step, cfg_dict, vocab, metrics)
                    model.train()

                if step % args.save_every == 0:
                    save_checkpoint(ckpt_dir / f"step_{step}.pt", model, optimizer, scheduler, step, cfg_dict, vocab, {"best_valid_f1": best_f1})
        if args.max_hours and timer.elapsed > args.max_hours * 3600:
            break

    final_metrics, previews = evaluate(model, valid_loader, device)
    final_metrics["step"] = step
    final_metrics["best_valid_f1"] = best_f1
    final_metrics["elapsed_sec"] = timer.elapsed
    write_json(out_dir / "metrics_summary.json", final_metrics)
    (out_dir / "predictions_valid_preview.txt").write_text("\n\n---\n\n".join(previews), encoding="utf-8")
    save_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, step, cfg_dict, vocab, final_metrics)
    if not (ckpt_dir / "best.pt").exists():
        save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, step, cfg_dict, vocab, final_metrics)
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
