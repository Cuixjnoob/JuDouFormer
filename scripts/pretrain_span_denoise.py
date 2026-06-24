from __future__ import annotations

import argparse
import functools
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judou.data import JudouDataset, collate_batch
from judou.utils import Timer, WarmupCosineScheduler, append_jsonl, ensure_dir, get_lr, read_json, set_seed, write_json
from judou.vocab import CharVocab
from models.leximemory_scrf import LexiMemoryConfig, LexiMemorySCRF


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--resume", default="")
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
    return p.parse_args()


def autocast_context(device: torch.device, bf16: bool, fp16: bool):
    if device.type != "cuda" or not (bf16 or fp16):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    if bf16 and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16)


def make_masked_inputs(input_ids: torch.Tensor, attention_mask: torch.Tensor, mask_id: int, pad_id: int, mask_prob: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
    labels = input_ids.clone()
    masked = torch.zeros_like(attention_mask, dtype=torch.bool)
    bsz, n = input_ids.shape
    rng = random.Random()
    for b in range(bsz):
        valid_len = int(attention_mask[b].long().sum().item())
        pos = 0
        while pos < valid_len:
            if rng.random() < mask_prob:
                span_len = rng.randint(1, 6)
                end = min(valid_len, pos + span_len)
                masked[b, pos:end] = True
                pos = end
            else:
                pos += 1
    masked &= attention_mask
    if not masked.any():
        masked[:, 0] = attention_mask[:, 0]
    inputs = input_ids.clone()
    inputs[masked] = mask_id
    labels[~masked] = -100
    labels[input_ids == pad_id] = -100
    return inputs, labels


@torch.no_grad()
def evaluate_mlm(model: LexiMemorySCRF, loader: DataLoader, device: torch.device, vocab: CharVocab) -> dict[str, float]:
    model.eval()
    total = 0.0
    batches = 0
    correct = 0
    count = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        masked_ids, labels = make_masked_inputs(input_ids, attention_mask, vocab.mask_id, vocab.pad_id)
        logits = model.forward_mlm(masked_ids, attention_mask)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        total += float(loss.detach().cpu())
        batches += 1
        pred = logits.argmax(dim=-1)
        valid = labels != -100
        correct += int((pred[valid] == labels[valid]).sum().item())
        count += int(valid.sum().item())
    return {"mlm_loss": total / max(1, batches), "mlm_accuracy": correct / max(1, count)}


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
    cfg = LexiMemoryConfig.from_dict(cfg_dict, len(vocab), vocab.pad_id)
    model = LexiMemorySCRF(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_ds = JudouDataset(args.train, vocab, max_char_len=cfg.max_char_len)
    valid_ds = JudouDataset(args.valid, vocab, max_char_len=cfg.max_char_len)
    collate = functools.partial(collate_batch, pad_id=vocab.pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = WarmupCosineScheduler(optimizer, args.max_steps, args.warmup_steps)
    step = 0
    best_loss = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        step = int(ckpt.get("step", 0))
        metrics = ckpt.get("metrics", {})
        if isinstance(metrics, dict) and "mlm_loss" in metrics:
            best_loss = float(metrics["mlm_loss"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.fp16 and not args.bf16))
    write_json(out_dir / "config.json", {"args": vars(args), "model_config": cfg.to_dict(), "train_stats": train_ds.stats, "valid_stats": valid_ds.stats})
    timer = Timer()
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_steps:
        for batch in train_loader:
            if step >= args.max_steps:
                break
            if args.max_hours and timer.elapsed > args.max_hours * 3600:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            masked_ids, labels = make_masked_inputs(input_ids, attention_mask, vocab.mask_id, vocab.pad_id)
            with autocast_context(device, args.bf16, args.fp16):
                logits = model.forward_mlm(masked_ids, attention_mask)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100) / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1
            if micro % args.grad_accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    append_jsonl(out_dir / "train_log.jsonl", {"step": step, "lr": get_lr(optimizer), "loss": float(loss.detach().cpu()) * args.grad_accum, "elapsed_sec": timer.elapsed})
                if step % args.eval_every == 0 or step == args.max_steps:
                    metrics = evaluate_mlm(model, valid_loader, device, vocab)
                    metrics["step"] = step
                    append_jsonl(out_dir / "train_log.jsonl", {"eval": metrics})
                    if metrics["mlm_loss"] < best_loss:
                        best_loss = metrics["mlm_loss"]
                        save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, step, cfg_dict, vocab, metrics)
        if args.max_hours and timer.elapsed > args.max_hours * 3600:
            break
    metrics = evaluate_mlm(model, valid_loader, device, vocab)
    metrics["step"] = step
    metrics["elapsed_sec"] = timer.elapsed
    write_json(out_dir / "metrics_summary.json", metrics)
    save_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, step, cfg_dict, vocab, metrics)
    if not (ckpt_dir / "best.pt").exists():
        save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, step, cfg_dict, vocab, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
