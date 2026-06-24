from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Strict semantic replay continuation from the exact step_75000.pt checkpoint."
    )
    p.add_argument("--resume", required=True)
    p.add_argument("--strict-train", required=True)
    p.add_argument("--denoise-train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--probe45", default="")
    p.add_argument("--lambda-denoise", type=float, default=0.20)
    p.add_argument("--strict-ratio", type=float, default=0.80)
    p.add_argument("--denoise-ratio", type=float, default=0.20)
    p.add_argument("--max-new-steps", type=int, default=10000)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--lr-encoder", type=float, default=5e-6)
    p.add_argument("--lr-head", type=float, default=2e-5)
    p.add_argument("--lr-denoise-head", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bucket-by-length", action="store_true")
    p.add_argument("--bucket-pool-size", type=int, default=4096)
    p.add_argument("--mask-prob", type=float, default=0.15)
    p.add_argument("--span-len-min", type=int, default=1)
    p.add_argument("--span-len-max", type=int, default=6)
    p.add_argument("--max-denoise-records", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    resume = Path(args.resume)
    if resume.name != "step_75000.pt":
        raise SystemExit(f"--resume must point to step_75000.pt, got: {args.resume}")
    if not resume.exists():
        raise SystemExit(f"required checkpoint not found: {args.resume}")

    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))
    import continue_semantic_replay

    forwarded = [
        "continue_semantic_replay.py",
        "--resume",
        args.resume,
        "--strict-train",
        args.strict_train,
        "--denoise-train",
        args.denoise_train,
        "--valid",
        args.valid,
        "--output-dir",
        args.output_dir,
        "--lambda-denoise",
        str(args.lambda_denoise),
        "--strict-ratio",
        str(args.strict_ratio),
        "--denoise-ratio",
        str(args.denoise_ratio),
        "--max-steps",
        str(args.max_new_steps),
        "--max-hours",
        str(args.max_hours),
        "--lr-encoder",
        str(args.lr_encoder),
        "--lr-head",
        str(args.lr_head),
        "--lr-denoise-head",
        str(args.lr_denoise_head),
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--eval-every",
        str(args.eval_every),
        "--save-every",
        str(args.save_every),
        "--warmup-steps",
        str(args.warmup_steps),
        "--weight-decay",
        str(args.weight_decay),
        "--clip-grad",
        str(args.clip_grad),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--bucket-pool-size",
        str(args.bucket_pool_size),
        "--mask-prob",
        str(args.mask_prob),
        "--span-len-min",
        str(args.span_len_min),
        "--span-len-max",
        str(args.span_len_max),
        "--max-denoise-records",
        str(args.max_denoise_records),
    ]
    if args.probe45:
        probe = Path(args.probe45)
        if probe.exists():
            forwarded.extend(["--probe45", args.probe45])
        else:
            print(f"warning: probe45 file not found, skipping external probe45: {args.probe45}", flush=True)
    if args.bf16:
        forwarded.append("--bf16")
    if args.fp16:
        forwarded.append("--fp16")
    if args.bucket_by_length:
        forwarded.append("--bucket-by-length")

    old_argv = sys.argv
    try:
        sys.argv = forwarded
        continue_semantic_replay.main()
    finally:
        sys.argv = old_argv

    out_dir = Path(args.output_dir)
    src = out_dir / "semantic_replay_report.md"
    dst = out_dir / "semantic_replay_from75000_report.md"
    if src.exists():
        shutil.copyfile(src, dst)


if __name__ == "__main__":
    main()
