#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p outputs results

echo "[1/5] build vocab"
python scripts/build_vocab.py \
  --train data/sample/tiny_train.jsonl \
  --output outputs/smoke_vocab.json \
  --min-freq 1 \
  --max-char-len 96

echo "[2/5] unit tests"
python -m pytest -q tests

echo "[3/5] tiny train"
python scripts/train_leximemory_scrf.py \
  --train data/sample/tiny_train.jsonl \
  --valid data/sample/tiny_valid.jsonl \
  --vocab outputs/smoke_vocab.json \
  --config configs/tiny_smoke.json \
  --output-dir results/smoke_leximemory_scrf \
  --max-steps 80 \
  --batch-size 4 \
  --grad-accum 1 \
  --lr 0.001 \
  --eval-every 40 \
  --save-every 80 \
  --num-workers 0

echo "[4/5] eval"
python scripts/eval_leximemory_scrf.py \
  --checkpoint results/smoke_leximemory_scrf/checkpoints/best.pt \
  --eval data/sample/tiny_valid.jsonl \
  --output-dir results/smoke_eval \
  --batch-size 4

echo "[5/5] predict"
PRED=$(python scripts/predict_sentence.py \
  --checkpoint results/smoke_leximemory_scrf/checkpoints/best.pt \
  --text "非蛇鳝之穴无可寄托者")
echo "$PRED"

cat > outputs/smoke_report.md <<EOF
# Smoke Report

- vocab: outputs/smoke_vocab.json
- checkpoint: results/smoke_leximemory_scrf/checkpoints/best.pt
- eval metrics: results/smoke_eval/eval_metrics.json
- prediction: $PRED

Smoke passed if this file exists and all preceding commands exited 0.
EOF

echo "smoke passed: outputs/smoke_report.md"
