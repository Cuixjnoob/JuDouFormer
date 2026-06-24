#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
# outputs/ and results/ are excluded by scripts/pack_autodl_bundle.py.
# Keep local smoke artifacts available for inspection.

cat > AUTODL_RUN_COMMANDS.md <<'EOF'
# AutoDL Run Commands

```bash
tar -xzf judou_leximemory_scrf_autodl_bundle.tar.gz
cd judou_leximemory_scrf
pip install -r requirements.txt
bash run_smoke.sh
```

Build vocab:

```bash
python scripts/build_vocab.py \
  --train /root/autodl-tmp/data/strict_train.jsonl \
  --output outputs/vocab.json \
  --min-freq 1 \
  --max-char-len 1024
```

Optional span denoising pretrain:

```bash
python scripts/pretrain_span_denoise.py \
  --train /root/autodl-tmp/data/total_train.jsonl \
  --valid /root/autodl-tmp/data/valid.jsonl \
  --vocab outputs/vocab.json \
  --config configs/leximemory_scrf_m.json \
  --output-dir results/span_denoise_m \
  --bf16 \
  --batch-size 8 \
  --grad-accum 4 \
  --max-hours 1.5
```

Strict supervised train:

```bash
python scripts/train_leximemory_scrf.py \
  --train /root/autodl-tmp/data/strict_train.jsonl \
  --valid /root/autodl-tmp/data/valid.jsonl \
  --vocab outputs/vocab.json \
  --config configs/leximemory_scrf_m.json \
  --pretrained-encoder results/span_denoise_m/checkpoints/best.pt \
  --output-dir results/leximemory_scrf_m \
  --bf16 \
  --batch-size 1 \
  --grad-accum 16 \
  --max-hours 3.0 \
  --eval-every 1000 \
  --save-every 1000
```

Evaluate:

```bash
python scripts/eval_leximemory_scrf.py \
  --checkpoint results/leximemory_scrf_m/checkpoints/best.pt \
  --eval /root/autodl-tmp/data/valid.jsonl \
  --output-dir results/eval_valid
```
EOF

python scripts/pack_autodl_bundle.py --output judou_leximemory_scrf_autodl_bundle.tar.gz
echo "bundle: ../judou_leximemory_scrf_autodl_bundle.tar.gz"
