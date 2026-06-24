$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path outputs, results | Out-Null

python scripts/build_vocab.py --train data/sample/tiny_train.jsonl --output outputs/smoke_vocab.json --min-freq 1 --max-char-len 96
python -m pytest -q tests
python scripts/train_leximemory_scrf.py --train data/sample/tiny_train.jsonl --valid data/sample/tiny_valid.jsonl --vocab outputs/smoke_vocab.json --config configs/tiny_smoke.json --output-dir results/smoke_leximemory_scrf --max-steps 80 --batch-size 4 --grad-accum 1 --lr 0.001 --eval-every 40 --save-every 80 --num-workers 0
python scripts/eval_leximemory_scrf.py --checkpoint results/smoke_leximemory_scrf/checkpoints/best.pt --eval data/sample/tiny_valid.jsonl --output-dir results/smoke_eval --batch-size 4
$pred = python scripts/predict_sentence.py --checkpoint results/smoke_leximemory_scrf/checkpoints/best.pt --text "非蛇鳝之穴无可寄托者"
$report = @"
# Smoke Report

- vocab: outputs/smoke_vocab.json
- checkpoint: results/smoke_leximemory_scrf/checkpoints/best.pt
- eval metrics: results/smoke_eval/eval_metrics.json
- prediction: $pred

Smoke passed if this file exists and all preceding commands exited 0.
"@
$report | Set-Content -Encoding UTF8 outputs/smoke_report.md
Write-Host "smoke passed: outputs/smoke_report.md"
