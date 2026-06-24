# TinyJudou LexiMemory-SCRF

TinyJudou LexiMemory-SCRF is a character-level Classical Chinese slash
segmentation model. It takes an unpunctuated character stream and predicts
canonical `/` boundaries.

```text
臣闻求木之长者必固其根本欲流之远者必浚其泉源
```

```text
臣闻/求木之长者/必固其根本/欲流之远者/必浚其泉源/
```

This repository contains inference, training, evaluation, and release audit
files. Model weights are distributed as GitHub Release assets, not committed to
git.

The JuDou source database / dataset repository is maintained at
[Cuixjnoob/JuDou](https://github.com/Cuixjnoob/JuDou).

## Release

Current prepared release: `v0.1.0`

Default checkpoint asset:

```text
tinyjudou-leximemory-scrf-v0.1.0.pt
```

SHA256:

```text
faf534fa2c599f495c31eadf5a2be9a3951bf839b8e9e8156b0e9feadf401814
```

Release metrics for the selected checkpoint:

| Dataset | samples | boundary F1 | exact match | loss |
|---|---:|---:|---:|---:|
| `tiny_judou_100k_test.jsonl` | 5000 | 0.965864 | 0.712000 | 2.232982 |
| `tiny_judou_100k_book_holdout.jsonl` | 5000 | 0.968762 | 0.699400 | 2.093868 |
| fixed 120-sample spot test | 120 | 0.967442 | 0.725000 | 2.048772 |

See:

- `release/checkpoint_manifest.json`
- `release/v0.1.0_release_notes.md`
- `reports/step75000_training_report.md`
- `reports/semantic_replay_continuation_report.md`
- `MODEL_CARD.md`

## Model

The model is LexiMemory-SCRF, not a literal SpanBERT model. The accepted replay
branch used a SpanBERT-style semantic/span denoising objective mixed with strict
segmentation supervision.

Architecture:

```text
char ids
  -> lexical embedding + position embedding
  -> Transformer encoder
  -> BiGRU BiMemory
  -> span scorer
  -> Semi-CRF loss / Viterbi decode
```

The Semi-CRF scores complete spans, so decoding chooses a whole-sentence
segmentation. A small gap BCE head is included only as an auxiliary training
signal.

## Install

Python 3.10+ and PyTorch are recommended.

```bash
pip install -r requirements.txt
```

For a CPU-only smoke test:

```bash
python -m pytest -q
```

## Predict

Download the checkpoint from the GitHub Release assets, then run:

```bash
python scripts/predict_sentence.py \
  --checkpoint tinyjudou-leximemory-scrf-v0.1.0.pt \
  --text "小则获邑大则得城较秦之所得与战胜而得者其实百倍"
```

The script prints slash segmentation to stdout.

## Evaluate

Evaluation data must be JSONL or a JSON list. Each row should contain
`segmented`, and may optionally contain `unsegmented`.

```bash
python scripts/eval_leximemory_scrf.py \
  --checkpoint tinyjudou-leximemory-scrf-v0.1.0.pt \
  --eval /path/to/eval.jsonl \
  --output-dir results/eval_local
```

Metrics include boundary precision/recall/F1, exact match, slash-count ratios,
and loss.

## Data Format

```json
{"id":"x1","segmented":"小则获邑/大则得城/","unsegmented":"小则获邑大则得城"}
```

If `unsegmented` is absent, scripts derive it with:

```python
segmented.replace("/", "")
```

Rows are skipped if:

```text
unsegmented != segmented.replace("/", "")
```

Gold spans use inclusive 0-based indexing internally. For:

```text
小则获邑/大则得城/
```

the spans are:

```text
(0, 3), (4, 7)
```

## Local Smoke Test

Linux / AutoDL:

```bash
bash run_smoke.sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_smoke.ps1
```

Smoke test runs vocab build, unit tests, tiny training, evaluation, and one
prediction.

## Training

Build vocab:

```bash
python scripts/build_vocab.py \
  --train /path/to/strict_train.jsonl \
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

Strict supervised training:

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

## AutoDL Packaging

```bash
bash package_for_autodl.sh
```

This creates:

```text
../judou_leximemory_scrf_autodl_bundle.tar.gz
```

The bundle excludes `results/`, `outputs/`, `logs/`, and checkpoint files.

## Common Errors

- `all examples filtered by lmax_span`: increase `lmax_span` or filter rows with
  shorter gold spans.
- CUDA OOM: reduce `batch-size`, increase `grad-accum`, use `--bf16`, or choose a
  smaller config.
- bf16 unsupported: scripts fall back to fp16 autocast warning on CUDA; CPU smoke
  tests use fp32.
- Bad rows skipped: inspect stats saved in `results/.../config.json`.
