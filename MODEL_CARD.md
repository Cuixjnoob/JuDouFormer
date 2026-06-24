# Model Card: TinyJudou LexiMemory-SCRF v0.1.0

## Overview

TinyJudou LexiMemory-SCRF is a Classical Chinese slash segmentation model. It is
designed to predict phrase-like segmentation boundaries in unpunctuated
Classical Chinese text.

The release checkpoint is:

```text
tinyjudou-leximemory-scrf-v0.1.0.pt
```

It should be distributed as a GitHub Release asset.

## Architecture

The model combines character embeddings, a Transformer encoder, a BiGRU memory
block, and a Semi-CRF span decoder. The accepted continuation used
SpanBERT-style semantic/span replay as an auxiliary objective, but the model is
not a SpanBERT checkpoint.

## Intended Use

- Classical Chinese slash segmentation.
- Batch evaluation of segmented JSONL datasets.
- Research and experimentation with Semi-CRF span segmentation.

## Not Intended For

- Modern Chinese word segmentation without additional validation.
- Punctuation restoration.
- Translation or semantic interpretation.
- Legal, historical, or philological claims without human review.

## Release Metrics

| Dataset | samples | boundary precision | boundary recall | boundary F1 | exact match | loss |
|---|---:|---:|---:|---:|---:|---:|
| `tiny_judou_100k_test.jsonl` | 5000 | 0.969709 | 0.962049 | 0.965864 | 0.712000 | 2.232982 |
| `tiny_judou_100k_book_holdout.jsonl` | 5000 | 0.971511 | 0.966028 | 0.968762 | 0.699400 | 2.093868 |
| fixed 120-sample spot test | 120 | - | - | 0.967442 | 0.725000 | 2.048772 |

## Checkpoint Selection

The selected checkpoint is:

```text
results/leximemory_scrf_m_step75000_semantic_replay_fast_b32_skip_eval500/checkpoints/final_replay.pt
```

The later `cont2` continuation was rejected because it did not improve boundary
F1 and had materially worse loss despite a small exact-match bump on the
120-sample spot check.

## Reproducibility Notes

- Formal lineage anchor: `step_75000.pt`.
- No checkpoint averaging was used.
- The release checkpoint did not start from `best.pt`; it traces back to the
  preserved `step_75000.pt`.
- See `reports/step75000_training_report.md` and
  `reports/semantic_replay_continuation_report.md` for audit details.

## Limitations

Boundary F1 is high on the held-out sets, but exact sentence-level match remains
around 0.70. Long or unusual passages may still show under-segmentation,
over-segmentation, or locally plausible but non-canonical boundaries.
