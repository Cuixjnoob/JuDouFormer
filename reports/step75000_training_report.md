# TinyJudou LexiMemory-SCRF Step 75000 Report

Date: 2026-06-24

## Summary

The formal supervised LexiMemory-SCRF training was stopped intentionally with a normal SIGTERM after preserving the exact `step_75000.pt` checkpoint. This checkpoint is the clean baseline for all later semantic replay experiments.

Recommended baseline checkpoint:

```text
results/leximemory_scrf_m_strict450k_bucket32_pretrain/checkpoints/step_75000.pt
```

Do not substitute `best.pt` for this baseline when reproducing the replay lineage. The later replay branch was explicitly started from `step_75000.pt`.

## Baseline Artifacts

| Artifact | Remote path | Size |
|---|---|---:|
| Step checkpoint | `results/leximemory_scrf_m_strict450k_bucket32_pretrain/checkpoints/step_75000.pt` | 655,674,394 bytes |
| Best checkpoint at stop time | `results/leximemory_scrf_m_strict450k_bucket32_pretrain/checkpoints/best.pt` | 655,643,520 bytes |

The `step_75000.pt` checkpoint was written at `2026-06-23 22:06:07 +0800`.

## Held-Out Spot Check

A fixed 120-sample subset from `tiny_judou_100k_test.jsonl` was used for quick release comparison:

```text
outputs/eval100_20260624/test120_seed42.jsonl
```

Baseline `step_75000.pt` on this subset:

| Metric | Value |
|---|---:|
| boundary precision | 0.968118 |
| boundary recall | 0.963622 |
| boundary F1 | 0.965865 |
| exact match | 0.716667 |
| loss | 2.042806 |

This baseline is already strong. Later replay should be accepted only when it improves held-out behavior without obvious segmentation drift.

## Notes

- The model architecture is LexiMemory-SCRF, not a literal SpanBERT model.
- The replay objective is SpanBERT-style span/semantic denoising mixed with strict segmentation supervision.
- Checkpoint averaging was not used.
- The preserved `step_75000.pt` remains the reproducibility anchor.
