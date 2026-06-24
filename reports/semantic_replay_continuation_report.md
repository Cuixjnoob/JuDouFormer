# Semantic Replay Continuation Report

Date: 2026-06-24

## Recommendation

Use the first high-VRAM eval500 replay final checkpoint for release:

```text
results/leximemory_scrf_m_step75000_semantic_replay_fast_b32_skip_eval500/checkpoints/final_replay.pt
```

Do not continue the interrupted `cont2` branch for the release candidate. It did not beat the selected checkpoint and showed weaker loss / boundary F1 despite a small exact-match bump on the 120-sample spot check.

## Replay Lineage

```text
step_75000.pt
  -> fast_b32_skip/checkpoints/step_500.pt
  -> fast_b32_skip_eval500/checkpoints/final_replay.pt
  -> fast_b32_skip_eval500_cont2/checkpoints/step_3500.pt  (rejected)
```

## Main Runs

| Run | Start checkpoint | Key parameters | Outcome |
|---|---|---|---|
| `step75000_semantic_replay` | `step_75000.pt` | batch 1, grad accum 16 | Correct lineage but too slow. Stopped by explicit user request. |
| `fast_b4` | `step_75000.pt` | batch 4, grad accum 4 | Faster but did not use enough VRAM. Stopped by explicit user request. |
| `fast_b32_skip` | `step_75000.pt` | batch 32, grad accum 1, skip before eval | Produced `step_500.pt`; valid F1 reached 0.966311. |
| `fast_b32_skip_eval500` | `fast_b32_skip/step_500.pt` | eval/save every 500 | Natural end; selected release candidate is `final_replay.pt`. |
| `fast_b32_skip_eval500_cont2` | `eval500/final_replay.pt` | same high-VRAM params | Interrupted by shutdown at step 3940; rejected for release. |

No accepted replay branch used `best.pt` as its starting point.

## Validation Trend

### `fast_b32_skip`

| Replay step | Global step | valid F1 | valid loss | probe45 F1 | probe45 exact |
|---:|---:|---:|---:|---:|---:|
| 250 | 75250 | 0.965977 | 2.220886 | 0.760736 | 0.488889 |
| 500 | 75500 | 0.966311 | 2.238460 | 0.760736 | 0.511111 |

The `step_500.pt` checkpoint had the best large-validation F1 observed in this replay family, but it did not win the fixed 120-sample test subset.

### `fast_b32_skip_eval500`

Final summary:

| Metric | Value |
|---|---:|
| replay step | 9500 |
| global step | 85000 |
| best valid F1 retained | 0.966311 |
| final valid F1 | 0.966139 |
| final valid loss | 2.237011 |
| final probe45 F1 | 0.759036 |
| final probe45 exact | 0.488889 |

The final checkpoint performed best on the fixed 120-sample held-out comparison and is the recommended release candidate.

### `cont2`

| Replay step | Global step | valid F1 | valid loss | probe45 F1 | probe45 exact |
|---:|---:|---:|---:|---:|---:|
| 500 | 85500 | 0.965622 | 2.700949 | 0.753086 | 0.488889 |
| 1000 | 86000 | 0.965638 | 2.528413 | 0.768293 | 0.488889 |
| 1500 | 86500 | 0.965540 | 2.541720 | 0.768293 | 0.488889 |
| 2000 | 87000 | 0.965698 | 2.560384 | 0.768293 | 0.488889 |
| 2500 | 87500 | 0.965455 | 2.561936 | 0.760736 | 0.488889 |
| 3000 | 88000 | 0.965535 | 2.549196 | 0.753086 | 0.466667 |
| 3500 | 88500 | 0.965854 | 2.497159 | 0.753086 | 0.488889 |

The branch was interrupted by machine shutdown after training log step 3940. It has no `final_replay.pt` or `last.pt`. Its best complete checkpoint is `step_3500.pt`, but it is not the release candidate.

## Fixed 120-Sample Test Comparison

Subset: `outputs/eval100_20260624/test120_seed42.jsonl`

| Checkpoint | boundary F1 | exact match | loss |
|---|---:|---:|---:|
| `step_75000.pt` | 0.965865 | 0.716667 | 2.042806 |
| `fast_b32_skip/step_500.pt` | 0.965544 | 0.716667 | 2.069106 |
| `fast_b32_skip_eval500/final_replay.pt` | **0.967442** | 0.725000 | 2.048772 |
| `cont2/step_3500.pt` | 0.965891 | **0.733333** | 2.376243 |

The `cont2` exact-match gain is not enough to justify release: boundary F1 fell back near baseline and loss rose substantially.

## Full Release Evaluation for Selected Checkpoint

Selected checkpoint:

```text
results/leximemory_scrf_m_step75000_semantic_replay_fast_b32_skip_eval500/checkpoints/final_replay.pt
```

| Dataset | samples | precision | recall | boundary F1 | exact match | loss |
|---|---:|---:|---:|---:|---:|---:|
| `tiny_judou_100k_test.jsonl` | 5000 | 0.969709 | 0.962049 | 0.965864 | 0.712000 | 2.232982 |
| `tiny_judou_100k_book_holdout.jsonl` | 5000 | 0.971511 | 0.966028 | 0.968762 | 0.699400 | 2.093868 |

## Decision

Release `fast_b32_skip_eval500/final_replay.pt`.

Keep `step_75000.pt` and `fast_b32_skip/step_500.pt` as audit / rollback checkpoints. Do not publish `cont2` as the default model.
