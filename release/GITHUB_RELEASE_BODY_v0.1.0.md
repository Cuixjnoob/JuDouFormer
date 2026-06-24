# TinyJudou LexiMemory-SCRF v0.1.0

First GitHub-ready release of TinyJudou LexiMemory-SCRF, a character-level
Classical Chinese slash segmentation model with Semi-CRF span decoding.

## Checkpoint

Default asset:

```text
tinyjudou-leximemory-scrf-v0.1.0.pt
```

SHA256:

```text
faf534fa2c599f495c31eadf5a2be9a3951bf839b8e9e8156b0e9feadf401814
```

## Metrics

| Dataset | samples | boundary F1 | exact match | loss |
|---|---:|---:|---:|---:|
| `tiny_judou_100k_test.jsonl` | 5000 | 0.965864 | 0.712000 | 2.232982 |
| `tiny_judou_100k_book_holdout.jsonl` | 5000 | 0.968762 | 0.699400 | 2.093868 |
| fixed 120-sample spot test | 120 | 0.967442 | 0.725000 | 2.048772 |

## Selection Notes

The release checkpoint is the first high-VRAM eval500 semantic replay final
checkpoint. The later `cont2` branch was rejected because it did not improve
boundary F1 and had worse loss.

The reproducibility anchor is the preserved formal training checkpoint
`step_75000.pt`. No checkpoint averaging was used.

## Assets

- `tinyjudou-leximemory-scrf-v0.1.0.pt`
- `tinyjudou-leximemory-scrf-v0.1.0.pt.sha256`
- `checkpoint_manifest.json`

See the repository reports for the full training and replay audit.
