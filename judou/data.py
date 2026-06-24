from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import Dataset

from .vocab import CharVocab


@dataclass
class JudouExample:
    id: str
    segmented: str
    unsegmented: str
    spans: list[tuple[int, int]]


def iter_json_records(path: str | Path) -> Iterable[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"data file not found: {p}")
    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"JSON list expected: {p}")
        for row in data:
            if isinstance(row, dict):
                yield row
    else:
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                yield row


def segmented_to_spans(segmented: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    for part in segmented.split("/"):
        if not part:
            continue
        start = pos
        end = pos + len(part) - 1
        spans.append((start, end))
        pos = end + 1
    return spans


def spans_to_segmented(text: str, spans: list[tuple[int, int]]) -> str:
    parts = []
    for start, end in spans:
        if start < 0 or end >= len(text) or start > end:
            continue
        parts.append(text[start : end + 1])
    return "/".join(parts) + ("/" if parts else "")


def spans_to_gap_labels(n: int, spans: list[tuple[int, int]]) -> list[int]:
    labels = [0] * max(0, n - 1)
    for _, end in spans:
        if 0 <= end < n - 1:
            labels[end] = 1
    return labels


def load_examples(path: str | Path, max_char_len: int | None = None, skip_too_long: bool = True) -> tuple[list[JudouExample], dict[str, int]]:
    examples: list[JudouExample] = []
    stats = {"raw": 0, "valid": 0, "skipped_invalid": 0, "skipped_too_long": 0}
    for i, row in enumerate(iter_json_records(path), start=1):
        stats["raw"] += 1
        segmented = str(row.get("segmented") or "")
        unsegmented = str(row.get("unsegmented") or segmented.replace("/", ""))
        if not segmented or not unsegmented or segmented.replace("/", "") != unsegmented:
            stats["skipped_invalid"] += 1
            continue
        if max_char_len is not None and len(unsegmented) > max_char_len:
            if skip_too_long:
                stats["skipped_too_long"] += 1
                continue
            unsegmented = unsegmented[:max_char_len]
            # Truncating gold segmentation is error-prone; prefer filtering in training.
            stats["skipped_too_long"] += 1
            continue
        spans = segmented_to_spans(segmented)
        if not spans or spans[-1][1] != len(unsegmented) - 1:
            stats["skipped_invalid"] += 1
            continue
        ex_id = str(row.get("id") or f"row_{i}")
        examples.append(JudouExample(ex_id, segmented, unsegmented, spans))
        stats["valid"] += 1
    return examples, stats


class JudouDataset(Dataset):
    def __init__(self, path: str | Path, vocab: CharVocab, max_char_len: int, skip_too_long: bool = True):
        self.vocab = vocab
        self.max_char_len = max_char_len
        self.examples, self.stats = load_examples(path, max_char_len=max_char_len, skip_too_long=skip_too_long)
        if not self.examples:
            raise ValueError(f"no valid examples loaded from {path}; stats={self.stats}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ex = self.examples[idx]
        ids = self.vocab.encode(ex.unsegmented, max_len=self.max_char_len)
        n = len(ids)
        spans = [(a, b) for a, b in ex.spans if b < n]
        return {
            "id": ex.id,
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "spans": spans,
            "gap_labels": torch.tensor(spans_to_gap_labels(n, spans), dtype=torch.float32),
            "text": ex.unsegmented,
            "segmented": ex.segmented,
        }


def collate_batch(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    max_len = max(item["input_ids"].numel() for item in batch)
    max_gap = max(0, max_len - 1)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    gap_labels = torch.zeros((len(batch), max_gap), dtype=torch.float32)
    gap_mask = torch.zeros((len(batch), max_gap), dtype=torch.bool)
    spans: list[list[tuple[int, int]]] = []
    ids: list[str] = []
    texts: list[str] = []
    segmenteds: list[str] = []
    for b, item in enumerate(batch):
        n = item["input_ids"].numel()
        input_ids[b, :n] = item["input_ids"]
        attention_mask[b, :n] = True
        if n > 1:
            labels = item["gap_labels"]
            gap_labels[b, : labels.numel()] = labels
            gap_mask[b, : labels.numel()] = True
        spans.append(item["spans"])
        ids.append(item["id"])
        texts.append(item["text"])
        segmenteds.append(item["segmented"])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "gap_labels": gap_labels,
        "gap_mask": gap_mask,
        "spans": spans,
        "ids": ids,
        "texts": texts,
        "segmenteds": segmenteds,
    }
