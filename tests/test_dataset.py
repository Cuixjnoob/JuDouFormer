from __future__ import annotations

from pathlib import Path

from judou.data import JudouDataset, load_examples, segmented_to_spans, spans_to_gap_labels
from judou.vocab import build_vocab_from_texts


def test_spans_and_gap_labels() -> None:
    spans = segmented_to_spans("小则获邑/大则得城/")
    assert spans == [(0, 3), (4, 7)]
    assert spans_to_gap_labels(8, spans) == [0, 0, 0, 1, 0, 0, 0]


def test_dataset_loads_sample() -> None:
    path = Path("data/sample/tiny_train.jsonl")
    examples, stats = load_examples(path, max_char_len=96)
    assert stats["valid"] >= 20
    vocab = build_vocab_from_texts([ex.unsegmented for ex in examples])
    ds = JudouDataset(path, vocab, max_char_len=96)
    item = ds[0]
    assert item["input_ids"].numel() == len(item["text"])
    assert item["spans"]
