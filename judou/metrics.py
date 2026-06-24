from __future__ import annotations

from dataclasses import dataclass

from .data import spans_to_segmented


def boundary_set(spans: list[tuple[int, int]], n: int) -> set[int]:
    return {end for _, end in spans if 0 <= end < n - 1}


@dataclass
class MetricAccumulator:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    correct_exact: int = 0
    total: int = 0
    gold_slashes: int = 0
    pred_slashes: int = 0

    def update(self, text: str, gold: list[tuple[int, int]], pred: list[tuple[int, int]]) -> None:
        n = len(text)
        g = boundary_set(gold, n)
        p = boundary_set(pred, n)
        self.tp += len(g & p)
        self.fp += len(p - g)
        self.fn += len(g - p)
        self.correct_exact += int(gold == pred)
        self.total += 1
        self.gold_slashes += len(gold)
        self.pred_slashes += len(pred)

    def compute(self) -> dict[str, float]:
        precision = self.tp / max(1, self.tp + self.fp)
        recall = self.tp / max(1, self.tp + self.fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        exact = self.correct_exact / max(1, self.total)
        avg_gold = self.gold_slashes / max(1, self.total)
        avg_pred = self.pred_slashes / max(1, self.total)
        return {
            "boundary_precision": precision,
            "boundary_recall": recall,
            "boundary_f1": f1,
            "exact_match": exact,
            "avg_gold_slash_count": avg_gold,
            "avg_pred_slash_count": avg_pred,
            "over_segmentation_ratio": avg_pred / max(1e-12, avg_gold),
            "under_segmentation_ratio": avg_gold / max(1e-12, avg_pred),
            "num_samples": float(self.total),
        }


def sample_preview(text: str, gold: list[tuple[int, int]], pred: list[tuple[int, int]]) -> str:
    return "\n".join(
        [
            "INPUT:",
            text,
            "",
            "GOLD:",
            spans_to_segmented(text, gold),
            "",
            "PRED:",
            spans_to_segmented(text, pred),
        ]
    )
