from __future__ import annotations

import math
from typing import Any

import torch


NEG_INF = -1.0e9


def lengths_from_mask(mask: torch.Tensor) -> torch.Tensor:
    return mask.long().sum(dim=1)


def semi_crf_log_partition(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Batch Semi-CRF partition.

    Args:
        scores: [B, N, Lmax], scores[b, end, l-1] for span ending at end
            with length l.
        mask: [B, N] true for valid characters.

    Returns:
        logZ: [B]
    """
    bsz, nmax, lmax = scores.shape
    lengths = lengths_from_mask(mask)
    alpha = scores.new_full((bsz, nmax + 1), NEG_INF)
    alpha[:, 0] = 0.0
    for t in range(1, nmax + 1):
        vals = []
        for l in range(1, min(lmax, t) + 1):
            vals.append(alpha[:, t - l] + scores[:, t - 1, l - 1])
        alpha[:, t] = torch.logsumexp(torch.stack(vals, dim=-1), dim=-1)
    return alpha.gather(1, lengths[:, None]).squeeze(1)


def gold_score(scores: torch.Tensor, gold_spans: list[list[tuple[int, int]]]) -> torch.Tensor:
    vals = []
    for b, spans in enumerate(gold_spans):
        total = scores.new_tensor(0.0)
        for start, end in spans:
            length = end - start + 1
            if end < 0 or end >= scores.size(1) or length < 1 or length > scores.size(2):
                total = total + scores.new_tensor(NEG_INF)
            else:
                total = total + scores[b, end, length - 1]
        vals.append(total)
    return torch.stack(vals, dim=0)


def semi_crf_nll(scores: torch.Tensor, mask: torch.Tensor, gold_spans: list[list[tuple[int, int]]]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    log_z = semi_crf_log_partition(scores, mask)
    gold = gold_score(scores, gold_spans)
    nll = log_z - gold
    return nll.mean(), {"log_z": log_z.detach(), "gold_score": gold.detach(), "nll": nll.detach()}


def viterbi_decode_one(scores: torch.Tensor, length: int) -> list[tuple[int, int]]:
    """Decode one sequence.

    Args:
        scores: [N, Lmax]
        length: valid char length.
    """
    nmax, lmax = scores.shape
    length = min(length, nmax)
    best = scores.new_full((length + 1,), NEG_INF)
    back = [-1] * (length + 1)
    best[0] = 0.0
    for t in range(1, length + 1):
        best_score = scores.new_tensor(NEG_INF)
        best_l = 1
        for l in range(1, min(lmax, t) + 1):
            val = best[t - l] + scores[t - 1, l - 1]
            if bool(val > best_score):
                best_score = val
                best_l = l
        best[t] = best_score
        back[t] = best_l
    spans: list[tuple[int, int]] = []
    t = length
    while t > 0:
        l = back[t]
        if l <= 0:
            l = 1
        spans.append((t - l, t - 1))
        t -= l
    spans.reverse()
    return spans


def viterbi_decode(scores: torch.Tensor, mask: torch.Tensor) -> list[list[tuple[int, int]]]:
    lengths = lengths_from_mask(mask).tolist()
    return [viterbi_decode_one(scores[b], int(lengths[b])) for b in range(scores.size(0))]


def segmentation_score(scores: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
    total = scores.new_tensor(0.0)
    for start, end in spans:
        length = end - start + 1
        total = total + scores[end, length - 1]
    return total


def enumerate_segmentations(n: int, lmax: int) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []

    def rec(pos: int, cur: list[tuple[int, int]]) -> None:
        if pos == n:
            out.append(cur.copy())
            return
        for l in range(1, min(lmax, n - pos) + 1):
            cur.append((pos, pos + l - 1))
            rec(pos + l, cur)
            cur.pop()

    rec(0, [])
    return out


def brute_force_logz_and_best(scores: torch.Tensor, n: int, lmax: int) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    vals = []
    best_score = scores.new_tensor(-math.inf)
    best_spans: list[tuple[int, int]] = []
    for spans in enumerate_segmentations(n, lmax):
        score = segmentation_score(scores, spans)
        vals.append(score)
        if bool(score > best_score):
            best_score = score
            best_spans = spans
    return torch.logsumexp(torch.stack(vals), dim=0), best_score, best_spans
