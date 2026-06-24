from __future__ import annotations

import torch

from models.semicrf import brute_force_logz_and_best, semi_crf_log_partition, viterbi_decode_one


def test_semicrf_matches_bruteforce() -> None:
    torch.manual_seed(7)
    for n in range(1, 8):
        for lmax in range(1, min(4, n) + 1):
            scores = torch.randn(1, n, lmax) * 0.5
            mask = torch.ones(1, n, dtype=torch.bool)
            logz = semi_crf_log_partition(scores, mask)[0]
            brute_logz, brute_best, brute_spans = brute_force_logz_and_best(scores[0], n, lmax)
            pred_spans = viterbi_decode_one(scores[0], n)
            pred_score = sum(scores[0, end, end - start] for start, end in pred_spans)
            assert torch.allclose(logz, brute_logz, atol=1e-5)
            assert torch.allclose(pred_score, brute_best, atol=1e-5)
            assert pred_spans == brute_spans
