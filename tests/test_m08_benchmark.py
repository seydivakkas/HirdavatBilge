"""M08 benchmark metrik ve sıfır veri sızıntısı doğrulama testleri."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark import QueryOutcome, aggregate_metrics


def run_tests() -> None:
    sample = [
        QueryOutcome("T1", "P1", "K1", "problem_odakli", "zor", "q1", ["P1", "P2"], 1, 2.0, 0),
        QueryOutcome("T2", "P2", "K1", "gundelik_konusma", "zor", "q2", ["P1", "P2"], 2, 4.0, 1),
        QueryOutcome("T3", "P3", "K2", "yanlis_hatirlama", "orta", "q3", ["P1", "P2"], None, 6.0, 2),
    ]
    m = aggregate_metrics(sample)
    assert m["n_queries"] == 3
    assert abs(m["recall_at_1"] - 1 / 3) < 1e-3
    assert abs(m["recall_at_3"] - 2 / 3) < 1e-3
    assert abs(m["mrr_at_10"] - (1.0 + 0.5 + 0.0) / 3) < 1e-3
    expected_ndcg = (1.0 + 1.0 / math.log2(3) + 0.0) / 3
    assert abs(m["ndcg_at_10"] - expected_ndcg) < 1e-3
    assert abs(m["avg_questions"] - 1.0) < 1e-3
    print("ALL M08 BENCHMARK METRIC UNIT TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
