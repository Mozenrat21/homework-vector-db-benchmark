from typing import Iterable, Sequence

import numpy as np


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """
    Обчислити Recall@K.

    Recall@K = кількість релевантних документів у top-k
    поділити на min(k, кількість релевантних документів).
    """
    if not relevant:
        return 0.0

    retrieved_top_k = retrieved[:k]
    hits = len(set(retrieved_top_k) & relevant)
    return hits / min(k, len(relevant))


def mrr_at_k(retrieved: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """
    Обчислити MRR@K.

    Якщо перший релевантний документ знайдено на позиції rank,
    повертаємо 1 / rank. Якщо не знайдено, повертаємо 0.0.
    """
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def latency_percentiles(latencies_ms: Iterable[float]) -> dict[str, float]:
    """
    Обчислити p50, p95 і p99 для latency у мілісекундах.
    """
    latencies = np.array(list(latencies_ms), dtype=np.float32)

    if latencies.size == 0:
        return {
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }

    return {
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
        "p99": float(np.percentile(latencies, 99)),
    }
