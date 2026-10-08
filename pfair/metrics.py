"""Evaluation metrics: NDCG/recall@k, provider-Gini, provider coverage, item-exposure entropy."""


import math
from collections import Counter
from typing import Dict, List, Optional, Set

import numpy as np



def recall_at_k(ranked_items: List[str], ground_truth: Set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    hits = sum(1 for item in ranked_items[:k] if item in ground_truth)
    return hits / len(ground_truth)


def ndcg_at_k(ranked_items: List[str], ground_truth: Set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, item in enumerate(ranked_items[:k])
        if item in ground_truth
    )
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def seller_exposure_gini(
    recommendations: Dict[str, List[str]],
    product_to_seller: Dict[str, str],
) -> float:
    """Gini coefficient of seller exposure across all recommendations."""
    exposure: Dict[str, int] = {}
    for ranked in recommendations.values():
        for pid in ranked:
            sid = product_to_seller.get(pid)
            if sid:
                exposure[sid] = exposure.get(sid, 0) + 1
    return _gini(list(exposure.values()))


def _gini(values) -> float:
    if not values:
        return 0.0
    arr = np.sort(np.array(values, dtype=float))
    n = len(arr)
    if arr.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * (index * arr).sum() / (n * arr.sum())) - (n + 1) / n)


def item_exposure_counts(
    recommendations: Dict[str, List[str]],
) -> Dict[str, int]:
    """item_id -> number of user lists it appears in (aggregate exposure vector).

    This is the sufficient statistic for every aggregate diversity/inequality
    metric below, so it is persisted per run to allow re-scoring new metrics
    WITHOUT retraining."""
    c: Counter = Counter()
    for recs in recommendations.values():
        c.update(recs)
    return dict(c)


def normalized_entropy(
    recommendations: Dict[str, List[str]],
    catalog_size: int,
) -> float:
    """Shannon entropy of the item-exposure distribution, normalized to [0,1] by
    log(catalog_size). Density-invariant cousin of aggregate_diversity: it
    penalises BOTH narrow coverage AND skewed exposure. 1.0 = uniform exposure
    over the whole catalog; 0.0 = all mass on one item. Higher = more diverse."""
    counts = list(item_exposure_counts(recommendations).values())
    total = sum(counts)
    if total == 0 or catalog_size <= 1:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    return float(h / math.log(catalog_size))


def provider_gini_all(provider_exposure: Dict[str, int], n_providers: int) -> float:
    """Gini of provider exposure over ALL catalogue providers (never-shown providers count as 0)."""
    nz = [v for v in provider_exposure.values() if v > 0]
    x = np.sort(np.asarray(nz + [0] * (n_providers - len(nz)), float))
    n = len(x); c = np.cumsum(x)
    return float((n + 1 - 2 * (c / c[-1]).sum()) / n)
