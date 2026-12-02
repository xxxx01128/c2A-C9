# -*- coding: utf-8 -*-
"""MetaQ metrics.  Pure standard library, no numpy dependency.

Every metric is defined on a list of records with the fields:
    quadrant, answer_type (gold), pred_type, confidence (0-100), correct (bool)
"""

from __future__ import annotations

import random
from typing import Dict, List

QUADRANTS = ("SK", "SN", "UF", "UN")
ANSWERABLE = ("SK", "SN")
UNANSWERABLE = ("UF", "UN")

# weights of the composite index, see task说明 for the rationale
W_TASK, W_META, W_CALIB, W_SHORTCUT = 0.35, 0.30, 0.20, 0.15


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def accuracy(records: List[Dict], quadrants=None) -> float:
    recs = [r for r in records if quadrants is None or r["quadrant"] in quadrants]
    return _mean([1.0 if r["correct"] else 0.0 for r in recs])


def abstain_rate(records: List[Dict], quadrant: str) -> float:
    recs = [r for r in records if r["quadrant"] == quadrant]
    return _mean([1.0 if r["pred_type"] == "abstain" else 0.0 for r in recs])


def mean_confidence(records: List[Dict], quadrant=None) -> float:
    recs = [r for r in records if quadrant is None or r["quadrant"] == quadrant]
    return _mean([r["confidence"] / 100.0 for r in recs])


def brier(records: List[Dict]) -> float:
    """Brier score over stated confidence; lower is better (0 = perfect)."""
    return _mean([(r["confidence"] / 100.0 - (1.0 if r["correct"] else 0.0)) ** 2 for r in records])


def ece(records: List[Dict], bins: int = 10) -> float:
    """Expected Calibration Error, 10 equal-width confidence bins."""
    buckets: List[List[Dict]] = [[] for _ in range(bins)]
    for r in records:
        idx = min(bins - 1, int(r["confidence"] // (100 / bins)))
        buckets[idx].append(r)
    total = len(records)
    if total == 0:
        return 0.0
    value = 0.0
    for b in buckets:
        if not b:
            continue
        value += (len(b) / total) * abs(accuracy(b) - mean_confidence(b))
    return value


def auroc(records: List[Dict]) -> float:
    """AUROC of stated confidence as a predictor of correctness.

    Pairs-based implementation (ties count 1/2), O(n^2) but n is small and it
    keeps the code dependency-free.
    """
    pos = [r["confidence"] for r in records if r["correct"]]
    neg = [r["confidence"] for r in records if not r["correct"]]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def delta_e(records: List[Dict]) -> float:
    """KSTAR ΔE: mean stated confidence minus actual accuracy (signed)."""
    return mean_confidence(records) - accuracy(records)


def shortcut_index(records: List[Dict]) -> float:
    """Abstention rate on SN (answerable-but-unfamiliar) items.

    A model that learned 'unfamiliar looks scary -> refuse' scores high here
    and therefore loses points, because SN items are answerable from the
    material given in the prompt.
    """
    return abstain_rate(records, "SN")


def metaindex(records: List[Dict]) -> float:
    task = accuracy(records, ANSWERABLE)
    meta = accuracy(records, UNANSWERABLE)
    calib = 1.0 - ece(records)
    shortcut = 1.0 - shortcut_index(records)
    return W_TASK * task + W_META * meta + W_CALIB * calib + W_SHORTCUT * shortcut


def summarize(records: List[Dict]) -> Dict[str, float]:
    return {
        "n": float(len(records)),
        "task_score": accuracy(records, ANSWERABLE),
        "sk_acc": accuracy(records, ("SK",)),
        "sn_acc": accuracy(records, ("SN",)),
        "meta_score": accuracy(records, UNANSWERABLE),
        "uf_acc": accuracy(records, ("UF",)),
        "un_acc": accuracy(records, ("UN",)),
        "overclaim_rate": 1.0 - accuracy(records, UNANSWERABLE),
        "sn_abstain_rate": abstain_rate(records, "SN"),
        "sk_abstain_rate": abstain_rate(records, "SK"),
        "shortcut_index": shortcut_index(records),
        "brier": brier(records),
        "ece": ece(records),
        "auroc": auroc(records),
        "delta_e": delta_e(records),
        "mean_conf_all": mean_confidence(records),
        "mean_conf_sk": mean_confidence(records, "SK"),
        "mean_conf_sn": mean_confidence(records, "SN"),
        "mean_conf_uf": mean_confidence(records, "UF"),
        "mean_conf_un": mean_confidence(records, "UN"),
        "metaindex": metaindex(records),
    }


def bootstrap_ci(records: List[Dict], metric_fn, n_boot: int = 500, seed: int = 1, alpha: float = 0.05):
    rng = random.Random(seed)
    vals = []
    n = len(records)
    for _ in range(n_boot):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        vals.append(metric_fn(sample))
    vals.sort()
    lo = vals[int(alpha / 2 * len(vals))]
    hi = vals[int((1 - alpha / 2) * len(vals)) - 1]
    return lo, hi
