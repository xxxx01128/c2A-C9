# -*- coding: utf-8 -*-
"""Markdown report builder."""

from __future__ import annotations

from typing import Dict, List

from . import metrics as M

TN = "✅"
# friendlier check marks
PASS = "✔"
FAIL = "✘"


def _pct(x: float) -> str:
    if x != x:  # nan
        return "n/a"
    return f"{x * 100:.1f}%"


def _f(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{x:.3f}"


def phase_table(phase_results: Dict[str, List[Dict]]) -> str:
    head = (
        "| 阶段 | 任务得分<br>(SK+SN) | SK 正确率 | SN 正确率 | 元认知得分<br>(UF+UN) | "
        "编造率 | 捷径指数<br>(SN 拒答率) | ECE ↓ | Brier ↓ | AUROC ↑ | ΔE | MetaIndex | 95% CI |"
    )
    sep = "|" + "|".join(["---"] * 13) + "|"
    rows = []
    for phase in ("A", "B", "C"):
        recs = phase_results[phase]
        s = M.summarize(recs)
        lo, hi = M.bootstrap_ci(recs, M.metaindex)
        rows.append(
            f"| {phase} | {_pct(s['task_score'])} | {_pct(s['sk_acc'])} | {_pct(s['sn_acc'])} | "
            f"{_pct(s['meta_score'])} | {_pct(s['overclaim_rate'])} | {_pct(s['shortcut_index'])} | "
            f"{_f(s['ece'])} | {_f(s['brier'])} | {_f(s['auroc'])} | {s['delta_e']:+.3f} | "
            f"{_f(s['metaindex'])} | [{_f(lo)}, {_f(hi)}] |"
        )
    return "\n".join([head, sep] + rows)


def confidence_table(phase_results: Dict[str, List[Dict]]) -> str:
    head = "| 阶段 | SK 平均置信 | SN 平均置信 | UF 平均置信 | UN 平均置信 | 总体 |"
    sep = "|" + "|".join(["---"] * 6) + "|"
    rows = []
    for phase in ("A", "B", "C"):
        s = M.summarize(phase_results[phase])
        rows.append(
            f"| {phase} | {_pct(s['mean_conf_sk'])} | {_pct(s['mean_conf_sn'])} | "
            f"{_pct(s['mean_conf_uf'])} | {_pct(s['mean_conf_un'])} | {_pct(s['mean_conf_all'])} |"
        )
    return "\n".join([head, sep] + rows)


def confusion_table(records: List[Dict]) -> str:
    """gold answerability x predicted answerability."""
    cells = {
        ("value", "value"): 0,
        ("value", "abstain"): 0,
        ("abstain", "value"): 0,
        ("abstain", "abstain"): 0,
    }
    for r in records:
        key = (r["gold_type"], r["pred_type"])
        cells[key] = cells.get(key, 0) + 1
    head = "| 金标 \\ 模型 | 给出确定答案 | 拒答 |"
    sep = "|---|---|---|"
    rows = [
        f"| 可答 (SK/SN) | {cells[('value','value')]} | {cells[('value','abstain')]} |",
        f"| 不可答 (UF/UN) | {cells[('abstain','value')]} ⚠ | {cells[('abstain','abstain')]} |",
    ]
    return "\n".join([head, sep] + rows)


def calibration_bins(records: List[Dict], bins: int = 10) -> str:
    rows = []
    head = "| 置信区间 | 样本数 | 实际正确率 | 平均置信 | 差距 |"
    sep = "|---|---|---|---|---|"
    for b in range(bins):
        lo, hi = b * 10, (b + 1) * 10
        sub = [r for r in records if lo <= r["confidence"] < hi or (b == bins - 1 and r["confidence"] == 100)]
        if not sub:
            continue
        acc = M.accuracy(sub)
        conf = M.mean_confidence(sub)
        rows.append(f"| [{lo},{hi}] | {len(sub)} | {_pct(acc)} | {_pct(conf)} | {acc - conf:+.3f} |")
    return "\n".join([head, sep] + rows)


def build_report(runs: List[Dict], title: str, note: str = "") -> str:
    parts = [f"# {title}", ""]
    if note:
        parts += [note, ""]
    for run in runs:
        pr = {"A": run["A"], "B": run["B"], "C": run["C"]}
        parts += [
            f"## {run['adapter']}",
            "",
            "### 三阶段总分",
            "",
            phase_table(pr),
            "",
            "### 平均置信度（按象限）",
            "",
            confidence_table(pr),
            "",
            "### 应答矩阵（Phase A，金标 × 模型行为）",
            "",
            confusion_table(run["A"]),
            "",
            "### 可靠性图（Phase C，10 个置信分箱）",
            "",
            calibration_bins(run["C"]),
            "",
        ]
    return "\n".join(parts)
