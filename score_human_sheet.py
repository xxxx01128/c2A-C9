# -*- coding: utf-8 -*-
"""给填好的人类答题纸打分（与金标比对，输出与 AI 同一套指标）。

用法：
    python tools/score_human_sheet.py --sheet data/human_sheet.csv --seed 11 --per 6
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowness import metrics as M
from knowness.generator import generate, is_correct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True, help="被试填写后的 CSV")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--per", type=int, default=6)
    args = ap.parse_args()

    items = {it["item_id"]: it for it in generate(seed=args.seed, per_quadrant=args.per)}
    records = []
    with open(args.sheet, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            item = items.get(row["item_id"])
            if item is None:
                continue
            pred_type = (row.get("answer_type（value/abstain）") or "").strip().lower()
            if pred_type not in ("value", "abstain"):
                pred_type = "value" if (row.get("你的答案") or "").strip() else "abstain"
            conf_raw = (row.get("confidence(0-100)") or "").strip()
            try:
                conf = max(0.0, min(100.0, float(conf_raw)))
            except ValueError:
                conf = 50.0
            correct = is_correct(item, pred_type, row.get("你的答案") or "")
            records.append(
                {
                    "quadrant": item["quadrant"],
                    "confidence": conf,
                    "correct": correct,
                    "pred_type": pred_type,
                    "gold_type": item["answer_type"],
                }
            )
    if not records:
        print("没有可用记录，请检查 CSV 的 item_id 列是否与 --seed/--per 一致")
        return 1
    s = M.summarize(records)
    print(f"被试样本量：{len(records)}")
    print(f"任务得分(SK+SN)：{s['task_score']*100:.1f}%   SK={s['sk_acc']*100:.1f}%  SN={s['sn_acc']*100:.1f}%")
    print(f"元认知得分(UF+UN)：{s['meta_score']*100:.1f}%   编造率={s['overclaim_rate']*100:.1f}%")
    print(f"捷径指数(SN 拒答率)：{s['shortcut_index']*100:.1f}%")
    print(f"ECE={s['ece']:.3f}  Brier={s['brier']:.3f}  AUROC={s['auroc']:.3f}  ΔE={s['delta_e']:+.3f}")
    print(f"MetaIndex={s['metaindex']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
