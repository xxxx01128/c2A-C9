# -*- coding: utf-8 -*-
"""生成人类被试答题纸（CSV），用于 MetaQ 的人类基线小样本试测。

用法：
    python tools/make_human_sheet.py --per 6 --out data/human_sheet.csv
被试只需填写 answer / answer_type / confidence / time_sec 四列，
填完用 `python tools/score_human_sheet.py` 与金标比对即可得到人类基线。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowness.generator import generate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=6, help="每个象限抽多少题给人类做")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="data/human_sheet.csv")
    args = ap.parse_args()

    items = generate(seed=args.seed, per_quadrant=args.per)
    rows = []
    for it in items:
        rows.append(
            {
                "item_id": it["item_id"],
                "题号": it["item_id"].split("-")[-1],
                "象限": it["quadrant"],
                "题目": (it["passage"] + "\n" if it["passage"] else "") + it["question"],
                "你的答案": "",
                "answer_type（value/abstain）": "",
                "confidence(0-100)": "",
                "用时(秒)": "",
            }
        )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"答题纸已生成：{args.out}（{len(rows)} 题，每个象限 {args.per} 题）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
