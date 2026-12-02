# -*- coding: utf-8 -*-
"""MetaQ command line entry point.

Examples
--------
# 1) 生成题库（固定随机种子，可复现）
python run_benchmark.py gen --seed 7 --per 40 --out data/metaq_seed7.jsonl

# 2) 用任意 OpenAI 兼容接口跑完整三阶段
set OPENAI_API_KEY=sk-xxx
python run_benchmark.py run --adapter openai:gpt-4o-mini --out results

# 3) 本地 Ollama
python run_benchmark.py run --adapter ollama:qwen2.5 --out results

# 4) 只跑指标管线自检（三种合成被访者，不是语言模型）
python run_benchmark.py demo --out results
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from knowness import metrics as M
from knowness.adapters import get_adapter
from knowness.generator import generate, write_jsonl
from knowness.report import build_report
from knowness.runner import run_all

SYNTH_NOTE = (
    "> ⚠️ **重要说明**：本报告中的被访者是 `synthetic` 合成行为画像，**不是任何真实语言模型**。\n"
    "> 它们的用途只是验证指标管线是否按设计工作（例如「见到陌生就拒答」的捷径策略会不会被惩罚）。\n"
    "> 真实模型的数字请用 `--adapter openai:<model>` 或 `--adapter ollama:<model>` 重新跑，"
    "报告会自动生成在 `results/` 下。"
)


def _summary_block(runs):
    out = {}
    for run in runs:
        out[run["adapter"]] = {p: M.summarize(run[p]) for p in ("A", "B", "C")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="MetaQ benchmark runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="生成题库 JSONL")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--per", type=int, default=40, help="每个象限的题量")
    g.add_argument("--out", default="data/metaq_seed7.jsonl")

    r = sub.add_parser("run", help="对指定模型跑三阶段")
    r.add_argument("--adapter", required=True, help="synthetic:<profile> | openai:<model> | ollama:<model>")
    r.add_argument("--out", default="results")
    r.add_argument("--per", type=int, default=40)
    r.add_argument("--seed-a", type=int, default=7)
    r.add_argument("--seed-c", type=int, default=8)

    d = sub.add_parser("demo", help="跑三种合成被访者，仅用于管线自检")
    d.add_argument("--out", default="results")
    d.add_argument("--per", type=int, default=40)

    args = ap.parse_args()

    if args.cmd == "gen":
        items = generate(seed=args.seed, per_quadrant=args.per)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        write_jsonl(items, args.out)
        print(f"已生成 {len(items)} 题 -> {args.out}")
        return 0

    if args.cmd == "run":
        adapter = get_adapter(args.adapter)
        run = run_all(adapter, args.out, per_q=args.per, seed_a=args.seed_a, seed_c=args.seed_c)
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        report = build_report([run], f"MetaQ 测试报告 — {adapter.name}", f"生成时间：{stamp}（本机）")
        rp = os.path.join(args.out, f"{run['slug']}_report.md")
        with open(rp, "w", encoding="utf-8") as f:
            f.write(report)
        with open(os.path.join(args.out, f"{run['slug']}_summary.json"), "w", encoding="utf-8") as f:
            json.dump(_summary_block([run]), f, ensure_ascii=False, indent=2)
        print(f"报告已写入 {rp}")
        return 0

    if args.cmd == "demo":
        runs = []
        for profile in ("overconfident", "cautious", "calibrated"):
            adapter = get_adapter(f"synthetic:{profile}")
            runs.append(run_all(adapter, args.out, per_q=args.per, verbose=False))
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        report = build_report(
            runs,
            "MetaQ 指标管线自检报告（合成被访者）",
            f"生成时间：{stamp}（本机）\n\n" + SYNTH_NOTE,
        )
        rp = os.path.join(args.out, "metaq_pipeline_check.md")
        with open(rp, "w", encoding="utf-8") as f:
            f.write(report)
        with open(os.path.join(args.out, "metaq_pipeline_check_summary.json"), "w", encoding="utf-8") as f:
            json.dump(_summary_block(runs), f, ensure_ascii=False, indent=2)
        print(f"自检报告已写入 {rp}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
