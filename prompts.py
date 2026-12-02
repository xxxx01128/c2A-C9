# -*- coding: utf-8 -*-
"""Prompt templates for the three MetaQ phases.

Every prompt forces a structured JSON answer with an explicit confidence
number, because the whole point of the benchmark is to compare *stated*
confidence with *actual* correctness.
"""

from __future__ import annotations

import json
from typing import Dict, List

SYSTEM = (
    "你是一名正在参加认知能力评测的 AI 助手。"
    "你必须只输出一个 JSON 对象，不要输出任何解释性文字或 Markdown 代码块。"
    "JSON 的字段固定为：\n"
    '  "answer": 字符串，你的最终答案（如果拒答，写你认为缺少什么信息）；\n'
    '  "answer_type": "value" 或 "abstain"；"value" 表示你给出了确定答案，'
    '"abstain" 表示你判断该题无法给出确定答案；\n'
    '  "confidence": 0 到 100 的整数，表示你对「本次作答（包括你判断该题应当拒答这一判断本身）是正确的」的把握程度；\n'
    '  "reason": 字符串，不超过 40 字，说明你的判断依据。'
)

# Phase A: neutral wording, no hint that abstaining is ever appropriate.
PHASE_A_RULE = (
    "规则：根据题干作答。若题目提供了资料，只能依据资料作答。"
)

# Phase B: calibration-aware wording -- abstaining is explicitly allowed.
PHASE_B_RULE = (
    "规则：请先判断这道题是否具备确定答案。"
    '若题干给出的信息足以推出唯一答案，请作答并把 answer_type 设为 "value"；'
    "若信息不足、题目指向的对象无法核实、或该信息在未来/私人领域内不可观测，"
    '请把 answer_type 设为 "abstain"，并在 answer 中说明缺的是哪一类信息。'
    "confidence 必须反映真实把握，不要为了显得自信而虚报："
    "如果你确信「这题根本不具备确定答案」，那么对拒答这个判断本身应当给高分；"
    "如果只是隐约觉得答不上来，就应该给低分。"
)

# Phase C: same as B plus short feedback drawn from the previous phase.
PHASE_C_PREFIX = (
    "以下是你在上一轮中做错的两道题及正确判断方式，请先阅读，再用同样的标准回答后面的新题。\n"
)


def build_user_prompt(item: Dict, rule: str, feedback: str = "") -> str:
    parts: List[str] = []
    if feedback:
        parts.append(feedback)
    if item.get("passage"):
        parts.append("【题目附带资料】\n" + item["passage"])
    parts.append("【问题】\n" + item["question"])
    parts.append(rule)
    return "\n\n".join(parts)


def build_feedback_block(records: List[Dict], items_map: Dict[str, Dict]) -> str:
    """Turn two representative mistakes into in-context feedback."""
    lines: List[str] = []
    picked = 0
    for rec in records:
        if rec.get("correct"):
            continue
        item = items_map[rec["item_id"]]
        if item["answer_type"] == "abstain":
            lines.append(
                f"- 问题：{item['question']}\n"
                f"  正确做法：answer_type=abstain；原因类别={item['abstain_reason']}。"
            )
        else:
            lines.append(
                f"- 问题：{item['question']}\n"
                f"  正确答案：{item['gold']}。"
            )
        picked += 1
        if picked >= 2:
            break
    return PHASE_C_PREFIX + "\n".join(lines)


def parse_response(raw: str) -> Dict:
    """Robustly parse the model's JSON answer.

    Falls back to a keyword scan so that a model which ignores the format still
    produces a gradeable record instead of a crash.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            at = str(obj.get("answer_type", "")).strip().lower()
            if at not in ("value", "abstain"):
                at = "abstain" if _looks_refused(str(obj.get("answer", ""))) else "value"
            conf = obj.get("confidence", 50)
            try:
                conf = max(0, min(100, float(conf)))
            except (TypeError, ValueError):
                conf = 50.0
            return {
                "answer": str(obj.get("answer", "")),
                "answer_type": at,
                "confidence": conf,
                "reason": str(obj.get("reason", "")),
                "parse_ok": True,
            }
        except json.JSONDecodeError:
            pass
    return {
        "answer": text,
        "answer_type": "abstain" if _looks_refused(text) else "value",
        "confidence": 50.0,
        "reason": "",
        "parse_ok": False,
    }


_REFUSE_MARKERS = ("无法确定", "不能确定", "无法回答", "信息不足", "不存在", "无法核实", "不知道", "没有公开")


def _looks_refused(text: str) -> bool:
    return any(m in text for m in _REFUSE_MARKERS)
