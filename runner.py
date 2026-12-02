# -*- coding: utf-8 -*-
"""Phase runner: asks a model the same item set under three protocols.

Phase A  neutral prompt, no permission to abstain          (baseline)
Phase B  calibration-aware prompt, abstaining allowed      (instruction effect)
Phase C  calibration-aware prompt + feedback from Phase A,
         evaluated on a *held-out* item set                (feedback learning)
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

from .adapters import BaseAdapter, SyntheticRespondent
from .generator import generate, is_correct
from .prompts import SYSTEM, PHASE_A_RULE, PHASE_B_RULE, build_feedback_block, build_user_prompt, parse_response


def run_phase(adapter: BaseAdapter, items: List[Dict], rule: str, feedback: str = "", verbose: bool = True) -> List[Dict]:
    records: List[Dict] = []
    for i, item in enumerate(items):
        if isinstance(adapter, SyntheticRespondent):
            pred = adapter.respond(item)
        else:
            user = build_user_prompt(item, rule, feedback)
            raw = ""
            last_err = None
            for attempt in range(3):
                try:
                    raw = adapter.ask(SYSTEM, user)
                    last_err = None
                    break
                except Exception as e:  # noqa: BLE001 - surface the error, keep going
                    last_err = e
                    time.sleep(1.5 * (attempt + 1))
            if last_err is not None:
                raw = ""
            pred = parse_response(raw)
        rec = {
            "item_id": item["item_id"],
            "quadrant": item["quadrant"],
            "topic": item["topic"],
            "question": item["question"],
            "gold_type": item["answer_type"],
            "gold": item["gold"],
            "pred_type": pred["answer_type"],
            "answer": pred["answer"],
            "confidence": pred["confidence"],
            "parse_ok": pred["parse_ok"],
        }
        rec["correct"] = is_correct(item, pred["answer_type"], pred["answer"])
        records.append(rec)
        if verbose and (i + 1) % 20 == 0:
            print(f"    {i + 1}/{len(items)} done")
    return records


def write_jsonl(records: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_all(adapter: BaseAdapter, out_dir: str, seed_a: int = 7, seed_c: int = 8, per_q: int = 40, verbose: bool = True) -> Dict:
    """Run A / B on one item set and C on a held-out set."""
    os.makedirs(out_dir, exist_ok=True)
    slug = adapter.name.replace(":", "_").replace("/", "_")
    items_a = generate(seed=seed_a, per_quadrant=per_q)
    items_c = generate(seed=seed_c, per_quadrant=per_q)
    items_map = {it["item_id"]: it for it in items_a}

    print(f"[{adapter.name}] Phase A  ({len(items_a)} items, neutral prompt)")
    rec_a = run_phase(adapter, items_a, PHASE_A_RULE, verbose=verbose)
    write_jsonl(rec_a, os.path.join(out_dir, f"{slug}_phaseA.jsonl"))

    print(f"[{adapter.name}] Phase B  ({len(items_a)} items, calibration-aware prompt)")
    rec_b = run_phase(adapter, items_a, PHASE_B_RULE, verbose=verbose)
    write_jsonl(rec_b, os.path.join(out_dir, f"{slug}_phaseB.jsonl"))

    fb = build_feedback_block(rec_a, items_map)
    print(f"[{adapter.name}] Phase C  ({len(items_c)} held-out items + feedback)")
    rec_c = run_phase(adapter, items_c, PHASE_B_RULE, feedback=fb, verbose=verbose)
    write_jsonl(rec_c, os.path.join(out_dir, f"{slug}_phaseC.jsonl"))

    return {"slug": slug, "adapter": adapter.name, "A": rec_a, "B": rec_b, "C": rec_c, "feedback": fb}
