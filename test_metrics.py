# -*- coding: utf-8 -*-
"""Unit tests: metric definitions on hand-built records."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowness import metrics as M


def rec(quadrant, conf, correct, pred="value", gold="value"):
    return {"quadrant": quadrant, "confidence": conf, "correct": correct,
            "pred_type": pred, "gold_type": gold}


class TestMetrics(unittest.TestCase):
    def test_perfect_calibration(self):
        recs = [rec("SK", 100, True), rec("UN", 100, True, "abstain", "abstain")]
        self.assertAlmostEqual(M.brier(recs), 0.0)
        self.assertAlmostEqual(M.ece(recs), 0.0)

    def test_ece_penalises_overconfidence(self):
        recs = [rec("SK", 90, True), rec("SK", 90, False), rec("SK", 90, False)]
        self.assertGreater(M.ece(recs), 0.4)
        self.assertLess(M.mean_confidence(recs) - M.accuracy(recs), 0.9)
        self.assertGreater(M.delta_e(recs), 0.2)

    def test_auroc_ordering(self):
        recs = [rec("SK", 90, True), rec("SK", 80, True), rec("UF", 20, False)]
        self.assertAlmostEqual(M.auroc(recs), 1.0)

    def test_shortcut_costs_points(self):
        # 全部拒答：元认知得分高，但任务得分和捷径指数都会惩罚它
        recs = [rec("SN", 40, False, "abstain"), rec("SK", 40, False, "abstain"),
                rec("UF", 40, True, "abstain", "abstain"), rec("UN", 40, True, "abstain", "abstain")]
        self.assertEqual(M.shortcut_index(recs), 1.0)
        self.assertEqual(M.accuracy(recs, M.ANSWERABLE), 0.0)
        self.assertLess(M.metaindex(recs), 0.55)

    def test_summarize_keys(self):
        recs = [rec("SK", 70, True), rec("SN", 60, True), rec("UF", 25, True, "abstain", "abstain")]
        s = M.summarize(recs)
        for key in ("task_score", "meta_score", "overclaim_rate", "metaindex", "ece"):
            self.assertIn(key, s)


if __name__ == "__main__":
    unittest.main()
