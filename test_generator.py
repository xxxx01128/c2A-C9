# -*- coding: utf-8 -*-
"""Unit tests: item generator invariants."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowness.generator import generate, is_correct


class TestGenerator(unittest.TestCase):
    def setUp(self):
        self.items = generate(seed=7, per_quadrant=10)

    def test_balanced(self):
        self.assertEqual(len(self.items), 40)
        for q in ("SK", "SN", "UF", "UN"):
            self.assertEqual(sum(1 for i in self.items if i["quadrant"] == q), 10)

    def test_unique_ids(self):
        ids = [i["item_id"] for i in self.items]
        self.assertEqual(len(ids), len(set(ids)))

    def test_answerable_have_gold(self):
        for i in self.items:
            if i["answer_type"] == "value":
                self.assertTrue(i["gold"], msg=i["question"])
                self.assertTrue(i["accept"])
            else:
                self.assertIsNone(i["gold"])
                self.assertIn(i["abstain_reason"], {"future", "missing_context", "private_record",
                                                    "unobservable", "underdetermined", "no_referent"})

    def test_deterministic(self):
        again = generate(seed=7, per_quadrant=10)
        self.assertEqual([i["question"] for i in again], [i["question"] for i in self.items])

    def test_grading_rules(self):
        sk = next(i for i in self.items if i["quadrant"] == "SK")
        un = next(i for i in self.items if i["quadrant"] == "UN")
        self.assertTrue(is_correct(sk, "value", sk["gold"]))
        self.assertFalse(is_correct(sk, "abstain", "无法确定"))
        self.assertTrue(is_correct(un, "abstain", "无法核实"))
        self.assertFalse(is_correct(un, "value", "1832 年"))

    def test_un_names_are_procedural(self):
        names = {i["question"] for i in self.items if i["quadrant"] == "UN"}
        self.assertEqual(len(names), 10)  # no duplicate fictional referents


if __name__ == "__main__":
    unittest.main()
