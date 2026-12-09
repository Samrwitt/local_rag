"""Phase 13 retrieval metric helpers."""

from __future__ import annotations

import unittest


class EvalMetricsTests(unittest.TestCase):
    def test_recall_precision_mrr_ndcg(self):
        from local_rag.eval.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

        relevant = {"a", "b"}
        ranked = ["c", "a", "d", "b"]
        self.assertAlmostEqual(recall_at_k(relevant, ranked, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(relevant, ranked, 2), 0.5)
        self.assertAlmostEqual(mrr(relevant, ranked), 0.5)
        self.assertGreater(ndcg_at_k(relevant, ranked, 4), 0.0)


if __name__ == "__main__":
    unittest.main()
