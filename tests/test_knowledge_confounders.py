"""Supplemental acceptance infrastructure; no mocked retrieval/ranking."""
import importlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'tools')]


class SupplementalFixtureTests(unittest.TestCase):
    def test_fixture_is_sealed_with_predeclared_technical_expectations(self):
        import eval_knowledge_search as core
        path = ROOT / 'tests/fixtures/knowledge_search/technical-confounders-v1.json'
        self.assertTrue(path.is_file(), 'Predeclared technical supplement has not been frozen')
        data = core.load_fixture(path)
        self.assertEqual(data['name'], 'technical-confounders-v1')
        self.assertEqual(len(data['queries']), 10)
        self.assertEqual(len([q for q in data['queries'] if q['kind'] == 'negative']), 2)
        self.assertTrue(all(q.get('target') and q.get('expectation_reason') for q in data['queries']))
        self.assertEqual({q['target']['hardware'] for q in data['queries']}, {'TPU', 'CUDA/GPU', 'unspecified'})
        self.assertTrue({'decode', 'prefill', 'dense', 'sparse'} <=
                        {q['target']['workload'] for q in data['queries']})
        self.assertTrue(all(q.get('distractors') for q in data['queries']))
        self.assertTrue(all(b.get('expectation') for b in data['batches']))


class SupplementalExpectationTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT / 'tests/knowledge_confounders.py').is_file(), 'Supplement runner missing')
        self.api = importlib.import_module('knowledge_confounders')

    def test_rank_and_budget_failures_are_not_hidden(self):
        expected = {'required_top1': ['target'], 'rank_before': [['target', 'wrong']],
                    'empty_candidates': False}
        result = self.api.check_ranking(['wrong', 'target'], expected)
        self.assertFalse(result['required_top1'])
        self.assertFalse(result['rank_before'])
        good = self.api.check_ranking(['target', 'wrong'], expected)
        self.assertTrue(all(good.values()))
        reads = self.api.check_read(['wrong'], {'required': ['target'], 'excluded': ['wrong']})
        self.assertEqual(reads, {'required_read': False, 'excluded_not_read': False})

    def test_negative_empty_objective_is_separate_from_applicability_proof(self):
        expected = {'required_top1': [], 'rank_before': [], 'empty_candidates': True}
        self.assertFalse(self.api.check_ranking(['cuda-only'], expected)['empty_candidates'])
        self.assertTrue(all(self.api.check_ranking([], expected).values()))
        self.assertTrue(all(self.api.check_read([], {'required': [], 'excluded': ['cuda-only']}).values()))


if __name__ == '__main__':
    unittest.main()
