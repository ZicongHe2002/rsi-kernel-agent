"""Static predicates cannot launder compiler/model output into measurements."""
import unittest
from rsi_kernel_agent.profiler.outputs import _predicate


class DiagnosticAnalyzerTests(unittest.TestCase):
    def observation(self, ref, path, value):
        return dict(strategy_id='A', refs=[ref], predicate=dict(ref=ref, path=path, value=value))

    def test_static_count_is_compiler_category_and_not_runtime_fact(self):
        catalog = {'llo:A:x': dict(kind='StaticLLO', availability='available', strategy_id='A',
                                  value=dict(evidence_kind='compiler_estimated', summary={'count': 1}))}
        result = _predicate(self.observation('llo:A:x', ['summary', 'count'], 1), catalog)
        self.assertEqual(result[0], 'compiler_estimate')

    def test_bundle_summary_never_replaces_measured_evidence(self):
        catalog = {'diagnostic:A': dict(kind='BaselineDiagnostic', availability='available', strategy_id='A',
                                        value={'latency_ms': 3})}
        self.assertIsNone(_predicate(self.observation('diagnostic:A', ['latency_ms'], 3), catalog))

    def test_exploratory_comparison_is_not_a_strict_fact(self):
        catalog = {'llo-diff:A:c': dict(kind='StaticLLOComparison', availability='partial', strategy_id='A',
            value=dict(evidence_kind='compiler_estimated', rows=[{'status':'exploratory','strict_static_eligible':False}]))}
        self.assertIsNone(_predicate(self.observation('llo-diff:A:c',['rows',0,'status'],'exploratory'),catalog))

    def test_cost_is_mathematical_prediction(self):
        catalog = {'cost:A:m': dict(kind='DiagnosticCost', availability='available', strategy_id='A',
                                    value=dict(evidence_kind='model_predicted', flops=48))}
        result = _predicate(self.observation('cost:A:m', ['flops'], 48), catalog)
        self.assertEqual(result[0], 'mathematical_prediction')
