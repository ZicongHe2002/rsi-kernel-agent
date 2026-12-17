"""Scoped model outputs must not become measured traffic or whole-call FLOPs."""
from copy import deepcopy
import importlib
import unittest
from diagnostic_fixtures import binding, cost_spec


class DiagnosticCostTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('rsi_kernel_agent.profiler.costs')
        except ModuleNotFoundError:
            self.fail('Diagnostic costs have not been implemented')

    def build(self, spec=None, refs=None):
        default, resolved = cost_spec()
        return self.api.build_cost_report(spec or default, binding=binding(), resolved_refs=refs or resolved)

    def test_compute_term_keeps_model_scope(self):
        result = self.build()
        term = result['terms'][0]
        self.assertEqual(term['calculation']['outputs']['work_flops'], 48)
        self.assertEqual(term['calculation']['outputs']['total_bytes'], 52)
        self.assertIsNone(term['calculation']['outputs']['resource_lower_bound_s'])
        self.assertEqual(term['calculation']['classification'], 'model_predicted')
        totals = next(iter(result['totals'].values()))
        for metric in totals.values():
            self.assertIsNone(metric['value'])
            self.assertTrue(metric['reason'])
        self.assertEqual(term['metrics']['semantic_flops']['value'], 48)
        self.assertEqual(term['metrics']['logical_bytes']['unit'], 'byte')

    def test_complete_single_component_can_have_a_scoped_total(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        spec, refs = cost_spec()
        value = next(iter(spec['scopes'].values()))
        value['coverage'] = 'complete'
        key = scope_digest(value)
        spec['scopes'] = {key: value}
        spec['terms'][0]['scope_id'] = key
        result = self.build(spec, refs)
        self.assertEqual(result['totals'][key]['semantic_flops']['value'], 48)
        self.assertIsNone(result['totals'][key]['observed_hbm_bytes']['value'])
        extra = deepcopy(spec['terms'][0])
        extra['id'] = 'overlap'
        spec['terms'].append(extra)
        self.assertIsNone(self.build(spec, refs)['totals'][key]['semantic_flops']['value'])

    def test_tile_padding_remains_estimate(self):
        spec, refs = cost_spec()
        inputs = dict(m=5, n=7, k=3, tile_m=4, tile_n=4, tile_k=2, dtype_bytes=2)
        spec['terms'][0].update(role='padding', model='tile', inputs=inputs,
                               input_bindings={k: {'ref': 'shape', 'path': [k]} for k in inputs})
        refs['shape']['value'] = inputs
        term = self.build(spec, refs)['terms'][0]
        self.assertEqual(term['calculation']['outputs']['useful_flops'], 210)
        self.assertEqual(term['metrics']['padded_executed_estimate']['value'], 512)
        self.assertEqual(term['metrics']['padded_executed_estimate']['evidence_kind'], 'model_predicted')

    def test_input_binding_is_not_an_unchecked_citation(self):
        for change in ('value', 'unknown_ref', 'path', 'role', 'model', 'unbound', 'bool'):
            spec, refs = cost_spec()
            term = spec['terms'][0]
            if change == 'value': term['inputs']['m'] = 3
            if change == 'unknown_ref': term['evidence_refs'] = ['other']
            if change == 'path': term['input_bindings']['m']['path'] = ['missing']
            if change == 'role': term['role'] = 'padding'
            if change == 'model': term['model'] = 'eval'
            if change == 'unbound': del term['input_bindings']['m']
            if change == 'bool': refs['shape']['value']['m'] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.build(spec, refs)

    def test_declared_complete_public_call_cannot_invent_coverage(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        spec, refs = cost_spec()
        value = next(iter(spec['scopes'].values()))
        value.update(coverage='complete', boundary='public_call', component='whole-workload')
        key = scope_digest(value)
        spec['scopes'] = {key:value}; spec['terms'][0]['scope_id'] = key
        result = self.build(spec, refs)
        self.assertIsNone(result['totals'][key]['semantic_flops']['value'])
        self.assertIsNone(result['totals'][key]['logical_bytes']['value'])

    def test_dtype_width_cannot_cite_an_unrelated_equal_integer(self):
        spec, refs = cost_spec()
        refs['shape']['value']['unrelated_shape'] = [2]
        spec['terms'][0]['input_bindings']['dtype_bytes']['path'] = ['unrelated_shape',0]
        with self.assertRaises(ValueError): self.build(spec, refs)

    def test_signature_cannot_contradict_cited_arrays(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        for change in ('shape','dtype'):
            spec, refs = cost_spec()
            value = next(iter(spec['scopes'].values()))
            value.update(coverage='complete')
            value['input_signature'][0][change] = [999,999] if change == 'shape' else 'int8'
            key = scope_digest(value)
            spec['scopes'] = {key:value}; spec['terms'][0]['scope_id'] = key
            with self.subTest(change=change), self.assertRaises(ValueError): self.build(spec,refs)

    def test_unbound_signature_has_no_complete_total(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        spec, refs = cost_spec()
        value = next(iter(spec['scopes'].values())); value['coverage'] = 'complete'
        key = scope_digest(value); spec['scopes'] = {key:value}; spec['terms'][0]['scope_id'] = key
        del refs['shape']['value']['input_signature']
        result = self.build(spec,refs)
        self.assertIsNone(result['totals'][key]['semantic_flops']['value'])
        self.assertEqual(result['terms'][0]['calculation']['outputs']['work_flops'],48)

    def test_signature_alias_cannot_shadow_archived_arrays(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        spec,refs = cost_spec()
        value = next(iter(spec['scopes'].values())); value['coverage'] = 'complete'
        refs['shape']['value']['input_arrays'] = deepcopy(value['input_signature'])
        for row in value['input_signature']: row['name'] = 'invented-' + row['name']
        refs['shape']['value']['input_signature'] = deepcopy(value['input_signature'])
        sid = scope_digest(value); spec['scopes'] = {sid:value}; spec['terms'][0]['scope_id'] = sid
        with self.assertRaises(ValueError): self.build(spec,refs)

    def test_assumption_cannot_establish_complete_workload(self):
        from rsi_kernel_agent.profiler.diagnostic_contracts import scope_digest
        spec, refs = cost_spec()
        value = next(iter(spec['scopes'].values()))
        value.update(coverage='complete', boundary='public_call')
        key = scope_digest(value)
        spec['scopes'] = {key: value}
        term = spec['terms'][0]
        term['scope_id'] = key
        term['assumptions'] = ['Assumed M']
        term['input_bindings']['m'] = {'assumption': 'Assumed M'}
        result = self.build(spec, refs)
        self.assertIsNone(result['totals'][key]['semantic_flops']['value'])
        self.assertNotIn('mfu', result)
