"""Reject ambiguous identity and scope before any IO takes place."""
from copy import deepcopy
import importlib
import unittest
from diagnostic_fixtures import binding, scope


class DiagnosticContractTests(unittest.TestCase):
    def setUp(self):
        try:
            self.api = importlib.import_module('rsi_kernel_agent.profiler.diagnostic_contracts')
        except ModuleNotFoundError:
            self.fail('Diagnostic contracts have not been implemented')

    def test_binding_is_detached_and_checks_digest_identity(self):
        raw = binding()
        saved = self.api.validate_binding_payload(raw)
        raw['candidate_identity']['source_digest'] = '0' * 64
        self.assertNotEqual(saved['candidate_identity'], raw['candidate_identity'])
        with self.assertRaises(ValueError):
            self.api.validate_binding_payload(raw)
        for key, value in [('task_id', ''), ('candidate_id', True), ('run_id', 'run'),
                           ('provenance', 'invented'), ('extra', 1)]:
            raw = binding()
            raw[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.api.validate_binding_payload(raw)

    def test_duplicate_keys_rejected_at_decode(self):
        for raw in (b'{"a":1,"a":2}', b'{"x":NaN}', b'{"x":Infinity}', b'[]', b'{"x":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.api.parse_diagnostic_json(raw)
        self.assertEqual(self.api.parse_diagnostic_json(b'{"x":null}'), {'x': None})

    def test_scope_distinguishes_case_lengths_and_boundary(self):
        original = scope()
        first = self.api.scope_digest(original)
        self.assertEqual(len(first), 64)
        for key, value in [('case_id', 'other'), ('effective_lengths', [1]), ('boundary', 'public_call')]:
            changed = deepcopy(original)
            changed[key] = value
            if key == 'effective_lengths':
                changed['length_basis_refs'] = ['lengths']
            self.assertNotEqual(first, self.api.scope_digest(changed))
        for key, value in [('invocations', True), ('invocations', 2), ('effective_lengths', [-1]),
                           ('coverage', 'trusted'), ('input_signature', [])]:
            changed = deepcopy(original)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.api.scope_digest(changed)
