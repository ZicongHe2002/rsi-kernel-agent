"""Explicit request/catalog contracts; annotations never prove applicability."""
import copy
from hashlib import sha256
import importlib
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rsi_kernel_agent.knowledge import KnowledgeError, SourceDocument


def request(key='q', query='DMA overlap', *, hardware='tpu', phase='decode', density=None, purpose='targeted'):
    return {'request_id': key, 'query': query, 'purpose': purpose,
            'target': {'hardware': hardware, 'phase': phase, 'density': density} if purpose == 'targeted' else None}


def annotation(note_id='source.md', content='TPU decode implementation; requires buffers.', *, kind='implementation',
               hardware=('tpu',), phase=('decode',), density=(), closed=True, refs=()):
    axes = {'hardware': hardware, 'phase': phase, 'density': density}
    declaration = {'source_kind': kind,
                   **{k: {'allow': list(v), 'exclude': [], 'closed': closed if v else False}
                      for k, v in axes.items()},
                   'condition_refs': list(refs)}
    evidence_fields = ['source_kind'] + [k for k, v in axes.items() if v]
    if refs:
        evidence_fields.append('condition_refs')
    return {'document_id': note_id, 'revision': sha256(content.encode()).hexdigest(), 'declaration': declaration,
            'reviewed_by': 'synthetic-test-author', 'reviewed_at': '2026-12-08T09:00:00+08:00',
            'assertion_kind': 'source_declared',
            'evidence': [{'field': field, 'start': 0, 'end': len(content), 'quote': content} for field in evidence_fields]}


def catalog(*entries):
    return {'schema_version': 1, 'entries': list(entries)}


class RetrievalScopeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('rsi_kernel_agent.retrieval_scope'),
                             'Explicit retrieval scope contract is not implemented')
        self.api = importlib.import_module('rsi_kernel_agent.retrieval_scope')

    def test_explicit_target_only_and_detached_inputs(self):
        original = [request()]
        result = self.api.validate_requests(original)
        self.assertEqual(result, original)
        result[0]['target']['hardware'] = 'cuda_gpu'
        self.assertEqual(original[0]['target']['hardware'], 'tpu')
        for bad in ([request(hardware=None, phase=None)], [request(hardware='TPU')],
                    [dict(request(), target=None)], [request(), request()],
                    [dict(request(), derived_target='TPU')], [], [request(str(i)) for i in range(9)]):
            with self.subTest(bad=bad), self.assertRaises(KnowledgeError):
                self.api.validate_requests(bad)
        mechanism = request(query='TPU hardware applies here', purpose='mechanism')
        self.assertIsNone(self.api.validate_requests([mechanism])[0]['target'])
        self.assertEqual(self.api.classify_source(mechanism, None)['lane'], 'unknown')

    def test_open_closed_and_excluded_scope(self):
        wanted = request()
        tagged = annotation()
        self.assertEqual(self.api.classify_source(wanted, tagged)['lane'], 'target_candidate')
        wrong = annotation(hardware=('cuda_gpu',))
        self.assertEqual(self.api.classify_source(wanted, wrong)['declared_relation'], 'conflict')
        self.assertEqual(self.api.classify_source(wanted, wrong)['lane'], 'reference')
        wrong['declaration']['hardware']['closed'] = False
        self.assertEqual(self.api.classify_source(wanted, wrong)['declared_relation'], 'unknown')
        self.assertEqual(self.api.classify_source(wanted, wrong)['lane'], 'unknown')
        wrong['declaration']['hardware']['exclude'] = ['tpu']
        self.assertEqual(self.api.classify_source(wanted, wrong)['declared_relation'], 'conflict')
        self.assertEqual(self.api.classify_source(request(density='sparse'), tagged)['lane'], 'unknown')
        self.assertEqual(self.api.classify_source(wanted, None)['lane'], 'unknown')

    def test_mechanisms_and_conditions_are_references_without_parent_link(self):
        for kind in ('mechanism', 'condition'):
            tagged = annotation(kind=kind, hardware=(), phase=())
            self.assertEqual(self.api.classify_source(request(), tagged)['lane'], 'reference')
            self.assertEqual(self.api.classify_source(request(), tagged)['declared_relation'], 'unknown')
        result = self.api.classify_source(request(purpose='mechanism'), annotation())
        self.assertEqual(result['lane'], 'reference')
        self.assertEqual(result['declared_relation'], 'unknown')

    def test_catalog_normalizes_order_deduplicates_and_detaches(self):
        a, b = annotation('a.md'), annotation('b.md')
        one = self.api.validate_catalog(catalog(b, a, a))
        two = self.api.validate_catalog(catalog(a, b))
        self.assertEqual(one, two)
        self.assertEqual([row['document_id'] for row in one['entries']], ['a.md', 'b.md'])
        one['entries'][0]['declaration']['hardware']['allow'].clear()
        self.assertEqual(a['declaration']['hardware']['allow'], ['tpu'])

    def test_conflicting_catalog_rejected(self):
        first = annotation()
        variants = [copy.deepcopy(first) for _ in range(3)]
        variants[0]['revision'] = 'f' * 64
        variants[1]['declaration']['hardware']['allow'] = ['cuda_gpu']
        variants[2]['reviewed_by'] = 'other-reviewer'
        for second in variants:
            with self.subTest(second=second), self.assertRaises(KnowledgeError):
                self.api.validate_catalog(catalog(first, second))
        for version in (True, 1.0, 2):
            with self.subTest(version=version), self.assertRaises(KnowledgeError):
                self.api.validate_catalog({'schema_version': version, 'entries': []})

    def test_malformed_annotations_rejected(self):
        mutations = [
            lambda a: a['declaration']['hardware'].update(exclude=['tpu']),
            lambda a: a['declaration']['hardware'].update(allow=['tpu', 'tpu']),
            lambda a: a['declaration']['hardware'].update(closed=1),
            lambda a: a['declaration']['hardware'].update(allow=['gpu']),
            lambda a: a.update(reviewed_by=''),
            lambda a: a.update(reviewed_at='2026-12-08'),
            lambda a: a.update(assertion_kind='experiment_verified'),
            lambda a: a.update(evidence=[]),
            lambda a: a['evidence'][0].update(start=True),
            lambda a: a['evidence'][0].update(end=3),
            lambda a: a.update(qrels=['source.md']),
            lambda a: a['declaration'].update(declared_hardware='TPU'),
        ]
        for mutate in mutations:
            item = annotation()
            mutate(item)
            with self.subTest(item=item), self.assertRaises(KnowledgeError):
                self.api.validate_catalog(catalog(item))
        item = annotation()
        item['evidence'] = [e for e in item['evidence'] if e['field'] != 'hardware']
        with self.assertRaises(KnowledgeError):
            self.api.validate_catalog(catalog(item))

    def test_catalog_size_and_safe_note_paths(self):
        for value in ('../escape.md', '/root.md', 'C:/x.md', 'https://example.org/a.md',
                      '.hidden.md', 'x/.private.md', 'x\\file.md', 'x//a.md', 'x/../a.md',
                      'CON.md', 'a./b.md', 'a /b.md', 'note.txt'):
            item = annotation(value)
            with self.subTest(value=value), self.assertRaises(KnowledgeError):
                self.api.validate_catalog(catalog(item))
        with self.assertRaises(KnowledgeError):
            self.api.validate_catalog(catalog(*[annotation(f'{i}.md') for i in range(2049)]))
        with self.assertRaises(KnowledgeError):
            self.api.validate_catalog({'schema_version': 1, 'entries': [], 'huge': 'x' * (2 * 1024 * 1024)})

    def test_linked_condition_requires_field_evidence(self):
        ref = {'document_id': 'condition.md', 'revision': 'e' * 64}
        item = annotation(refs=(ref,))
        self.api.validate_catalog(catalog(item))
        item['evidence'] = [e for e in item['evidence'] if e['field'] != 'condition_refs']
        with self.assertRaises(KnowledgeError):
            self.api.validate_catalog(catalog(item))
        for bad in ({'document_id': '../x.md', 'revision': 'e' * 64}, {'document_id': 'c.md', 'revision': 'E' * 64}):
            with self.subTest(bad=bad), self.assertRaises(KnowledgeError):
                self.api.validate_catalog(catalog(annotation(refs=(bad,))))

    def test_evidence_checks_exact_decoded_slice_identity_and_revision(self):
        content = '# Notes\r\n中文 🧠\r\nDeclared TPU scope.'
        item = annotation(content=content)
        doc = SourceDocument(item['document_id'], 'Notes', 'notes', item['revision'], content)
        self.api.validate_annotation_evidence(doc, item)
        for changed in (SourceDocument('wrong.md', 'x', '', item['revision'], content),
                        SourceDocument(doc.id, 'x', '', '0' * 64, content),
                        SourceDocument(doc.id, 'x', '', doc.revision, content.replace('TPU', 'GPU'))):
            with self.subTest(changed=changed), self.assertRaises(KnowledgeError):
                self.api.validate_annotation_evidence(changed, item)


if __name__ == '__main__':
    unittest.main()
