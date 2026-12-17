"""Pure search policy behavior and real NoteStore integration."""
import copy
import importlib
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest


def note(key, title='General', content='', category='notes', updated='2020-01-01'):
    return dict(id=key, title=title, content=content, category=category, updated=updated, revision='a' * 64)


class SearchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('search_policy'), 'Search policy is not implemented')
        self.api = importlib.import_module('search_policy')

    def ranked(self, notes, query):
        return [n['id'] for n in self.api.rank_notes(notes, query)]

    def test_bilingual_concepts_not_query_answer_mapping(self):
        rows = [note('register', content='Shorten live ranges to reduce register spilling.'),
                note('dma', content='Start DMA and wait before reuse.'),
                note('double', content='Independent double buffering needs two tiles.')]
        self.assertEqual(self.ranked(rows, '减少寄存器溢出'), ['register'])
        self.assertEqual(self.ranked(rows, 'spill'), ['register'])
        self.assertEqual(self.ranked(rows, '双缓冲'), ['double'])
        self.assertEqual(self.ranked(rows, 'DMA'), ['dma'])
        self.assertEqual(self.ranked(rows, 'attention'), [])

    def test_related_terms_cannot_retrieve_alone(self):
        rows = [note('transfer', content='Overlap data movement and transfer.'),
                note('admin', content='DMA is a filing label.', updated='2099'),
                note('pipeline', content='DMA begins an independent transfer.')]
        self.assertEqual(self.ranked(rows, 'DMA'), ['pipeline', 'admin'])

    def test_relevance_precedes_mtime(self):
        rows = [note('body', content='Pipeline DMA.', updated='2099'),
                note('category', category='TPU/DMA', content='Pipeline.'),
                note('heading', content='## DMA\nPipeline.')]
        self.assertEqual(self.ranked(rows, 'DMA'), ['heading', 'category', 'body'])
        rows[1]['updated'] = '2200'
        self.assertEqual(self.ranked(rows, 'DMA'), ['heading', 'category', 'body'])

    def test_repetition_does_not_boost_score(self):
        plan = self.api.plan_query('DMA overlap')
        one = note('one', content='DMA overlap transfer')
        repeated = note('repeated', content='DMA overlap transfer ' * 200)
        self.assertEqual(self.api.score_note(one, plan), self.api.score_note(repeated, plan))
        self.assertEqual(self.api.score_note(one, self.api.plan_query('DMA DMA overlap overlap'))[1:],
                         self.api.score_note(one, plan)[1:])

    def test_literal_paths_unicode_and_no_token_fallback(self):
        rows = [note('method', category='RSI/Methods', content='foo_bar-x.v1'),
                note('path', category='机器学习/TPU', content='同步信号'),
                note('other', content='TPU overview')]
        self.assertEqual(self.ranked(rows, 'RSI/Methods'), ['method'])
        self.assertEqual(self.ranked(rows, '机器学习/TPU'), ['path'])
        self.assertEqual(self.ranked(rows, 'foo_bar-x.v1'), ['method'])
        self.assertEqual(self.ranked(rows, '同步信号'), ['path'])
        self.assertEqual(self.ranked(rows, 'ＤＭＡ'), [])
        self.assertEqual(self.ranked(rows, '?!'), [])
        self.assertEqual(self.ranked(rows, 'the and'), [])
        self.assertEqual(self.ranked(rows, '不存在的内容'), [])
        self.assertEqual(set(self.ranked(rows, ' \t ')), {'method', 'path', 'other'})
        self.assertEqual(self.ranked([note('wide', content='ＤＭＡ')], 'dma'), ['wide'])
        self.assertEqual(self.ranked([note('legacy', content='é')], 'e'), ['legacy'])

    def test_headings_inside_fences_are_not_heading_boosts(self):
        rows = [note('real', content='## DMA\nUseful section.'),
                note('code', content='```python\n## DMA\n```\n', updated='2099')]
        self.assertEqual(self.ranked(rows, 'DMA'), ['real', 'code'])
        self.assertEqual(self.api.score_note(rows[1], self.api.plan_query('DMA')), (1, 1, 1, 0))

    def test_full_phrase_is_preferred_and_negation_is_not_removed(self):
        rows = [note('phrase', content='overlap DMA'), note('tokens', title='DMA overlap')]
        self.assertEqual(self.ranked(rows, 'overlap DMA'), ['phrase', 'tokens'])
        plan = self.api.plan_query('not DMA without buffers')
        self.assertTrue({'not', 'without'} <= {group.key for group in plan.groups})

    def test_latin_boundaries_do_not_match_alias_fragments(self):
        # Whole-literal compatibility retains "spill" substring results, but the
        # concept expansion must not find these via the Chinese spill alias.
        rows = [note('wrong', content='spillway dmain'), note('right', content='register spilling')]
        self.assertEqual(self.ranked(rows, '寄存器溢出'), ['right'])

    def test_identifiers_and_unicode_words_do_not_split_into_false_candidates(self):
        for query, fragment in (('foo__bar', 'foo'), ('foo--bar', 'bar'),
                                ('foo..bar', 'foo'), ("foo''bar", 'bar'),
                                ('_foo', 'foo'), ('résumé', 'sum'),
                                ('spilĺ', 'spill'), ('prefix--spill', 'spilling')):
            with self.subTest(query=query):
                rows = [note('fragment', content=fragment), note('whole', content=query)]
                self.assertEqual(self.ranked(rows, query), ['whole'])

    def test_alias_boundaries_include_unicode_letters_and_combining_marks(self):
        rows = [note('suffix', content='spillé'), note('prefix', content='éspill'),
                note('mark', content='spilĺ'), note('greek', content='spillsλ'),
                note('correct', content='register spilling')]
        self.assertEqual(self.ranked(rows, '寄存器溢出'), ['correct'])

    def test_mixed_alias_remains_searchable_inside_chinese_sentences(self):
        english = note('english', content='Use online softmax with a running maximum.')
        chinese = note('chinese', content='使用在线softmax算法')
        self.assertEqual(self.ranked([english], '使用在线softmax算法'), ['english'])
        self.assertEqual(self.ranked([chinese], 'online softmax'), ['chinese'])
        self.assertEqual(self.ranked([note('wrong', content='在线softmaxé')], 'online softmax'), [])

    def test_continuation_fences_preserve_enclosing_list_indentation(self):
        containers = ('- item\n\n', '1. item\n\n', '- outer\n  - inner\n\n')
        for container, indent in zip(containers, (2, 3, 4)):
            with self.subTest(container=container):
                text = container + ' ' * indent + '```python\n' + ' ' * indent + 'code\n' + ' ' * (indent + 3) + '```\n\n# DMA\n'
                self.assertEqual(self.api.score_note(note('root', content=text), self.api.plan_query('DMA')), (1, 1, 6, 0))
        # A top-level fence's own indentation is not a list container offset:
        # five spaces cannot close it, so the following ATX line stays code.
        top = '  ```python\ncode\n     ```\n# DMA\n'
        self.assertEqual(self.api.score_note(note('top', content=top), self.api.plan_query('DMA')), (1, 1, 1, 0))

    def test_list_and_quote_fences_are_body_not_headings(self):
        examples = ('- ```python\n  # DMA\n  ```\n',
                    '10. ~~~python\n    # DMA\n    ~~~\n',
                    '> - ```python\n>   # DMA\n>   ```\n',
                    '- Outer\n  - ```python\n    # DMA\n    ```\n',
                    '```markdown\n> Quoted example\n# DMA\n```\n',
                    '> ```markdown\n> > Nested quote\n> # DMA\n> ```\n')
        for code in examples:
            with self.subTest(code=code):
                rows = [note('code', content=code, updated='2099'),
                        note('category', category='DMA', content='Administrative note.')]
                self.assertEqual(self.api.score_note(rows[0], self.api.plan_query('DMA')), (1, 1, 1, 0))
                self.assertEqual(self.ranked(rows, 'DMA'), ['category', 'code'])
                following = note('real', content=code + '\n## Overlap\nIndependent work.')
                self.assertEqual(self.api.score_note(following, self.api.plan_query('overlap')), (1, 1, 6, 0))

    def test_group_cap_falls_back_to_whole_literal_without_truncation(self):
        query = ' '.join(f'token{i}' for i in range(33))
        plan = self.api.plan_query(query)
        self.assertTrue(plan.literal_only)
        self.assertEqual(self.ranked([note('partial', content='token0'), note('full', content=query)], query), ['full'])

    def test_no_mutation_and_stable_empty_query_order(self):
        rows = [note('a', content='DMA', updated='2020'), note('b', content='DMA', updated='2020'),
                note('c', content='DMA', updated='2021')]
        before = copy.deepcopy(rows)
        self.assertEqual(self.ranked(rows, ''), ['c', 'b', 'a'])
        self.assertEqual(self.ranked(rows, 'DMA'), ['c', 'b', 'a'])
        self.assertEqual(rows, before)


class NoteSearchTests(unittest.TestCase):
    def test_listing_uses_relevance_without_changing_metadata_or_bytes(self):
        from server import NoteStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = {'old.md': b'# DMA transfer\nIndependent double buffering.\n',
                   'new.md': b'# Admin\nDMA is a label.\n'}
            for i, (key, body) in enumerate(raw.items()):
                (root / key).write_bytes(body)
                os.utime(root / key, (1700000000 + i, 1700000000 + i))
            store = NoteStore(root)
            result = store.listing('DMA')
            self.assertEqual([r['id'] for r in result['notes']], ['old.md', 'new.md'])
            self.assertEqual([r['id'] for r in store.listing()['notes']], ['new.md', 'old.md'])
            self.assertEqual(set(result), {'notes', 'categories'})
            self.assertEqual(set(result['notes'][0]), {'id', 'title', 'category', 'updated', 'revision', 'excerpt'})
            self.assertEqual({key: (root / key).read_bytes() for key in raw}, raw)


if __name__ == '__main__':
    unittest.main()
