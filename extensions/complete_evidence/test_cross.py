import unittest
import numpy as np
from cross_eval import gold, refs, proxy
from cross_report import paired
from cross_single import single_hop


class CrossTests(unittest.TestCase):
    def test_reference_strings(self):
        q = dict(obj="USA", o_wiki_title="United States", possible_answers='["US"]',
                 o_aliases=['America'])
        self.assertEqual(refs(q), ['USA','United States','US','America'])
        self.assertEqual(refs(dict(gold_ans="Mars")), ["Mars"])

    def test_evidence_by_dataset(self):
        q = dict(supporting_facts=[['A', 0], ['A', 1]], context=[['A',['x','y']],['B',['z']]])
        self.assertEqual(gold(q, 'hotpotqa'), {'A\nxy'})
        self.assertEqual(gold(q, '2wikimultihopqa'), {'A\nx y'})
        self.assertEqual(gold(dict(contexts=[dict(title='A',text='x',is_supporting=False)]), 'nq_rear'), set())
        self.assertEqual(gold(dict(document='book'), 'narrativeqa_dev_10_doc'), set())

    def test_links_exclude_common_words(self):
        links, _, rarity, freq = proxy(['Entry\nHe went to New York.', 'City\nNew York is large.'])
        self.assertEqual(links[0] & links[1], {'new york'})
        self.assertEqual(freq['new york'], 2)
        self.assertEqual(rarity['new york'], 0)
        self.assertNotIn('he',links[0])

    def test_first_hop_dedup(self):
        q = dict(paragraphs=[dict(idx=3,title="P",paragraph_text="x")],
                 question_decomposition=[dict(question="start",paragraph_support_idx=3),
                                         dict(question="next #1",paragraph_support_idx=7)])
        self.assertEqual(single_hop([q,q]), {'start':'P\nx'})

    def test_paired_changes(self):
        row = paired(np.array([0.,1.,0.,0.]),np.array([1.,0.,1.,0.]))
        self.assertEqual((row['wins'],row['losses'],row['delta']),(2,1,.25))
        self.assertLessEqual(row['low'],row['delta'])
        self.assertGreaterEqual(row['high'],row['delta'])
