import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from connectivity import select, entities, walk
from local_embed import DATA
from local_qa import pilot, payload, read, ask, MODEL, hipporag_pools
from hipporag_export import pack
from local_report import transitions


class LocalTests(unittest.TestCase):
    @patch("connectivity.features")
    @patch("local_embed.inputs")
    def test_hipporag_candidate_roundtrip(self, inputs, features):
        corpus = [f"Title {i}" for i in range(32)]
        inputs.return_value = (corpus, ["Where?"])
        features.return_value = ([set()]*32, [set()]*32, {}, {})
        solution = SimpleNamespace(question="Where?", docs=corpus[::-1], doc_scores=list(range(32, 0, -1)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            path.write_text(json.dumps([pack(solution)]))
            arms = hipporag_pools(path, [dict(question="Where?")])
            self.assertEqual(arms["hipporag"], [solution.docs[:5]])
            self.assertEqual(arms["hipporag"], arms["hipporag_c"])
            with self.assertRaises(ValueError):
                hipporag_pools(path, [dict(question="Other")])
        solution.docs = solution.docs[:5]
        with self.assertRaises(ValueError):
            pack(solution)

    @patch("local_qa.urlopen")
    def test_empty_or_truncated_is_retained(self, request):
        for reason, content in [("stop", "Answer: "), ("length", "Answer: partial")]:
            response = dict(model=MODEL, usage=dict(completion_tokens=2),
                            choices=[dict(finish_reason=reason, message=dict(content=content))])
            request.return_value = BytesIO(json.dumps(response).encode())
            with TemporaryDirectory() as tmp:
                prediction = ask({"model": MODEL}, Path(tmp))
                self.assertEqual(prediction["answer"], "")
                self.assertEqual(prediction["finish"], reason)
                self.assertEqual(prediction, ask({"model": MODEL}, Path(tmp)))
        self.assertEqual(request.call_count, 2)

    def test_pilot_is_fixed_and_disjoint(self):
        questions = read(DATA / "musique.json")
        subset = pilot(questions)
        self.assertEqual(len(set(subset)), 100)
        self.assertEqual(subset, pilot(questions))
        hops = [len(questions[i]["question_decomposition"]) for i in subset]
        self.assertEqual([hops.count(n) for n in (2, 3, 4)], [52, 31, 17])

    def test_prompt_changes_only_context(self):
        left = payload("Who?", list("ABCDE"))
        right = payload("Who?", list("ABCDF"))
        self.assertIn("Who?", left["messages"][-1]["content"])
        self.assertEqual(left["messages"][-1]["content"].count("Wikipedia Title:"), 5)
        for body in (left, right):
            body["messages"].pop()
        self.assertEqual(left, right)

    def test_entities(self):
        sample = dict(extracted_entities=["New York"], extracted_triples=[["ALICE", "lives in", "New York!"]])
        self.assertEqual(entities(sample), {"alice", "new york"})

    def test_bridge_and_redundancy(self):
        links = [{"bridge"}, set(), {"bridge"}, set(), set(), set()]
        terms = [{"a"}, {"a"}, {"b"}, {"c"}, {"d"}, {"e"}]
        ranks = select("Who?", list(range(6)), [1, .88, .85, .8, .7, 0], links, terms, {"bridge": .9})
        self.assertEqual(ranks[:2], [0, 2])
        self.assertEqual(len(set(ranks)), 5)
        self.assertLess(ranks.index(3), ranks.index(1))

    def test_query_coverage_and_ties(self):
        links = [set(), {"alice"}, {"alice"}, set(), set()]
        ranks = select("Where was Alice?", list(range(5)), [1]*5, links,
                       [set()]*5, {"alice": 0})
        self.assertEqual(ranks, [1, 0, 2, 3, 4])

    def test_walk_conserves_mass_and_handles_isolation(self):
        try:
            import numpy as np
            scores = np.array(list(walk([{"a"}, {"a"}, set()], {"a": 2}, np.eye(3))))
        except ModuleNotFoundError as e:
            if e.name in {"numpy", "scipy"}:
                self.skipTest("Install local fallback dependencies")
            raise
        np.testing.assert_allclose(scores.sum(axis=1), 1)
        np.testing.assert_allclose(scores[2], [0, 0, 1])
        self.assertGreater(scores[0, 1], 0)
        self.assertGreater(scores[0, 0], scores[0, 1])

    def test_transitions_are_paired_by_id(self):
        a = dict(id="x", complete5=0, f1=0.5)
        b = dict(id="x", complete5=1, f1=1.0)
        event = next(transitions([a], [b]))
        self.assertEqual((event["complete_evidence"], event["higher"]), ("gained", 1))
        with self.assertRaises(ValueError):
            list(transitions([a], [dict(b, id="y")]))

    def test_relevance_only_reproduces_top_five(self):
        inputs = [set()] * 7
        ranks = select("Who?", list(range(7)), list(range(7, 0, -1)), inputs, inputs, {},
                       weights=(0, 0, 0))
        self.assertEqual(ranks, [0, 1, 2, 3, 4])
