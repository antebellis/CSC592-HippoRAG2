import unittest
from evaluate import compare, coverage, qa_scores, roles, score, summarize


def question():
    return dict(id="case", question="Who?", answer="Ada", answer_aliases=["Ada Lovelace"],
                paragraphs=[dict(idx=i, title=t, paragraph_text="body", is_supporting=True)
                            for i, t in enumerate("ABC")],
                question_decomposition=[dict(question=q, paragraph_support_idx=i)
                                        for i, q in enumerate(["Start", "Via #1", "End #2"])])


def docs(order):
    return [t + "\nbody" for t in order]


class EvidenceTests(unittest.TestCase):
    def test_rank_and_partial(self):
        r = coverage(question(), docs("CDEFA"))
        self.assertEqual(r["ranks"], "5 0 1")
        self.assertEqual(r["recall5"], 2/3)
        self.assertEqual(r["complete5"], 0)
        self.assertEqual(r["intermediate_hits"], 0)

    def test_branching(self):
        steps = [dict(question=q) for q in ["A", "B", "#1 and #2", "#3"]]
        self.assertEqual(roles(steps), ["initial", "initial", "intermediate", "terminal"])
        with self.assertRaises(ValueError):
            roles([dict(question="#1")])

    def test_invalid_passages(self):
        for order in ["ABC", "ABCAA"]:
            with self.assertRaises(ValueError):
                coverage(question(), docs(order))
        q = question()
        q["question_decomposition"][0]["paragraph_support_idx"] = 2
        with self.assertRaises(ValueError):
            coverage(q, docs("ABCDE"))

    def test_qa(self):
        self.assertEqual(qa_scores("The ADA!", ["Ada Lovelace", "Ada"]), (1, 1))
        self.assertEqual(qa_scores("Ada", ["Ada Lovelace"]), (0, 2/3))
        self.assertEqual(qa_scores("", ["Ada"]), (0, 0))

    def test_check_upstream_metrics_and_order(self):
        prediction = dict(question="Who?", gold_answers=["Ada", "Ada Lovelace"],
                          top5=docs("ABCDE"), answer="Ada")
        run = dict(stage="musique", dataset="musique", questions=1, predictions=[prediction],
                   retrieval={"Recall@5": 1}, qa={"ExactMatch": 1, "F1": 1})
        self.assertEqual(score([question()], run)[0]["complete5"], 1)
        run["qa"]["F1"] = 0
        with self.assertRaisesRegex(ValueError, "upstream f1"):
            score([question()], run)
        prediction["question"] = "Wrong"
        with self.assertRaisesRegex(ValueError, "order"):
            score([question()], run)

    def test_qa_groups_and_pairing(self):
        a = dict(coverage(question(), docs("DEFGH")), em=0, f1=0)
        b = dict(coverage(question(), docs("ABCDE")), em=1, f1=1)
        summary = next(summarize([a, b]))
        self.assertEqual((summary["complete_f1"], summary["incomplete_f1"]), (1, 0))
        paired = list(compare([a], [b], draws=40))
        self.assertTrue(all(r["lower95"] == r["upper95"] == r["difference"] == 1
                            for r in paired))
        with self.assertRaises(ValueError):
            list(compare([a], [dict(b, id="other")]))


if __name__ == "__main__":
    unittest.main()
