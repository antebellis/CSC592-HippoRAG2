import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from unity_job import render, submit

try:
    import numpy as np
    from cached_queries import CachedEncoder, encode, REV
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    np = None


class ReducedJobTests(unittest.TestCase):
    def test_request(self):
        script = render()
        self.assertIn("--gpus=2", script)
        self.assertNotIn("gpu[2]", script)
        self.assertIn("--tensor-parallel-size 2", script)
        self.assertLess(script.index('encode "$cache"'), script.index("vllm.entrypoints"))
        self.assertIn('export CUDA_VISIBLE_DEVICES=""', script)
        self.assertIn('musique "$cache"', script)

    @patch("unity_job.run")
    def test_active_job_is_untouched(self, run):
        run.side_effect = [SimpleNamespace(stdout="bf8b236"), SimpleNamespace(stdout="RUNNING hippo-qa")]
        with self.assertRaises(SystemExit):
            submit(3113961)
        self.assertEqual(run.call_count, 2)

    @unittest.skipIf(np is None, "NumPy required for embedding cache")
    def test_preserve_order_and_dtype(self):
        questions = ["same", "other", "same"]
        prompts = ["passage", "fact"]
        vectors = np.arange(2 * 3 * 4096, dtype=np.float32).reshape(2, 3, 4096)
        encoder = SimpleNamespace(
            embedding_model=SimpleNamespace(config=SimpleNamespace(_commit_hash=REV)),
            batch_encode=lambda texts, instruction, norm: vectors[prompts.index(instruction)])
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "q.npz"
            encode(encoder, questions, prompts, cache)
            cached = CachedEncoder(cache)
            for i, instruction in enumerate(prompts):
                actual = cached.batch_encode(questions, instruction=instruction, norm=True)
                self.assertEqual(actual.dtype, vectors.dtype)
                np.testing.assert_array_equal(actual, vectors[i])
            with self.assertRaises(ValueError):
                cached.batch_encode(sorted(questions), instruction="fact", norm=True)
            with self.assertRaises(ValueError):
                cached.batch_encode(questions, instruction="wrong", norm=True)
