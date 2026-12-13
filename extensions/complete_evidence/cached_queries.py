"""Encode both MuSiQue query types before vLLM occupies the two GPUs."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import numpy as np

REV = "3fa59658547db50a1e8e3346cf057fd0c77ed6ef"
MODEL = "nvidia/NV-Embed-v2"


def encode(encoder, questions, prompts, path):
    if encoder.embedding_model.config._commit_hash != REV:
        raise ValueError("NV-Embed revision mismatch")
    arrays = [encoder.batch_encode(questions, instruction=p, norm=True) for p in prompts]
    for a in arrays:
        if a.shape != (len(questions), 4096) or not np.isfinite(a).all():
            raise ValueError("Invalid query embeddings")
    np.savez(path, questions=questions, prompts=prompts, vectors=np.stack(arrays), revision=REV)


class CachedEncoder:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if data["revision"].item() != REV:
                raise ValueError("NV-Embed revision mismatch")
            self.questions = data["questions"].tolist()
            self.prompts = data["prompts"].tolist()
            self.vectors = data["vectors"]
        self.embedding_model = SimpleNamespace(config=SimpleNamespace(_commit_hash=REV))

    def batch_encode(self, texts, *, instruction, norm):
        if not norm or list(texts) != self.questions:
            raise ValueError("Unexpected embedding request or question order")
        return self.vectors[self.prompts.index(instruction)]


def main():
    sys.path.insert(0, str(Path.cwd()))
    from src.hipporag.embedding_model.NVEmbedV2 import NVEmbedV2EmbeddingModel
    from src.hipporag.prompts.linking import get_query_instruction
    from src.hipporag.utils.config_utils import BaseConfig

    action, path, driver = sys.argv[1:]
    if action == "encode":
        questions = [q["question"] for q in json.loads(Path("reproduce/dataset/musique.json").read_text())]
        if len(questions) != 1000:
            raise ValueError("Expected 1000 questions")
        prompts = [get_query_instruction("query_to_" + kind) for kind in ("passage", "fact")]
        config = BaseConfig(dataset="musique", embedding_model_name=MODEL, embedding_batch_size=8)
        encoder = NVEmbedV2EmbeddingModel(config, embedding_model_name=MODEL)
        encode(encoder, questions, prompts, path)
        print("Cached both query matrices", flush=True)
        return
    if action not in {"dense", "musique"}:
        raise ValueError(action)

    from unittest.mock import patch
    from importlib import import_module
    name = "StandardRAG" if action == "dense" else "HippoRAG"
    module = import_module("src.hipporag." + name)

    def factory(embedding_model_name):
        if embedding_model_name != MODEL:
            raise ValueError(embedding_model_name)
        return lambda **kwargs: CachedEncoder(path)

    sys.argv = [driver, action]
    with patch.object(module, "_get_embedding_model_class", factory):
        runpy.run_path(driver, run_name="__main__")


if __name__ == "__main__":
    main()
