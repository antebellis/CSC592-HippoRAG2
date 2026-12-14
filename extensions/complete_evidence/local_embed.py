"""Create paired BGE passage and query embeddings for the local control."""
import hashlib
import sys
from evaluate import ROOT, read

OUT = ROOT / ".unity/local"
DATA = ROOT / "reproduce/dataset"
PREFIX = "Represent this sentence for searching relevant passages: "


def inputs():
    passages = [d["title"] + "\n" + d["text"] for d in read(DATA / "musique_corpus.json")]
    queries = [q["question"] for q in read(DATA / "musique.json")]
    return passages, queries


def fingerprint(texts):
    return hashlib.sha256("\0".join(texts).encode()).hexdigest()


def encode(passages, queries, target, gpu=False):
    sys.path.insert(0, str(OUT / "encoder"))
    import numpy as np
    if gpu:
        import torch  # Load CUDA and cuDNN before ONNX Runtime on Windows.
        if not torch.cuda.is_available():
            raise RuntimeError("No GPU detected")
        sys.path.insert(0, str(OUT / "cross/gpu"))
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    config = ort.SessionOptions()
    config.intra_op_num_threads = 6
    providers = [("CUDAExecutionProvider", {"use_tf32": 0})] if gpu else ["CPUExecutionProvider"]
    model = ort.InferenceSession(str(OUT / "model.onnx"), config, providers=providers)
    if gpu and model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA unavailable")
    print([x.name for x in model.get_inputs()], [x.name for x in model.get_outputs()], flush=True)

    texts = passages + [PREFIX + q for q in queries]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(order), 384), dtype=np.float32)
    for start in range(0, len(order), 32):
        ids = order[start:start+32]
        batch = tokenizer.encode_batch([texts[i] for i in ids])
        x = np.asarray([b.ids for b in batch], dtype=np.int64)
        feed = dict(input_ids=x, attention_mask=np.asarray([b.attention_mask for b in batch], dtype=np.int64),
                    token_type_ids=np.zeros_like(x))
        hidden = model.run(None, {a.name: feed[a.name] for a in model.get_inputs()})[0]
        cls = hidden[:, 0, :] if hidden.ndim == 3 else hidden
        vectors[ids] = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        if start % 1024 == 0:
            print(start, len(texts), flush=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding")
    np.savez(target, vectors=vectors, signature=fingerprint(passages + queries))


if __name__ == "__main__":
    encode(*inputs(), OUT / "bge.npz")
