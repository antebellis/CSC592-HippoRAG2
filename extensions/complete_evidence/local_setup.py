"""Fetch and verify the Windows CUDA reader and CPU encoder under .unity/local."""
from hashlib import file_digest
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile
from local_embed import OUT

BGE = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/"
LLAMA = "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/"
BIN = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/"
FILES = [
    ("tokenizer.json", BGE + "tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    ("model.onnx", BGE + "onnx/model.onnx", "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"),
    ("llama-q5.gguf", LLAMA + "Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf",
     "14e10feba0c82a55da198dcd69d137206ad22d116a809926d27fa5f2398c69c7"),
    ("llama-b13171-bin-win-cuda-12.4-x64.zip", BIN + "llama-b13171-bin-win-cuda-12.4-x64.zip",
     "eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b"),
    ("cudart-llama-bin-win-cuda-12.4-x64.zip", BIN + "cudart-llama-bin-win-cuda-12.4-x64.zip",
     "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
]


def fetch(name, url, expected):
    target = OUT / name
    source = target if target.exists() else target.with_suffix(".part")
    if source != target:
        with urlopen(url, timeout=180) as response, source.open("wb") as f:
            copyfileobj(response, f, 1024**2)
    with source.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {source}")
    if source != target:
        source.replace(target)
    print("Verified", name, flush=True)
    return target


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for entry in FILES:
        path = fetch(*entry)
        if path.suffix == ".zip":
            with ZipFile(path) as archive:
                archive.extractall(OUT / "runtime")
