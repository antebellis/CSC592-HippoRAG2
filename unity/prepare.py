"""Prepare an isolated source tree from the last main commit before arXiv v2."""
import ast
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

REV = "5c28f9220946199358fc0bd61142b48b2da2025c"
LLM = "meta-llama/Llama-3.3-70B-Instruct"
CACHE = f"openie_results_ner_{LLM.replace('/', '_')}.json"
ROOT = Path(__file__).resolve().parents[1]


def prepare(dest):
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"Use an empty destination: {dest}")
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", REV, "src", "main.py", "main_dpr.py",
         "reproduce/dataset", "outputs/musique/" + CACHE, "LICENSE"], cwd=ROOT)
    with ZipFile(io.BytesIO(archive)) as z:
        z.extractall(dest)

    # Keep unused GPU backends out of the embedding environment.
    for file in (dest / "src/hipporag").rglob("*.py"):
        code = file.read_text(encoding="utf8")
        if file.name == "StandardRAG.py":
            code = code.replace("        import ipdb;\n        ipdb.set_trace()\n",
                                '        self.prompt_template_manager = PromptTemplateManager('
                                'role_mapping={"system": "system", "user": "user", "assistant": "assistant"})\n')
        code = code.replace("from .information_extraction.openie_vllm_offline import VLLMOfflineOpenIE\n", "")
        code = code.replace("self.openie = VLLMOfflineOpenIE(",
                            "from .information_extraction.openie_vllm_offline import VLLMOfflineOpenIE\n            self.openie = VLLMOfflineOpenIE(")
        code = code.replace("from .GritLM import GritLMEmbeddingModel\n", "")
        code = code.replace("return GritLMEmbeddingModel",
                            "from .GritLM import GritLMEmbeddingModel\n        return GritLMEmbeddingModel")
        code = code.replace('"num_workers": 32', '"num_workers": 2')
        tree = ast.parse(code)
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == "eval" for n in ast.walk(tree)):
            import re
            code = "import ast\n" + re.sub(r"(?<![.\w])eval\(", "ast.literal_eval(", code)
        compile(code, str(file), "exec")
        file.write_text(code, encoding="utf8", newline="\n")
    print("Paper-era source", REV)
    check(dest)


def check(dest):
    data = dest / "reproduce/dataset"
    def read(file):
        return json.loads(file.read_text(encoding="utf8"))

    for name, count in [("2wikimultihopqa", 6119), ("hotpotqa", 9811), ("musique", 11656)]:
        queries = read(data / f"{name}.json")
        corpus = read(data / f"{name}_corpus.json")
        if len(queries) != 1000 or len(corpus) != count:
            raise ValueError(f"Unexpected sample size for {name}")
        print(name, len(queries), "questions,", count, "passages")
    docs = read(dest / "outputs/musique" / CACHE)["docs"]
    passages = {p["title"] + "\n" + p["text"] for p in corpus}
    if len(docs) != len(passages) or passages != {d["passage"] for d in docs}:
        raise ValueError("MuSiQue OpenIE cache mismatch")
    print("MuSiQue OpenIE coverage verified")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
