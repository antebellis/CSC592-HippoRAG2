"""Optional Unity wrapper for the cached MuSiQue stage. Saves actual ranked candidates."""
import hashlib
import json
import math
from pathlib import Path
import sys


def digest(passage):
    return hashlib.sha256(passage.encode("utf8")).hexdigest()


def pack(solution):
    keys = [digest(p) for p in solution.docs[:30]]
    scores = [float(v) for v in solution.doc_scores[:30]]
    if len(set(keys)) != 30 or len(scores) != 30 or not all(map(math.isfinite, scores)):
        raise ValueError("Expected 30 distinct passages and finite retrieval scores")
    if scores != sorted(scores, reverse=True):
        raise ValueError("Unsorted retrieval scores")
    return dict(question=solution.question, keys=keys, scores=scores)


def main():
    from unittest.mock import patch
    import cached_queries
    sys.path.insert(0, str(Path.cwd()))
    from src.hipporag.HippoRAG import HippoRAG
    if len(sys.argv) != 5 or sys.argv[1] != "musique":
        raise SystemExit("hipporag_export.py musique CACHE DRIVER OUTPUT")
    out = Path(sys.argv.pop())
    original = HippoRAG.retrieve

    def capture(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        solutions = result[0] if isinstance(result, tuple) else result
        if len(solutions) != 1000:
            raise ValueError("Expected the full MuSiQue set")
        with out.open("x", encoding="utf8") as f:
            json.dump([pack(s) for s in solutions], f)
        return result

    with patch.object(HippoRAG, "retrieve", capture):
        cached_queries.main()


if __name__ == "__main__":
    main()
