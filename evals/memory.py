"""Compare resident memory after 70 warm searches on Linux, excluding embedding inference."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

from app.ingestion.chunking import recursive_chunks
from app.storage.vector import VectorStore


def measure(name, path):
    import json

    queries, vectors = json.loads(path.read_text())

    class Precomputed:
        def encode(self, texts):
            return [vectors[t] for t in texts]

        def query(self, text):
            return vectors[text]

    with tempfile.TemporaryDirectory() as tmp:
        if name == "chroma":
            index = VectorStore(Path(tmp), Precomputed())
        else:
            from app.storage.qdrant import QdrantStore
            index = QdrantStore(os.environ["EVAL_QDRANT_URL"], Precomputed(), "eval_" + uuid4().hex)
        try:
            index.add(chunks, "policy", "policy.md", "eval")
            for query in queries:
                assert index.search(query, 5, "eval", ["policy"])
            rss = next(line for line in Path("/proc/self/status").read_text().splitlines()
                       if line.startswith("VmRSS:"))
            print(f"{name} client {int(rss.split()[1])/1024:.1f} MiB", flush=True)
        finally:
            if name == "qdrant":
                index.client.delete_collection(index.name)
                index.client.close()


if __name__ == "__main__":
    here = Path(__file__).parent
    chunks = recursive_chunks((here / "policy.md").read_text())
    if len(sys.argv) == 3:
        measure(sys.argv[1], Path(sys.argv[2]))
    else:
        import json
        from app.config import Settings
        from app.storage.vector import Embedder

        with (here / "questions.csv").open() as f:
            queries = [row["question"] for row in csv.DictReader(f)]
        texts = queries + [c.text for c in chunks] + ["dimension"]
        vectors = Embedder(Settings(_env_file=None).embedding_model).encode(texts)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors.json"
            path.write_text(json.dumps([queries, dict(zip(texts, vectors))]))
            for backend in ("chroma", "qdrant"):
                subprocess.run([sys.executable, "-m", "evals.memory", backend, path], check=True)
