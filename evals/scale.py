"""Source-disambiguation stress test: many similar fictional policy documents."""
import argparse
import csv
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from app.config import Settings
from app.ingestion.chunking import recursive_chunks
from app.storage.qdrant import QdrantStore
from app.storage.vector import Embedder, Retriever, VectorStore, load_ranker
from evals.run import DOC, HERE, USER, benchmark, windows, write


def run(url, out):
    settings = Settings(_env_file=None)
    embedder = Embedder(settings.embedding_model)
    ranker = load_ranker(settings.reranker_model)
    policy = (HERE / "policy.md").read_text(encoding="utf8")
    copies = {"Nexora Cloud": DOC, "Aster Cloud": "aster", "Vela Cloud": "vela",
              "Nimbus Cloud": "nimbus", "Pine Cloud": "pine", "Orion Cloud": "orion",
              "Raven Cloud": "raven", "Solace Cloud": "solace", "Cobalt Cloud": "cobalt"}

    def documents(chunker):
        for i, (brand, doc) in enumerate(copies.items()):
            text = policy.replace("Nexora Cloud", brand).replace("nexora.example", doc + ".example" if doc != DOC else "nexora.example")
            if doc != DOC:
                text = text.replace("₹499", f"₹{499 + i * 50}").replace("₹99 per seat", f"₹{99 + i * 5} per seat")
            chunks = [replace(chunk, text=f"Company: {brand}\n{chunk.text}") for chunk in chunker(text)]
            yield doc, chunks

    with tempfile.TemporaryDirectory() as temp:
        original = VectorStore(Path(temp) / "original", embedder)
        dense = VectorStore(Path(temp) / "dense", embedder)
        hybrid = QdrantStore(url, embedder, "scale_" + uuid4().hex)
        try:
            for doc, chunks in documents(lambda text: windows(text, 500, 50)):
                original.add(chunks, doc, f"{doc}.md", USER)
            count = 0
            for doc, chunks in documents(recursive_chunks):
                dense.add(chunks, doc, f"{doc}.md", USER)
                hybrid.add(chunks, doc, f"{doc}.md", USER)
                count += len(chunks)
            print(f"Indexed {count} structured chunks in {len(copies)} synthetic policies", flush=True)
            with (HERE / "questions.csv").open() as stream:
                cases = [{**case, "question": "Nexora Cloud policy: " + case["question"]}
                         for case in csv.DictReader(stream)]
            for case in cases:
                embedder.query(case["question"])
            ids = list(copies.values())
            searches = {
                "original": Retriever(original, USER, ids).search,
                "chroma": Retriever(dense, USER, ids).search,
                "qdrant-dense": lambda text, k: hybrid.search(text, k, USER, ids, hybrid=False),
                "hybrid": Retriever(hybrid, USER, ids).search,
                "full": Retriever(hybrid, USER, ids, ranker).search,
            }
            out.mkdir(parents=True, exist_ok=True)
            write(out / "stress-retrieval.csv", benchmark(cases, searches))
        finally:
            hybrid.client.delete_collection(hybrid.name)
            hybrid.client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=os.getenv("EVAL_QDRANT_URL"))
    parser.add_argument("--out", default=Path("data/stress"), type=Path)
    args = parser.parse_args()
    run(args.url, args.out)
