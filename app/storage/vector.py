from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.ingestion.chunking import TextChunk


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    @lru_cache(maxsize=256)
    def query(self, text: str):
        return self.encode([text])[0]


def metadata(chunk: TextChunk, document_id: str, filename: str, user_id: str):
    fields = asdict(chunk)
    fields.pop("text")
    return dict(document_id=document_id, filename=filename, user_id=user_id,
                chunk_index=fields.pop("index"), **fields)


class Index(Protocol):
    def add(self, chunks: list[TextChunk], document_id: str, filename: str, user_id: str) -> None: ...
    def search(self, query: str, top_k: int, user_id: str, document_ids: list[str]) -> list[dict]: ...
    def delete_document(self, document_id: str, user_id: str) -> None: ...


class VectorStore:
    def __init__(self, path: Path, embedder: Embedder):
        import chromadb
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection("documents")
        self.embedder = embedder

    def add(self, chunks, document_id, filename, user_id):
        texts = [c.text for c in chunks]
        self.collection.add(ids=[f"{document_id}:{c.index}" for c in chunks], documents=texts,
                            embeddings=self.embedder.encode(texts),
                            metadatas=[metadata(c, document_id, filename, user_id) for c in chunks])

    @staticmethod
    def where(user_id, document_ids):
        return {"$and": [{"user_id": user_id}, {"document_id": {"$in": document_ids}}]}

    def search(self, query, top_k, user_id, document_ids):
        if not document_ids:
            return []
        result = self.collection.query(query_embeddings=[self.embedder.query(query)],
                                       where=self.where(user_id, document_ids),
                                       n_results=min(top_k, self.collection.count()))
        return [{"text": text, "metadata": meta, "distance": distance}
                for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                                result["distances"][0])]

    def delete_document(self, document_id, user_id):
        self.collection.delete(where=self.where(user_id, [document_id]))


def load_ranker(name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device="cpu", max_length=512)


@dataclass
class Retriever:
    index: Index
    user_id: str
    document_ids: list[str]
    ranker: object = None

    def search(self, query, top_k):
        candidates = self.index.search(query, max(top_k, 20) if self.ranker else top_k,
                                       self.user_id, self.document_ids)
        if self.ranker and len(candidates) > 1:
            scores = self.ranker.predict([(query, c["text"]) for c in candidates],
                                         show_progress_bar=False)
            for chunk, score in zip(candidates, scores):
                chunk["relevance"] = float(score)
            candidates.sort(key=lambda c: c["relevance"], reverse=True)
        return candidates[:top_k]
