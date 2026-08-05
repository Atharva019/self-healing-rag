from pathlib import Path
from typing import Any


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(texts, normalize_embeddings=True).tolist()


class VectorStore:
    collection_name = "documents"

    def __init__(self, path: Path, embedder: Embedder):
        import chromadb
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(self.collection_name)
        self.embedder = embedder

    def add(self, chunks: list[str], document_id: str, filename: str) -> None:
        ids = [f"{document_id}:{i}" for i in range(len(chunks))]
        self.collection.add(ids=ids, documents=chunks, embeddings=self.embedder.encode(chunks),
                            metadatas=[{"document_id": document_id, "filename": filename, "chunk_index": i} for i in range(len(chunks))])

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if self.collection.count() == 0:
            return []
        result = self.collection.query(query_embeddings=self.embedder.encode([query]), n_results=min(top_k, self.collection.count()))
        return [{"text": text, "metadata": metadata, "distance": distance}
                for text, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])]

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})
