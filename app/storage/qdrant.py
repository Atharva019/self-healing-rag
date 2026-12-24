import re
from collections import Counter
from uuid import NAMESPACE_URL, uuid5
from zlib import crc32

from qdrant_client import QdrantClient, models as m

from .vector import metadata


def sparse(text, query=False):
    # Qdrant supplies corpus IDF. Use a fixed reference length for incremental BM25 writes.
    terms = re.findall(r"\d+(?:[.,]\d+)*%?|[^\W\d_]+(?:-\d+)?", text.lower())
    counts = Counter(crc32(t.encode()) for t in terms if len(t) > 1 or t.isdigit())
    norm = 1.2 * (0.25 + 0.75 * len(terms) / 150)
    return m.SparseVector(indices=list(counts), values=[
        1.0 if query else 2.2 * n / (n + norm) for n in counts.values()])


class QdrantStore:
    def __init__(self, url, embedder, collection="documents"):
        self.client = QdrantClient(url=url, timeout=30) if url else QdrantClient(":memory:")
        self.name, self.embedder = collection, embedder
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection, vectors_config={"dense": m.VectorParams(
                    size=len(embedder.query("dimension")), distance=m.Distance.COSINE)},
                sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)})
            if url:
                for key in ("user_id", "document_id"):
                    self.client.create_payload_index(collection, key, m.PayloadSchemaType.KEYWORD)

    def add(self, chunks, document_id, filename, user_id):
        vectors = self.embedder.encode([c.text for c in chunks])
        self.client.upsert(self.name, points=[m.PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"{document_id}:{c.index}")),
            payload={"text": c.text, **metadata(c, document_id, filename, user_id)},
            vector={"dense": vector, "bm25": sparse(c.text)})
            for c, vector in zip(chunks, vectors, strict=True)], wait=True)

    @staticmethod
    def where(user_id, document_ids):
        return m.Filter(must=[
            m.FieldCondition(key="user_id", match=m.MatchValue(value=user_id)),
            m.FieldCondition(key="document_id", match=m.MatchAny(any=document_ids))])

    def search(self, query, top_k, user_id, document_ids, hybrid=True):
        if not document_ids:
            return []
        scope = self.where(user_id, document_ids)
        dense = self.embedder.query(query)
        params = dict(query=dense, using="dense")
        terms = sparse(query, query=True)
        if hybrid and terms.indices:
            params = dict(prefetch=[
                m.Prefetch(query=vector, using=name, filter=scope, limit=max(20, top_k))
                for name, vector in (("dense", dense), ("bm25", terms))],
                query=m.FusionQuery(fusion=m.Fusion.RRF))
        points = self.client.query_points(self.name, **params, query_filter=scope,
                                          limit=top_k, with_payload=True).points
        return [{"text": p.payload.pop("text"), "metadata": p.payload,
                 "score": p.score} for p in points]

    def delete_document(self, document_id, user_id):
        self.client.delete(self.name, points_selector=self.where(user_id, [document_id]), wait=True)
