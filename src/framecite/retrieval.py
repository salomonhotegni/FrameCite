import re
import threading
import uuid

from rank_bm25 import BM25Okapi


def words(text):
    return re.findall(r"\w+", text.lower())


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


class Retriever:
    def __init__(self, settings, store, encoder=None, client=None):
        from qdrant_client import QdrantClient

        self.settings, self.store = settings, store
        self.encoder = encoder
        self.client = client or QdrantClient(path=str(settings.data_dir / "index"))
        self.lock = threading.RLock()

    def encode(self, texts, query=False):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(
                self.settings.embedding_model,
                revision=self.settings.embedding_revision,
                device="cpu",
                trust_remote_code=False,
            )
        if query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        return self.encoder.encode(texts, normalize_embeddings=True).tolist()

    def index(self, segments):
        from qdrant_client import models

        with self.lock:
            for mode in ("transcript", "multimodal"):
                vectors = self.encode(
                    [s.text + ("\n" + s.visual if mode == "multimodal" else "") for s in segments]
                )
                if not self.client.collection_exists(mode):
                    self.client.create_collection(
                        mode,
                        vectors_config=models.VectorParams(
                            size=len(vectors[0]), distance=models.Distance.COSINE
                        ),
                    )
                self.client.upsert(
                    mode,
                    points=[
                        models.PointStruct(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, s.id)),
                            vector=v,
                            payload={"segment_id": s.id, "video_id": s.video_id},
                        )
                        for s, v in zip(segments, vectors)
                    ],
                    wait=True,
                )

    def search(self, query, video_ids, mode="multimodal"):
        from qdrant_client import models

        with self.lock:
            segments = self.store.segments(video_ids)
            if not segments:
                return []
            texts = [s.text + ("\n" + s.visual if mode == "multimodal" else "") for s in segments]
            scores = BM25Okapi([words(t) or ["__empty__"] for t in texts]).get_scores(words(query))
            lexical = [
                segments[i].id for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:20]
            ]
            dense = self.client.query_points(
                mode,
                query=self.encode([query], query=True)[0],
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="video_id", match=models.MatchAny(any=video_ids))
                    ]
                ),
                limit=20,
            ).points
            ranking = rrf([lexical, [p.payload["segment_id"] for p in dense]])
            by_id = {s.id: s for s in segments}
            return [by_id[sid] for sid in ranking[:5] if sid in by_id]

    def clear(self):
        with self.lock:
            for name in ("transcript", "multimodal"):
                if self.client.collection_exists(name):
                    self.client.delete_collection(name)
