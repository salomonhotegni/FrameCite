import re
import threading
import uuid

from rank_bm25 import BM25Okapi

from .hardware import LocalRuntime


def words(text):
    return re.findall(r"\w+", text.lower())


COMMON = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how in into is it "
    "its of on or should than that the their them then there these they this those to was were what "
    "when where which who why will with would".split()
)


def terms(text):
    """Words that can tell sections apart: no common ones, and plurals match their singular."""
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words(text)
        if w not in COMMON
    ]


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
        self.runtime = LocalRuntime(settings, "embedding")
        self._encoder_plan = None
        self.client = client or QdrantClient(path=str(settings.data_dir / "index"))
        self.lock = threading.RLock()

    def encode(self, texts, query=False):
        if query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        if self.encoder is not None and self._encoder_plan is None:
            return self.encoder.encode(texts, normalize_embeddings=True).tolist()

        def encode_on(plan):
            if self.encoder is None or self._encoder_plan != plan:
                import gc

                import torch
                from sentence_transformers import SentenceTransformer

                self.encoder = None
                gc.collect()
                if self._encoder_plan and self._encoder_plan.device == "cuda":
                    torch.cuda.empty_cache()
                self._encoder_plan = plan
                self.encoder = SentenceTransformer(
                    self.settings.embedding_model,
                    revision=self.settings.embedding_revision,
                    device=f"cuda:{plan.device_index}" if plan.device == "cuda" else "cpu",
                    trust_remote_code=False,
                    model_kwargs={"torch_dtype": getattr(torch, plan.precision)},
                )
            return self.encoder.encode(
                texts, normalize_embeddings=True, batch_size=self.settings.embedding_batch_size
            ).tolist()

        return self.runtime.run(encode_on)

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

    def search(self, query, video_ids, mode="multimodal", limit=12):
        from qdrant_client import models

        with self.lock:
            segments = self.store.segments(video_ids)
            if not segments:
                return []
            texts = [s.text + ("\n" + s.visual if mode == "multimodal" else "") for s in segments]
            corpus = [terms(t) or ["__empty__"] for t in texts]
            wanted = terms(query)
            scores = BM25Okapi(corpus).get_scores(wanted)
            # Only segments sharing a query word may earn lexical rank. Otherwise ties at zero
            # would hand the start of the video as much weight as the best semantic matches.
            matching = [i for i, tokens in enumerate(corpus) if not set(wanted).isdisjoint(tokens)]
            lexical = [segments[i].id for i in sorted(matching, key=lambda i: -scores[i])[:20]]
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
            return [by_id[sid] for sid in ranking if sid in by_id][:limit]

    def remove(self, video_id):
        from qdrant_client import models

        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id))
                ]
            )
        )
        with self.lock:
            for name in ("transcript", "multimodal"):
                if self.client.collection_exists(name):
                    self.client.delete(name, points_selector=selector, wait=True)

    def clear(self):
        with self.lock:
            for name in ("transcript", "multimodal"):
                if self.client.collection_exists(name):
                    self.client.delete_collection(name)
