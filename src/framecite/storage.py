import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from .schema import FrameCiteError, Segment


class Store:
    def __init__(self, settings):
        self.settings = settings
        settings.prepare()
        self.path = settings.data_dir / "state.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY, title TEXT, state TEXT, progress REAL DEFAULT 0,
                    error TEXT, duration REAL, origin TEXT, created REAL);
                CREATE TABLE IF NOT EXISTS segments (
                    id TEXT PRIMARY KEY, video_id TEXT, body TEXT);
                CREATE TABLE IF NOT EXISTS charges (
                    id TEXT PRIMARY KEY, trace_id TEXT, reserved REAL, actual REAL,
                    state TEXT, created REAL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create_video(self, title, origin="upload"):
        vid = uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO videos VALUES (?,?,'queued',0,NULL,NULL,?,?)",
                (vid, title[:200], origin, time.time()),
            )
        (self.settings.data_dir / "videos" / vid).mkdir()
        return vid

    def update_video(self, vid, **values):
        if not values or not set(values) <= {"title", "state", "progress", "error", "duration"}:
            raise ValueError("Invalid video update")
        with self.connect() as db:
            db.execute(
                "UPDATE videos SET " + ",".join(f"{k}=?" for k in values) + " WHERE id=?",
                [*values.values(), vid],
            )

    def video(self, vid):
        with self.connect() as db:
            row = db.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
        if not row:
            raise FrameCiteError("not_found", "Video not found", 404)
        return dict(row)

    def videos(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM videos ORDER BY created DESC")]

    def put_segment(self, segment):
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO segments VALUES (?,?,?)",
                (segment.id, segment.video_id, segment.model_dump_json()),
            )

    def clear_videos(self):
        with self.connect() as db:
            db.execute("DELETE FROM segments")
            db.execute("DELETE FROM videos")

    def segments(self, video_ids):
        if not video_ids:
            return []
        with self.connect() as db:
            rows = db.execute(
                "SELECT body FROM segments WHERE video_id IN ("
                + ",".join("?" for _ in video_ids)
                + ") ORDER BY id",
                video_ids,
            )
            return [Segment.model_validate_json(r[0]) for r in rows]

    def segment(self, sid):
        with self.connect() as db:
            row = db.execute("SELECT body FROM segments WHERE id=?", (sid,)).fetchone()
        if not row:
            raise FrameCiteError("not_found", "Segment not found", 404)
        return Segment.model_validate_json(row[0])

    def reserve(self, trace_id, amount):
        if amount <= 0:
            raise ValueError("Reservation must be positive")
        rid = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            spent = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM charges"
            ).fetchone()[0]
            if spent + amount > self.settings.budget_eur:
                raise FrameCiteError("budget_exhausted", "Inference budget exhausted", 402)
            db.execute(
                "INSERT INTO charges VALUES (?,?,?,NULL,'reserved',?)",
                (rid, trace_id, amount, time.time()),
            )
        return rid

    def settle(self, rid, amount):
        with self.connect() as db:
            row = db.execute("SELECT reserved FROM charges WHERE id=?", (rid,)).fetchone()
            if not row or amount < 0:
                raise ValueError("Invalid settlement")
            db.execute("UPDATE charges SET actual=?, state='settled' WHERE id=?", (amount, rid))

    def budget(self):
        with self.connect() as db:
            amount = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM charges"
            ).fetchone()[0]
        return {
            "committed_eur": amount,
            "limit_eur": self.settings.budget_eur,
            "remaining_eur": max(0, self.settings.budget_eur - amount),
        }


class Trace:
    def __init__(self, settings, kind="ask"):
        self.id = uuid.uuid4().hex
        self.path = settings.data_dir / "traces" / (self.id + ".jsonl")
        self.started = time.monotonic()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0
        self.write(
            "start",
            kind=kind,
            provider=settings.provider,
            model=settings.model,
            local_inference={
                "device": settings.device,
                "embedding_device": settings.embedding_device,
                "whisper_device": settings.whisper_device,
                "device_index": settings.device_index,
                "embedding_precision": settings.embedding_precision,
                "embedding_batch_size": settings.embedding_batch_size,
                "whisper_compute_type": settings.whisper_compute_type,
            },
            pricing={
                "input_usd_per_million": settings.input_usd_per_million,
                "output_usd_per_million": settings.output_usd_per_million,
                "eur_per_usd": settings.eur_per_usd,
                "margin": settings.cost_margin,
            },
        )

    def write(self, event, **values):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"event": event, "elapsed": time.monotonic() - self.started, **values},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def usage(self):
        return {
            "model_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_eur": self.cost,
            "latency_seconds": time.monotonic() - self.started,
        }
