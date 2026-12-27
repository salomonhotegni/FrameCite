import json
import shutil
import time
from types import SimpleNamespace

import pytest
from conftest import ScriptedProvider, call
from fastapi.testclient import TestClient
from pydantic import SecretStr

from framecite.agent import Agent
from framecite.api import create_app
from framecite.download import guarded_proxy
from framecite.evaluation import freeze
from framecite.ingestion import Ingestor
from framecite.provider import Claude
from framecite.review import CATEGORIES
from framecite.schema import AskRequest, FrameCiteError
from framecite.storage import Trace


def test_ingestion_from_subtitles_through_caption_and_index(settings, store, retriever, video):
    _, _, source = video
    vid = store.create_video("New upload")
    folder = settings.data_dir / "videos" / vid
    shutil.copyfile(source, folder / "source.mp4")
    (folder / "captions.vtt").write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:03.000\nAn array is shown.\n", encoding="utf-8"
    )
    (folder / "input.json").write_text(
        json.dumps({"file": "source.mp4", "subtitles": "captions.vtt"}), encoding="utf-8"
    )
    provider = ScriptedProvider([[{"type": "text", "text": "Colored test pattern."}]])
    ingestor = Ingestor(settings, store, retriever, provider)
    ingestor.process(vid, Trace(settings, "ingest"))
    assert store.video(vid)["state"] == "ready"
    segment = store.segments([vid])[0]
    assert segment.text == "An array is shown."
    assert len(segment.frame_times) == 4
    assert retriever.search("array", [vid])[0].id == segment.id
    manifest = json.loads((folder / "media.json").read_text())
    assert len(manifest["sha256"]) == 64
    ingestor.executor.shutdown()


def test_inspection_limit(settings, store, retriever, video):
    vid, segment, _ = video
    retriever.index([segment])
    steps = [call("search_segments", {"query": "array"})] + [
        call("inspect_segment", {"segment_id": segment.id})
    ] * 4
    with pytest.raises(FrameCiteError) as error:
        Agent(settings, store, retriever, ScriptedProvider(steps)).ask(
            AskRequest(question="What array?", video_ids=[vid], variant="agent")
        )
    # A provider attempting an undeclared tool is rejected before any fourth inspection.
    assert error.value.code == "tool_limit"


def test_expired_deadline_starts_no_provider_calls(settings, store, retriever, video):
    vid, _, _ = video
    trace = Trace(settings)
    trace.started -= 121
    with pytest.raises(FrameCiteError) as error:
        Agent(settings, store, retriever, ScriptedProvider([])).ask(
            AskRequest(question="What array?", video_ids=[vid], variant="agent"), trace
        )
    assert error.value.code == "deadline" and trace.calls == 0


def test_eight_call_limit(settings, store, retriever, video):
    vid, _, _ = video
    trace = Trace(settings)
    trace.calls = 8
    with pytest.raises(FrameCiteError) as error:
        Agent(settings, store, retriever, ScriptedProvider([])).ask(
            AskRequest(question="What array?", video_ids=[vid], variant="agent"), trace
        )
    assert error.value.code == "call_limit"


def test_oversize_body_rejected_before_spooling(settings, store, retriever):
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    response = TestClient(app).post(
        "/videos/upload", content=b"x", headers={"content-length": "600000000"}
    )
    assert response.status_code == 413
    assert store.videos() == []
    app.state.ingestor.executor.shutdown()


def test_egress_proxy_rejects_private_connect():
    import socket
    from urllib.parse import urlsplit

    with guarded_proxy() as url:
        parsed = urlsplit(url)
        with socket.create_connection((parsed.hostname, parsed.port), timeout=5) as connection:
            connection.sendall(b"CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            assert b"403" in connection.recv(1024)


def test_successful_provider_usage_reconciles(settings, store, monkeypatch):
    import anthropic

    settings.api_key = SecretStr("test-not-a-real-key")

    class Block:
        def model_dump(self, **kwargs):
            return {"type": "text", "text": "Observed"}

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0
            self.messages = self

        def count_tokens(self, **kwargs):
            return SimpleNamespace(input_tokens=1000)

        def create(self, **kwargs):
            assert store.budget()["committed_eur"] > 0
            return SimpleNamespace(
                content=[Block()], usage=SimpleNamespace(input_tokens=1000, output_tokens=10)
            )

        def close(self):
            pass

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    provider = Claude(settings, store)
    trace = Trace(settings)
    provider.call([], "Test", [], trace, time.monotonic() + 30)
    assert store.budget()["committed_eur"] == pytest.approx(provider.cost(1000, 10))
    assert "test-not-a-real-key" not in trace.path.read_text()


def test_budget_failure_prevents_generation(settings, store, monkeypatch):
    import anthropic

    settings.api_key = SecretStr("test-key")
    settings.budget_eur = 0.00001

    class Client:
        def __init__(self, **kwargs):
            self.messages = self

        def count_tokens(self, **kwargs):
            return SimpleNamespace(input_tokens=1000)

        def create(self, **kwargs):
            pytest.fail("Generation must not start without budget")

        def close(self):
            pass

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    with pytest.raises(FrameCiteError) as error:
        Claude(settings, store).call([], "Test", [], Trace(settings), time.monotonic() + 30)
    assert error.value.code == "budget_exhausted"


def test_freeze_needs_twenty_reviewed_held_out_questions(settings, tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [
        {
            "id": f"case-{i}",
            "split": "heldout",
            "category": CATEGORIES[i % 5],
            "question": f"Question {i}?",
            "video_ids": ["v", "w"],
            "required_facts": [] if CATEGORIES[i % 5] == "absent" else ["fact"],
            "evidence": []
            if CATEGORIES[i % 5] == "absent"
            else [{"video_id": v, "start": 0, "end": 1} for v in ("v", "w")],
            "answerable": CATEGORIES[i % 5] != "absent",
            "reviewed": True,
        }
        for i in range(20)
    ]
    rows.append(rows[0] | {"id": "dev-1", "split": "dev", "question": "Practice?"})

    def attempt(rows):
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        freeze(path, tmp_path / "freeze.json", settings)

    with pytest.raises(ValueError, match="Human annotation review"):
        attempt([rows[0] | {"reviewed": False}, *rows[1:]])
    with pytest.raises(ValueError, match="4 held-out questions of each type, found 3 spoken"):
        attempt(rows[1:])
    attempt(rows)
    assert json.loads((tmp_path / "freeze.json").read_text())["status"] == "frozen"


def test_configuration_fingerprint_excludes_credentials_and_paths(settings):
    before = settings.fingerprint()
    settings.api_key = SecretStr("different")
    assert settings.fingerprint() == before
    settings.model = "different-model"
    assert settings.fingerprint() != before


def test_gradio_mount_serves_ui_and_api(settings, store, retriever, monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    app = create_app(settings, store, retriever, ScriptedProvider([]), with_ui=True)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert "FrameCite" in client.get("/").text
    app.state.ingestor.executor.shutdown()
