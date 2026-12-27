import asyncio

import pytest
from conftest import ScriptedProvider
from fastapi.testclient import TestClient

from framecite import library
from framecite.api import create_app
from framecite.schema import FrameCiteError


def test_cleanup_requires_confirmation_and_preserves_budget(settings, store, retriever, video):
    vid, segment, path = video
    retriever.index([segment])
    reservation = store.reserve("test", 0.1)
    store.settle(reservation, 0.05)
    budget_before = store.budget()
    trace = settings.data_dir / "traces" / "history.jsonl"
    trace.write_text("test history")
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    client = TestClient(app)
    assert client.delete("/videos").status_code == 400
    assert path.exists()
    result = client.delete("/videos?confirm=true")
    assert result.status_code == 200, result.text
    assert result.json()["deleted_videos"] == 1
    assert client.get("/videos").json() == []
    assert client.get(f"/segments/{segment.id}/clip").status_code == 404
    assert not path.parent.exists()
    assert store.segments([vid]) == []
    assert not retriever.client.collection_exists("transcript")
    assert not retriever.client.collection_exists("multimodal")
    assert trace.read_text() == "test history"
    assert store.budget() == budget_before
    assert client.delete("/videos?confirm=true").json()["deleted_videos"] == 0
    # Index collections are recreated normally on subsequent ingestion.
    retriever.index([segment])
    assert retriever.client.collection_exists("multimodal")
    app.state.ingestor.executor.shutdown()


def test_cleanup_rejects_pending_ingestion(settings, store, retriever, video):
    vid, _, path = video
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    app.state.ingestor.pending.add(vid)
    response = TestClient(app).delete("/videos?confirm=true")
    assert response.status_code == 409
    assert path.exists() and store.video(vid)["state"] == "ready"
    app.state.ingestor.executor.shutdown()


def test_cleanup_rejects_active_video_use(settings, store, retriever, video):
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    with app.state.library_access.use():
        assert TestClient(app).delete("/videos?confirm=true").status_code == 409
    with app.state.library_access.exclusive():
        assert TestClient(app).get("/videos").status_code == 409
    app.state.ingestor.executor.shutdown()


def test_one_video_can_be_deleted_while_another_is_used(settings, store, retriever, video):
    vid, _, path = video
    failed = store.create_video("Failed download")
    store.update_video(failed, state="failed", error="Incomplete")
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    client, access = TestClient(app), app.state.library_access
    with access.use(vid):
        assert client.delete(f"/videos/{vid}").status_code == 409
        assert client.delete(f"/videos/{failed}").status_code == 200
        assert client.delete("/videos?confirm=true").status_code == 409
    with access.use():  # A question or a search may read any video.
        assert client.delete(f"/videos/{vid}").status_code == 409
    with access.exclusive("0" * 32):
        assert client.get(f"/videos/{vid}").status_code == 200
        assert client.get("/videos").status_code == 409
    assert path.exists() and client.delete(f"/videos/{vid}").status_code == 200
    app.state.ingestor.executor.shutdown()


@pytest.mark.parametrize("removes_open_files", [True, False])
def test_stalled_playback(settings, store, retriever, video, monkeypatch, removes_open_files):
    """A forwarded or paused video keeps its response open without reading it."""
    monkeypatch.setattr(library, "REMOVES_OPEN_FILES", removes_open_files)
    vid, other = video[0], "0" * 32
    access = library.LibraryAccess()

    async def stalled(scope, receive, send):
        for video_id, blocked in ((vid, not removes_open_files), (other, False)):
            try:
                with access.exclusive(video_id, patience=0):
                    assert not blocked
            except FrameCiteError:
                assert blocked

    scope = {"type": "http", "method": "GET", "path": f"/videos/{vid}/media"}
    asyncio.run(library.LibraryMiddleware(stalled, access)(scope, None, None))


def test_cleanup_checks_paths_before_deleting(settings, store, retriever, video):
    _, _, path = video
    with store.connect() as db:
        db.execute("INSERT INTO videos VALUES ('../outside','bad','ready',1,NULL,1,'upload',0)")
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    response = TestClient(app).delete("/videos?confirm=true")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "unsafe_path"
    assert path.exists()
    app.state.ingestor.executor.shutdown()


def test_cleanup_failure_is_retryable(settings, store, retriever, video, monkeypatch):
    vid, _, path = video
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    with monkeypatch.context() as patch:

        def fail_clear():
            raise RuntimeError("Index unavailable")

        patch.setattr(retriever, "clear", fail_clear)
        assert TestClient(app).delete("/videos?confirm=true").status_code == 409
    assert store.video(vid)["state"] == "deleting"
    assert path.exists()
    assert TestClient(app).delete("/videos?confirm=true").status_code == 200
    with pytest.raises(FrameCiteError):
        store.video(vid)
    app.state.ingestor.executor.shutdown()
