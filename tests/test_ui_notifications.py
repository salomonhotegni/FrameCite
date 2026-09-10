from framecite.ui import build_ui, library_update


def row(vid, state):
    return dict(
        id=vid,
        title=f"Video {vid}",
        state=state,
        progress=1 if state == "ready" else 0.5,
        error=None,
    )


def test_initial_library_is_silent_and_preserves_selection():
    choices, selected, table, state, notices = library_update(
        [row("old", "ready"), row("pending", "indexing")], None, ["old"]
    )
    assert choices == [("Video old", "old")]
    assert selected == ["old"]
    assert table[1][1:3] == ["indexing", "50%"]
    assert state == {"old": "ready", "pending": "indexing"}
    assert notices == []


def test_completion_is_announced_once_and_keeps_selected_videos():
    rows = [row("old", "ready"), row("new", "ready")]
    result = library_update(rows, {"old": "ready", "new": "queued"}, ["old"])
    assert result[1] == ["old"]
    assert len(result[4]) == 1
    kind, message = result[4][0]
    assert kind == "ready" and "Video new" in message and "Find evidence" in message
    assert library_update(rows, result[3], result[1])[4] == []


def test_failure_retry_and_cleanup_transitions():
    failed = library_update([row("v", "failed")], {"v": "transcribing"}, ["v"])
    assert failed[1] == []
    assert failed[4][0][0] == "failed"
    assert "Retry ingestion" in failed[4][0][1]
    assert library_update([row("v", "failed")], failed[3], [])[4] == []
    assert library_update([row("v", "ready")], {"v": "queued"}, [])[4][0][0] == "ready"
    assert library_update([], failed[3], ["v"]) == ([], [], [], {}, [])


def test_sessions_do_not_share_notification_history():
    rows = [row("v", "ready")]
    assert library_update(rows, {"v": "indexing"}, [])[4]
    assert library_update(rows, None, [])[4] == []


def test_ui_wires_upload_notifications_and_automatic_refresh():
    demo = build_ui()
    functions = [fn.fn.__name__ for fn in demo.fns.values()]
    assert "video_selected" in functions and "subtitles_selected" in functions
    assert functions.count("refresh") == 3  # load, button, timer
    assert demo.enable_queue
    shared = [
        fn
        for fn in demo.fns.values()
        if fn.fn.__name__ in {"upload", "link", "retry", "refresh", "cleanup"}
    ]
    assert all(fn.concurrency_id == "library_updates" for fn in shared)


def test_submission_notifications_follow_api_acceptance(monkeypatch, tmp_path):
    import gradio as gr
    import httpx
    import pytest

    import framecite.ui as ui

    notices = []
    requests = []
    accept = True
    monkeypatch.setattr(gr, "Info", lambda message, **kwargs: notices.append(message))

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, method, url, **kwargs):
            requests.append((method, url, kwargs))
            return httpx.Response(
                202 if accept else 400,
                json={"id": "new", "state": "queued"}
                if accept
                else {"error": {"message": "Invalid video link"}},
            )

    from types import SimpleNamespace

    monkeypatch.setattr(ui, "httpx", SimpleNamespace(Client=Client))
    demo = build_ui()
    callbacks = {fn.fn.__name__: fn.fn for fn in demo.fns.values()}
    video = tmp_path / "video.mp4"
    subtitles = tmp_path / "subtitles.vtt"
    video.write_bytes(b"test fixture")
    subtitles.write_text("WEBVTT")
    message, observed = callbacks["upload"](str(video), str(subtitles), None)
    assert "Video and subtitles uploaded" in message
    assert "Refresh library" in notices[-1]
    assert set(requests[-1][2]["files"]) == {"file", "subtitles"}
    assert observed == {"new": "queued"}
    callbacks["link"]("https://example.com/video.mp4", observed)
    assert "Video link added" in notices[-1]
    notices.clear()
    accept = False
    with pytest.raises(gr.Error, match="Invalid video link"):
        callbacks["link"]("bad", observed)
    assert notices == []
