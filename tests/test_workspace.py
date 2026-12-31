"""Behaviour added for the workspace: evidence checks, streaming, search and library control."""

import base64
import io
import json
import re
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import ScriptedProvider, call
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from framecite import api, transcript
from framecite.agent import COMPLETE, TOOLS, Agent
from framecite.api import create_app
from framecite.ingestion import Ingestor
from framecite.media import subtitles
from framecite.provider import rejected
from framecite.schema import AskRequest, Cue, FrameCiteError, Segment
from framecite.storage import Trace

CUES = [
    Cue(start=0, end=1, text="An array stores elements"),
    Cue(start=1, end=3, text="in contiguous positions."),
]


def seen(frame_id):
    return {"visible": "Boxes in a row", "id": frame_id}


def answer(segment, **claim):
    return call(
        "submit_answer",
        {
            "status": "supported",
            "claims": [
                {"text": "Arrays are contiguous.", "segment_ids": [segment.id], **claim},
            ],
        },
    )


def agent_steps(segment, **claim):
    return [
        call("search_segments", {"query": "array"}),
        call("inspect_segment", {"segment_id": segment.id}),
        answer(segment, **claim),
    ]


@pytest.fixture
def indexed(video, retriever):
    vid, segment, path = video
    (path.parent / "transcript.json").write_text(json.dumps([c.model_dump() for c in CUES]))
    (path.parent / "input.json").write_text(json.dumps({"file": path.name}))
    retriever.index([segment])
    return video


@pytest.fixture
def make_client(settings, store, retriever):
    apps = []

    def make(steps=(), provider=None, **kwargs):
        app = create_app(settings, store, retriever, provider or ScriptedProvider(steps), **kwargs)
        apps.append(app)
        return TestClient(app)

    yield make
    for app in apps:
        app.state.ingestor.executor.shutdown()


# Quotes


def spoken(quote, cues=CUES, start=0, end=3):
    found = transcript.find_quote(quote, cues, start, end)
    return found and (found.text, found.start, found.end)


def test_quote_matches_across_cues_but_never_paraphrases():
    assert spoken("Elements, in CONTIGUOUS") == ("elements in contiguous", 0, 3)
    assert spoken("in contiguous positions") == ("in contiguous positions.", 1, 3)
    assert spoken("array keeps elements") is None
    assert spoken("contiguous positions") is None  # Too short.
    assert spoken("in contiguous positions", end=1) is None  # Outside.
    assert spoken("...") is None


LECTURE = [
    Cue(start=52, end=54, text="How to interpret this pseudocode?"),
    Cue(start=54, end=55, text="Well, line 1 declares, so to speak,"),
    Cue(start=55, end=57, text="a variable called n"),
    Cue(start=57, end=59, text="and initializes its value to zero."),
    Cue(start=59, end=62, text="This just means that at version 1.5 we start"),
]


def test_altered_quote_is_replaced_by_the_spoken_sentence():
    # Submitted by a real model: words skipped, then sentences joined with dots.
    real = "Line 1 declares a variable called n and initializes its value to zero... line 2 loops"
    sentence = (
        "Well, line 1 declares, so to speak, a variable called n and initializes its value to zero."
    )
    assert spoken(real, LECTURE, 50, 80) == (sentence, 54, 59)
    assert spoken("we set a variable called n to zero", LECTURE, 50, 80) is None  # Run too short.
    # A decimal point does not end a sentence.
    assert spoken("just means that at version 1.5 maybe", LECTURE, 50, 80)[0].endswith("we start")


def test_long_quote_is_shortened_at_a_sentence():
    cues = [Cue(start=i, end=i + 1, text=f"Point {i} takes six words here.") for i in range(20)]
    text, start, end = spoken(" ".join(c.text for c in cues), cues, 0, 20)
    assert len(text.split()) == 36 and text.endswith("words here.")
    assert (start, end) == (0, 6)


def test_verified_quote_is_pinned_and_invented_quote_removed(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    request = AskRequest(question="What is an array?", video_ids=[vid], variant="agent")

    def ask(quote):
        provider = ScriptedProvider(agent_steps(segment, quote=quote))
        return Agent(settings, store, retriever, provider).ask(request)

    answer = ask("in contiguous positions")
    claim, claim_calls = answer.claims[0], answer.usage["model_calls"]
    assert (claim.quote_segment_id, claim.quote_start, claim.quote_end) == (segment.id, 1, 3)
    invented = ask("arrays are always the fastest structure")
    assert invented.claims[0].quote is None and invented.claims[0].quote_start is None
    trace = (settings.data_dir / "traces" / f"{invented.trace_id}.jsonl").read_text()
    assert "quote_rejected" in trace
    # An overlong quote is shortened by the app instead of paying the model to try again.
    long = ask("in contiguous positions " + "and more " * 200)
    assert long.usage["model_calls"] == claim_calls


def ask_agent(settings, store, retriever, vid, steps):
    provider = ScriptedProvider(steps)
    request = AskRequest(question="What is an array?", video_ids=[vid], variant="agent")
    response = Agent(settings, store, retriever, provider).ask(request)
    lines = (settings.data_dir / "traces" / f"{response.trace_id}.jsonl").read_text().splitlines()
    return response, provider, [json.loads(line) for line in lines]


def test_visual_claim_points_to_the_frame_it_cites(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    steps = agent_steps(segment, frame=seen(" f7"))
    response, provider, trace = ask_agent(settings, store, retriever, vid, steps)
    shown = [b["text"] for b in provider.messages[-1][-1]["content"][0]["content"] if "text" in b]
    labels = [text for text in shown if text.startswith("Frame F")]
    assert len(labels) == 8 and labels[6].startswith("Frame F7, at 2.")
    claim, source = response.claims[0], response.sources[0]
    assert claim.evidence == "frame" and claim.quote is None
    assert [(f.segment_id, f.index) for f in claim.frames] == [(segment.id, 6)]
    # The time comes from the frame, late in the segment, not from where the segment starts.
    assert claim.frames[0].time == source.frame_times[6] > 2 > source.start
    assert [e["visible"] for e in trace if e["event"] == "frame_cited"] == ["Boxes in a row"]


def test_unknown_and_unneeded_frames_are_dropped(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    for claim, event in (
        ({"frame": seen("F99")}, "frame_rejected"),
        ({"frame": seen("F2"), "quote": "in contiguous positions"}, "frame_unneeded"),
    ):
        steps = agent_steps(segment, **claim)
        response, _, trace = ask_agent(settings, store, retriever, vid, steps)
        assert response.claims[0].frames == [] and event in [e["event"] for e in trace]


def test_frame_ids_are_printed_on_what_the_model_sees_only(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    steps = agent_steps(segment, frame=seen("F1"))
    _, provider, _ = ask_agent(settings, store, retriever, vid, steps)
    blocks = provider.messages[-1][-1]["content"][0]["content"]
    images = [b["source"]["data"] for b in blocks if b["type"] == "image"]
    saved = Image.open(settings.data_dir / "videos" / vid / f"{segment.id}-inspect" / "0.jpg")
    sent = Image.open(io.BytesIO(base64.b64decode(images[0])))
    strip = sent.height - saved.height
    assert sent.width == saved.width and strip >= 24
    assert sent.crop((0, 0, 60, strip)).convert("L").getextrema()[1] > 200  # Text on black.


def test_claims_are_labelled_with_the_best_evidence_left(settings, store, retriever, indexed):
    vid, segment, _ = indexed

    def label(**claim):
        steps = agent_steps(segment, **claim)
        return ask_agent(settings, store, retriever, vid, steps)[0].claims[0].evidence

    assert label(quote="in contiguous positions", frame=seen("F1")) == "quote"
    assert label(quote="arrays are always the fastest", frame=seen("F1")) == "frame"
    assert label(quote="arrays are always the fastest", frame=seen("F42")) == "segment"
    assert label() == "segment"


def test_frame_from_an_uncited_segment_adds_that_segment(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    other = segment.model_copy(update={"id": f"{vid}-0001", "start": 1.0})
    store.put_segment(other)
    steps = [
        call("search_segments", {"query": "array"}),
        call("inspect_segment", {"segment_id": segment.id}),
        call("inspect_segment", {"segment_id": other.id}),
        answer(segment, frame=seen("F9")),
    ]
    response = ask_agent(settings, store, retriever, vid, steps)[0]
    assert response.claims[0].segment_ids == [segment.id, other.id]
    assert {s.segment_id for s in response.sources} == {segment.id, other.id}
    assert response.claims[0].frames[0].index == 0


def test_revision_is_off_by_default_and_asks_only_once(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    weak = agent_steps(segment)
    assert ask_agent(settings, store, retriever, vid, weak)[0].usage["model_calls"] == 3

    settings.revise_claims = True
    steps = weak + [answer(segment, quote="in contiguous positions")]
    response, provider, trace = ask_agent(settings, store, retriever, vid, steps)
    assert response.claims[0].evidence == "quote" and response.usage["model_calls"] == 4
    feedback = provider.messages[-1][-1]["content"][0]
    assert feedback["is_error"] and "Arrays are contiguous." in feedback["content"]
    assert [e["weak"] for e in trace if e["event"] == "revision_requested"]

    # Still weak after revising: accepted and labelled, never asked again.
    response = ask_agent(settings, store, retriever, vid, weak + [answer(segment)])[0]
    assert response.claims[0].evidence == "segment" and response.usage["model_calls"] == 4

    # Exact evidence from the start costs no extra call.
    steps = agent_steps(segment, frame=seen("F2"))
    assert ask_agent(settings, store, retriever, vid, steps)[0].usage["model_calls"] == 3


def test_failed_revision_keeps_the_first_answer(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    settings.revise_claims = True
    failure = FrameCiteError("provider_unavailable", "Down", 503)
    broken = call("submit_answer", {"status": "supported", "claims": []})
    for ending in ([failure], [broken, broken]):
        steps = agent_steps(segment) + ending
        response, _, trace = ask_agent(settings, store, retriever, vid, steps)
        assert response.claims[0].text == "Arrays are contiguous."
        assert "revision_failed" in [e["event"] for e in trace]


def test_model_is_asked_for_a_quote_before_each_claim():
    schema = next(t for t in TOOLS if t["name"] == "submit_answer")["input_schema"]
    claim = schema["$defs"]["Claim"]
    fields = ["segment_ids", "quote", "frame", "text"]
    assert list(claim["properties"]) == fields == claim["required"]


# Search


def test_lexical_ranking_ignores_segments_without_query_words(retriever, store):
    vid = store.create_video("Talk")
    texts = ["Opening remarks", "Thanks to sponsors", "Agenda", "The hash function", "Closing"]
    rows = [
        Segment(id=f"{vid}-{i:04d}", video_id=vid, start=i, end=i + 1, text=t)
        for i, t in enumerate(texts)
    ]
    for row in rows:
        store.put_segment(row)
    retriever.index(rows)
    retriever.client = SimpleNamespace(
        query_points=lambda *a, **k: SimpleNamespace(
            points=[SimpleNamespace(payload={"segment_id": rows[4].id})]
        ),
        close=retriever.client.close,
    )
    # No segment contains "ending": the semantic match must win over the video's opening.
    assert [s.id for s in retriever.search("ending", [vid])] == [rows[4].id]
    # Common words match nothing, and a plural matches its singular.
    assert [s.id for s in retriever.search("to the", [vid])] == [rows[4].id]
    assert rows[3].id in [s.id for s in retriever.search("What do hashes and functions do?", [vid])]


def test_moment_search_is_free_and_cue_precise(make_client, indexed):
    vid, segment, _ = indexed
    client = make_client()  # A model call would exhaust the empty script and fail.
    hit = client.post("/search", json={"query": "contiguous positions"}).json()[0]
    assert (hit["video_id"], hit["segment_id"], hit["start"]) == (vid, segment.id, 1)
    assert hit["matched_words"] is True
    assert client.post("/search", json={"query": "zebra"}).json()[0]["matched_words"] is False
    assert client.get("/health").json()["budget"]["committed_eur"] == 0


# Streaming, history and follow-ups


def events(response):
    return [
        (block.split("\n")[0].removeprefix("event: "), json.loads(block.split("data: ", 1)[1]))
        for block in response.text.strip().split("\n\n")
        if block.startswith("event: ")
    ]


def test_stream_reports_progress_then_answer(make_client, indexed):
    vid, segment, _ = indexed
    client = make_client(agent_steps(segment))
    response = client.post(
        "/ask/stream", json={"question": "An array?", "video_ids": [vid], "variant": "agent"}
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    received = events(response)
    stages = [data["stage"] for kind, data in received if kind == "progress"]
    assert stages == ["thinking", "searched", "thinking", "inspected", "thinking"]
    kind, final = received[-1]
    assert kind == "answer" and len(final["sources"][0]["frame_times"]) == 8
    assert client.get("/answers").json()[0]["id"] == final["trace_id"]


def test_stream_reports_errors_as_events(make_client, indexed):
    vid, _, _ = indexed
    client = make_client([FrameCiteError("provider_auth", "Check the key", 502)])
    response = client.post(
        "/ask/stream", json={"question": "An array?", "video_ids": [vid], "variant": "agent"}
    )
    kind, data = events(response)[-1]
    assert (kind, data["code"], data["message"]) == ("error", "provider_auth", "Check the key")
    assert client.get("/answers").json() == []


def test_cancelled_question_makes_no_further_calls(settings, store, retriever, indexed):
    vid, segment, _ = indexed
    trace = Trace(settings)
    provider = ScriptedProvider(agent_steps(segment))
    trace.listener = lambda event, _: event == "search" and setattr(trace, "cancelled", True)
    with pytest.raises(FrameCiteError) as error:
        Agent(settings, store, retriever, provider).ask(
            AskRequest(question="An array?", video_ids=[vid], variant="agent"), trace
        )
    assert error.value.code == "cancelled" and trace.calls == 1


def test_follow_up_carries_context_as_non_evidence(make_client, indexed):
    vid, segment, _ = indexed
    provider = ScriptedProvider(agent_steps(segment) * 2)
    client = make_client(provider=provider)
    first = client.post(
        "/ask", json={"question": "What is an array?", "video_ids": [vid], "variant": "agent"}
    ).json()
    body = {
        "question": "Why is that?",
        "video_ids": [vid],
        "variant": "agent",
        "previous_id": first["trace_id"],
    }
    assert client.post("/ask", json=body).status_code == 200
    prompt = provider.messages[-1][0]["content"]
    assert "What is an array?" in prompt and "it is not evidence" in prompt
    body["previous_id"] = "0" * 32
    assert client.post("/ask", json=body).status_code == 404


def test_default_mode_answers_from_speech_and_descriptions(make_client, indexed):
    vid, segment, _ = indexed
    provider = ScriptedProvider(agent_steps(segment)[-1:])
    client = make_client(provider=provider, with_ui=True)
    answer = client.post("/ask", json={"question": "What is an array?", "video_ids": [vid]}).json()
    assert answer["usage"]["model_calls"] == 1 and not answer["sources"][0]["frame_urls"]
    assert "visual_description" in provider.messages[0][0]["content"]
    choices = client.get("/").text.split('<select id="variant"')[1]
    assert choices.split('<option value="')[1].startswith("multimodal_rag")


def test_default_mode_reads_full_transcripts_with_its_own_model(
    settings, store, retriever, indexed
):
    vid, segment, _ = indexed
    # Never indexed, so search cannot find it.
    missed = segment.model_copy(
        update={"id": f"{vid}-0001", "text": "Zebras.", "visual": "Z slide"}
    )
    store.put_segment(missed)
    question = "What is an array?"

    def ask(variant="multimodal_rag"):
        provider = ScriptedProvider(agent_steps(missed)[-1:] * 2)
        request = AskRequest(question=question, video_ids=[vid], variant=variant)
        try:
            Agent(settings, store, retriever, provider).ask(request)
        except FrameCiteError as error:
            assert error.code == "invalid_output"  # The citation was refused, twice.
            return provider, False
        return provider, True

    provider, accepted = ask()
    sent = provider.messages[0][0]["content"]
    assert accepted and "Zebras." in sent and sent.endswith(question)
    assert segment.visual in sent and missed.visual not in sent  # Descriptions come from search.
    assert provider.used.model == "gpt-6-luna" and provider.used.input_usd_per_million == 0.1
    assert COMPLETE in provider.system

    settings.full_transcript_chars = 10  # Too long: only what search finds can be cited.
    provider, accepted = ask()
    assert not accepted and "Zebras." not in provider.messages[0][0]["content"]
    assert provider.used.model == "gpt-6-luna" and COMPLETE not in provider.system

    provider, accepted = ask("transcript")
    assert not accepted and not hasattr(provider, "used") and COMPLETE not in provider.system


def test_unsaved_answers_stay_out_of_history(make_client, indexed):
    vid, segment, _ = indexed
    client = make_client(agent_steps(segment))
    body = {"question": "An array?", "video_ids": [vid], "variant": "agent", "save": False}
    assert client.post("/ask", json=body).status_code == 200
    assert client.get("/answers").json() == []


# Overview


def overview_call(window):
    return call(
        "submit_overview",
        {"summary": "About arrays.", "chapters": [{"title": "Arrays", "window": window}]},
    )


def test_overview_repairs_unknown_window_and_persists(make_client, indexed):
    vid, segment, _ = indexed
    client = make_client([overview_call(9), overview_call(0)])
    assert client.get(f"/videos/{vid}/overview").json() is None
    made = client.post(f"/videos/{vid}/overview")
    assert made.status_code == 200, made.text
    chapter = made.json()["chapters"][0]
    assert (chapter["segment_id"], chapter["start"], chapter["end"]) == (segment.id, 0, 3)
    assert client.get(f"/videos/{vid}/overview").json() == made.json()


def test_overview_fails_after_one_repair(make_client, indexed):
    client = make_client([overview_call(9), overview_call(9)])
    assert client.post(f"/videos/{indexed[0]}/overview").status_code == 422


# Library control


def test_delete_one_video_keeps_the_others(make_client, store, retriever, indexed):
    vid, segment, path = indexed
    other = store.create_video("Hashing")
    store.update_video(other, state="ready", duration=1)
    kept = Segment(id=other + "-0000", video_id=other, start=0, end=1, text="Hash table")
    store.put_segment(kept)
    retriever.index([kept])
    client = make_client(agent_steps(segment))
    client.post("/ask", json={"question": "An array?", "video_ids": [vid], "variant": "agent"})
    assert len(client.get("/answers").json()) == 1
    assert client.delete(f"/videos/{vid}").json()["deleted_videos"] == 1
    assert [v["id"] for v in client.get("/videos").json()] == [other]
    assert not path.parent.exists() and client.get("/answers").json() == []
    assert [s.id for s in retriever.search("hash", [other])] == [kept.id]
    assert retriever.client.count("multimodal").count == 1
    assert client.delete(f"/videos/{vid}").status_code == 404


def test_deletion_waits_for_brief_requests(make_client, indexed):
    client = make_client()
    access = client.app.state.library_access
    entered = threading.Event()

    def brief():
        with access.use():
            entered.set()
            time.sleep(0.2)

    worker = threading.Thread(target=brief)
    worker.start()
    entered.wait()
    assert client.delete(f"/videos/{indexed[0]}").status_code == 200
    worker.join()


def test_media_supports_seeking_and_poster(make_client, indexed):
    vid, _, path = indexed
    client = make_client()
    part = client.get(f"/videos/{vid}/media", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and part.content == path.read_bytes()[:100]
    assert client.get(f"/videos/{vid}/poster").content[:2] == b"\xff\xd8"
    strip = client.get(f"/videos/{vid}/filmstrip")
    with Image.open(io.BytesIO(strip.content)) as picture:
        assert picture.size == (12 * 160, 90)  # player.js expects 12 frames.
        # The first and last frames come from different moments of the video.
        first, last = picture.crop((0, 0, 160, 90)), picture.crop((11 * 160, 0, 12 * 160, 90))
        assert first.tobytes() != last.tobytes()
    assert client.get(f"/videos/{vid}/filmstrip").content == strip.content
    assert client.get("/videos/unknown/media").status_code == 404


def test_transcript_export(make_client, indexed):
    client = make_client()
    url = f"/videos/{indexed[0]}/transcript"
    assert [c["start"] for c in client.get(url).json()] == [0, 1]
    assert "00:00:01,000 --> 00:00:03,000" in client.get(url + "?format=srt").text
    assert client.get(url + "?format=vtt").text.startswith("WEBVTT")
    assert client.get(url + "?format=exe").json()["error"]["code"] == "invalid_request"


def test_cross_site_writes_are_refused(make_client, indexed):
    client = make_client()
    headers = {"Sec-Fetch-Site": "cross-site"}
    refused = client.delete(f"/videos/{indexed[0]}", headers=headers)
    assert refused.status_code == 403
    assert client.get("/videos", headers=headers).json()[0]["id"] == indexed[0]


def test_workspace_and_classic_interfaces_are_served(make_client):
    client = make_client(with_ui=True)
    page = client.get("/")
    assert "default-src 'self'" in page.headers["content-security-policy"]
    web = Path(api.__file__).parent / "web"
    # Every local reference, in the page and between modules, must resolve.
    references = set(re.findall(r"/assets/([\w.-]+)", page.text))
    for script in web.glob("*.js"):
        references |= set(re.findall(r'from "\./([\w.-]+)"', script.read_text(encoding="utf-8")))
    references |= set(re.findall(r"url\(([\w.-]+)\)", (web / "style.css").read_text("utf-8")))
    assert {"app.js", "player.js", "style.css", "schibsted.woff2", "glow.js"} <= references
    for name in references:
        response = client.get(f"/assets/{name}")
        assert response.status_code == 200, name
        assert response.headers["cache-control"] == "no-cache"
    symbols = set(re.findall(r'id="([\w-]+)"', (web / "icons.svg").read_text("utf-8")))
    assert set(re.findall(r"icons\.svg#([\w-]+)", page.text)) <= symbols
    assert "FrameCite" in client.get("/classic/").text


# Ingestion


@pytest.fixture
def pending(settings, store, video):
    """A new six-window upload waiting to be processed."""
    source = video[2]
    vid = store.create_video("Long upload")
    folder = settings.data_dir / "videos" / vid
    shutil.copyfile(source, folder / "source.mp4")
    (folder / "transcript.json").write_text(json.dumps([c.model_dump() for c in CUES]))
    (folder / "input.json").write_text(json.dumps({"file": "source.mp4"}))
    return vid, folder


@pytest.fixture
def ingest(settings, store, retriever, monkeypatch):
    monkeypatch.setattr(
        "framecite.media.windows", lambda d: [(i / 2, i / 2 + 0.5) for i in range(6)]
    )
    made = []

    def make(provider):
        made.append(Ingestor(settings, store, retriever, provider))
        made[-1].backoff_seconds = 0.001
        return made[-1]

    yield make
    for ingestor in made:
        ingestor.executor.shutdown()


class Describer:
    def __init__(self, hook=lambda n: None):
        self.hook, self.count, self.lock = hook, 0, threading.Lock()

    def call(self, *args, **kwargs):
        with self.lock:
            self.count += 1
            number = self.count
        self.hook(number)
        return [{"type": "text", "text": "A slide"}]


def test_captions_run_concurrently_and_stay_ordered(settings, store, ingest, pending):
    settings.caption_workers = 3
    together = threading.Barrier(3, timeout=10)  # Breaks unless three calls overlap.
    ingest(Describer(lambda n: together.wait())).process(pending[0], Trace(settings, "ingest"))
    saved = store.segments([pending[0]])
    assert [s.start for s in saved] == [0, 0.5, 1, 1.5, 2, 2.5]
    assert store.video(pending[0])["state"] == "ready"


def test_rate_limited_caption_is_retried(settings, store, ingest, pending):
    def limit_first(number):
        if number <= 2:
            raise FrameCiteError("provider_rate_limited", "Slow down", 503)

    provider = Describer(limit_first)
    ingest(provider).process(pending[0], Trace(settings, "ingest"))
    assert store.video(pending[0])["state"] == "ready" and provider.count == 8


def test_failure_stops_new_captions_and_retry_resumes(settings, store, ingest, pending):
    settings.caption_workers = 1

    def fail_third(number):
        if number == 3:
            raise FrameCiteError("provider_error", "Down", 502)

    provider = Describer(fail_third)
    ingestor = ingest(provider)
    with pytest.raises(FrameCiteError):
        ingestor.process(pending[0], Trace(settings, "ingest"))
    assert provider.count == 3 and len(store.segments([pending[0]])) == 2
    ingestor.process(pending[0], Trace(settings, "ingest"))
    assert provider.count == 7 and store.video(pending[0])["state"] == "ready"


def test_cancel_running_and_waiting_jobs(settings, store, ingest, pending):
    settings.caption_workers = 1
    started, release = threading.Event(), threading.Event()

    def hold(number):
        started.set()
        release.wait(10)

    provider = Describer(hold)
    ingestor = ingest(provider)
    waiting = store.create_video("Waiting")
    ingestor.submit(pending[0])
    ingestor.submit(waiting)
    assert started.wait(10)
    ingestor.cancel(waiting)
    assert store.video(waiting)["state"] == "failed"  # Immediately, without its turn.
    ingestor.cancel(pending[0])
    release.set()
    ingestor.executor.shutdown(wait=True)
    video = store.video(pending[0])
    assert video["state"] == "failed" and video["error"].startswith("Cancelled")
    assert provider.count == 1 and not ingestor.pending
    with pytest.raises(FrameCiteError):
        ingestor.cancel(pending[0])


def test_speech_only_then_visuals_added(settings, store, ingest, pending):
    vid, folder = pending
    (folder / "input.json").write_text(json.dumps({"file": "source.mp4", "visuals": False}))
    provider = Describer()
    ingestor = ingest(provider)
    ingestor.process(vid, Trace(settings, "ingest"))
    row = next(v for v in store.videos() if v["id"] == vid)
    assert provider.count == 0 and (row["segments"], row["undescribed"]) == (6, 6)
    (folder / "input.json").write_text(json.dumps({"file": "source.mp4", "visuals": True}))
    ingestor.process(vid, Trace(settings, "ingest"))
    row = next(v for v in store.videos() if v["id"] == vid)
    assert provider.count == 6 and row["undescribed"] == 0


def test_scrolling_automatic_captions_are_not_repeated(tmp_path):
    path = tmp_path / "auto.vtt"
    path.write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nwelcome back\n\n"
        "00:00:02.000 --> 00:00:02.010\nwelcome back\n\n"
        "00:00:02.010 --> 00:00:04.000\nwelcome back\ntoday we cover arrays\n\n"
        "00:00:04.000 --> 00:00:06.000\ntoday we cover arrays\nand hash tables\n\n"
        "00:00:30.000 --> 00:00:32.000\nand hash tables\nagain\n"
    )
    assert [c.text for c in subtitles(path, 60)] == [
        "welcome back",
        "today we cover arrays",
        "and hash tables",
        "and hash tables\nagain",  # Said again later, so it is kept.
    ]


# Provider errors


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (401, None, "provider_auth"),
        (429, None, "provider_rate_limited"),
        (429, "insufficient_quota", "provider_quota"),
        (400, None, "provider_rejected"),
    ],
)
def test_clear_rejections_are_actionable(status, code, expected):
    error = rejected(SimpleNamespace(status_code=status, code=code), "OpenAI", "OPENAI_API_KEY")
    assert error.code == expected


def test_uncertain_failures_are_not_classified():
    assert rejected(SimpleNamespace(status_code=500), "OpenAI", "K") is None
    assert rejected(SimpleNamespace(), "OpenAI", "K") is None


def test_rejected_generation_releases_reservation(settings, store, monkeypatch):
    import httpx
    import openai

    from framecite.openai_provider import OpenAIProvider

    settings.openai_api_key = SecretStr("test-secret")
    original = openai.OpenAI

    def handler(request):
        if request.url.path.endswith("input_tokens"):
            return httpx.Response(200, json={"input_tokens": 200})
        assert store.budget()["committed_eur"] > 0
        return httpx.Response(429, json={"error": {"message": "slow", "code": "rate_limit"}})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        openai, "OpenAI", lambda **k: original(**k, http_client=httpx.Client(transport=transport))
    )
    with pytest.raises(FrameCiteError) as error:
        OpenAIProvider(settings, store).call([], "Test", [], Trace(settings), time.monotonic() + 30)
    assert error.value.code == "provider_rate_limited"
    assert store.budget()["committed_eur"] == 0


def test_ffmpeg_is_resolved_to_a_path_yt_dlp_accepts(settings):
    from framecite.media import binary

    assert Path(binary(settings)).is_file()


def test_downloads_try_every_validated_address(monkeypatch):
    from framecite import download

    tried = []

    def connect(target, timeout):
        tried.append(target)
        if target[0] != "9.9.9.9":
            raise OSError("Network is unreachable")
        return "connected"

    monkeypatch.setattr(download.socket, "create_connection", connect)
    assert download.connect_any(["2001:4860::1", "8.8.8.8", "9.9.9.9"]) == "connected"
    assert tried == [("8.8.8.8", 443), ("9.9.9.9", 443)]
    with pytest.raises(OSError):
        download.connect_any(["2001:4860::1"])


@pytest.mark.parametrize("refusals,works", [(3, True), (4, False)])
def test_refused_youtube_links_are_requested_again(
    settings, tmp_path, monkeypatch, refusals, works
):
    from framecite import download

    calls = []

    def fetch(url, folder, options):
        calls.append(sorted(p.name for p in folder.iterdir()))
        (folder / "source.en.vtt").write_text("WEBVTT")
        if len(calls) <= refusals:
            raise RuntimeError("unable to download video data: HTTP Error 403: Forbidden")
        return folder / "source.mp4", None, "Talk"

    monkeypatch.setattr(download, "RETRY_SECONDS", 0)
    monkeypatch.setattr(download, "validate_url", lambda url: None)
    monkeypatch.setattr(download, "fetch_youtube", fetch)
    url = "https://www.youtube.com/watch?v=example"
    if works:
        assert download.download(url, tmp_path, settings)[2] == "Talk"
    else:
        with pytest.raises(FrameCiteError) as error:
            download.download(url, tmp_path, settings)
        assert error.value.code == "download_refused"
    assert calls == [[]] * 4  # Leftovers from a refused attempt are removed.


def test_unavailable_youtube_videos_fail_immediately(settings, tmp_path, monkeypatch):
    from framecite import download

    calls = []

    def fetch(*args):
        calls.append(args)
        raise RuntimeError("Video unavailable")

    monkeypatch.setattr(download, "validate_url", lambda url: None)
    monkeypatch.setattr(download, "fetch_youtube", fetch)
    with pytest.raises(FrameCiteError) as error:
        download.download("https://youtu.be/example", tmp_path, settings)
    assert error.value.code == "download_failed" and len(calls) == 1
