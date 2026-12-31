"""The evaluation: running every system, hiding which one answered, and scoring."""

import contextlib
import csv
import json
import random
from collections import Counter
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call
from fastapi.testclient import TestClient

from framecite import annotate, evaluation, judge, review
from framecite.api import create_app
from framecite.schema import FrameCiteError

API = "http://testserver"
ABSENT = call(
    "submit_answer",
    {"status": "insufficient_evidence", "claims": [], "limitations": "No cats are mentioned."},
)


def answer(segment, **claim):
    claim = {"text": "Arrays are contiguous.", "segment_ids": [segment.id]} | claim
    return call("submit_answer", {"status": "supported", "claims": [claim]})


@pytest.fixture
def study(settings, store, retriever, video, monkeypatch, tmp_path):
    """Two reviewed development questions, and a runner that talks to the app in process."""
    vid, segment, path = video
    cue = {"start": 0, "end": 3, "text": "An array stores elements in contiguous positions."}
    (path.parent / "transcript.json").write_text(json.dumps([cue]))
    retriever.index([segment])
    gold = {"video_id": vid, "start": 0, "end": 2}
    common = {"split": "dev", "video_ids": [vid], "reviewed": True}
    cases = [
        {"id": "d1", "category": "visual", "question": "What is an array?", "answerable": True}
        | {"required_facts": ["Elements are contiguous"], "evidence": [gold]},
        {"id": "d2", "category": "absent", "question": "Is there an array of cats?"}
        | {"answerable": False, "required_facts": [], "evidence": []},
    ]
    file = tmp_path / "cases.jsonl"
    file.write_text("\n".join(json.dumps(common | c) for c in cases))
    apps = []

    def run(steps, **kwargs):
        app = create_app(settings, store, retriever, ScriptedProvider(steps))
        apps.append(app)
        # Without its lifespan, so that the shared index stays open for the next run.
        client = contextlib.nullcontext(TestClient(app))
        monkeypatch.setattr(evaluation.httpx, "Client", lambda **_: client)
        options = {"split": "dev"} | kwargs
        evaluation.run(file, options.pop("freeze", None), tmp_path / "run", API, **options)
        return tmp_path / "run"

    agent = [
        call("search_segments", {"query": "array"}),
        call("inspect_segment", {"segment_id": segment.id}),
        answer(segment, frame={"visible": "Boxes", "id": "F7"}),
    ]
    baselines = [answer(segment), answer(segment, quote="An array stores elements")]
    run.steps = [*baselines, *agent, ABSENT, ABSENT, ABSENT]
    run.cases = file
    yield run
    for app in apps:
        app.state.ingestor.executor.shutdown()


def fill(folder, name="review-1.csv", **changes):
    """Score every answer as perfect, except for `changes` by (case, variant)."""
    packet = json.loads((folder / "review.json").read_text())
    key = json.loads((folder / "key.json").read_text())
    with (folder / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=review.FIELDS)
        writer.writeheader()
        for a in packet["answers"]:
            exact = [any(p["at"] is not None for p in c["points"]) for c in a["claims"]]
            row = {
                "review_id": a["review_id"],
                "reviewer": "1",
                "claims": " ".join("exact" if e else "section" for e in exact),
                "facts": " ".join("1" for _ in a["facts"]),
                "misleading": "0",
                "abstained": "" if a["answerable"] else "1",
                "seconds": "12.5",
                "notes": "",
            }
            where = key[a["review_id"]]
            writer.writerow(row | changes.get(f"{where['id']}_{where['variant']}", {}))


def test_packet_hides_the_system_and_points_to_cited_moments(study):
    folder = study(study.steps)
    page = (folder / "review.html").read_text()
    packet = json.loads((folder / "review.json").read_text())
    for tell in [*review.VARIANTS, "variant", "trace_id", "usage", "estimated_eur", "frame_urls"]:
        assert tell not in json.dumps(packet) and f'"{tell}"' not in page
    key = json.loads((folder / "key.json").read_text())
    assert {(k["id"], k["variant"]) for k in key.values()} == {
        (case, variant) for case in ("d1", "d2") for variant in review.VARIANTS
    }
    at = {
        key[a["review_id"]]["variant"]: a["claims"][0]["points"][0]["at"]
        for a in packet["answers"]
        if a["claims"]
    }
    assert at["transcript"] is None and at["multimodal_rag"] == 0 and at["agent"] > 2


def test_packet_order_is_shuffled_and_text_cannot_leave_the_script(tmp_path):
    source = {"segment_id": "v-0000", "video_id": "v", "title": "T", "start": 0, "end": 30}
    claim = {"text": "</script><b>x", "quote": None, "segment_ids": ["v-0000"], "frames": []}
    output = {"status": "supported", "limitations": "", "sources": [source]}
    output["claims"] = [claim | {"quote_segment_id": None}]
    case = {"question": "Q?", "answerable": True, "required_facts": ["f"], "evidence": []}
    cases = [case | {"id": f"c{i}", "video_ids": ["v"]} for i in range(20)]
    records = [
        {"id": c["id"], "variant": v, "http_status": 200, "output": output}
        for c in cases
        for v in review.VARIANTS
    ]
    videos = {"v": {"title": "T", "url": None}}
    review.write_packet(tmp_path, cases, records, videos, API, random.Random(1))
    order = [k["id"] for k in json.loads((tmp_path / "key.json").read_text()).values()]
    assert order != [r["id"] for r in records] and sorted(order) == sorted(r["id"] for r in records)
    page = (tmp_path / "review.html").read_text()
    assert "</script><b>" not in page and page.count("</script>") == 2


def test_run_stops_without_budget_and_continues_later(study):
    out_of_budget = FrameCiteError("budget_exhausted", "Budget reached", 402)
    with pytest.raises(RuntimeError, match="Stopped before d1"):
        study([study.steps[0], out_of_budget])
    folder = study(study.steps[1:])  # Only what is missing is asked again.
    records = [json.loads(line) for line in (folder / "outputs.jsonl").read_text().splitlines()]
    assert len(records) == 6 and {r["http_status"] for r in records} == {200}
    assert [r["first_search_hit"] for r in records] == [True] * 3 + [None] * 3
    with pytest.raises(ValueError, match="complete"):
        study([])


def test_held_out_questions_need_a_freeze_and_a_current_server(study, monkeypatch):
    with pytest.raises(ValueError, match="require a freeze"):
        study([], split="heldout")
    monkeypatch.setattr("framecite.api.code_digests", lambda: {"agent.py": "older"})
    with pytest.raises(ValueError, match="restart it"):
        study([])


def test_unreviewed_development_questions_are_refused(study):
    study.cases.write_text(study.cases.read_text().replace('"reviewed": true', '"reviewed": false'))
    with pytest.raises(ValueError, match="Human annotation review"):
        study([])


def test_report_compares_systems_by_question_type(study):
    folder = study(study.steps)
    with pytest.raises(ValueError, match="No review"):
        review.report(folder)
    wrong = {"claims": "none", "facts": "0", "notes": "Wrong\ndiagram"}
    fill(folder, d1_transcript=wrong)
    review.report(folder)
    text = (folder / "report.md").read_text()

    def row(title, name):
        section = text.split(f"## {title}\n")[1]
        return next(line for line in section.splitlines() if line.startswith(f"| {name} |"))

    assert row("Answer quality", "visual") == "| visual | 0/1 (0%) | 1/1 (100%) | 1/1 (100%) |"
    assert row("Answer quality", "all") == "| all | 1/2 (50%) | 2/2 (100%) | 2/2 (100%) |"
    assert row("Citation support", "all") == "| all | 0/1 (0%) | 1/1 (100%) | 1/1 (100%) |"
    assert row("Citation precision", "all") == "| all | n/a | 1/1 (100%) | 1/1 (100%) |"
    assert "correct 1/1 (100%)" in row("Abstentions", "absent")
    assert "unnecessary 0/1 (0%)" in row("Abstentions", "visual")
    assert "12.5 s (n=1)" in row("Verification time", "visual")
    against = text.split("### agent against transcript")[1]
    assert "| visual | 1 | 0 | 0 | 0 |" in against and "p = 1.000" in against
    assert "| Claims with a cited frame | 0 | 0 | 1 |" in text
    assert "95% intervals over all questions: transcript 1% to 99%" in text
    assert "Development questions" in text and "agreement is unknown" in text
    assert "d1, transcript" in text and "Wrong diagram" in text


def test_second_reviewer_measures_agreement_and_final_file_decides(study):
    folder = study(study.steps)
    wrong = {"claims": "none", "facts": "0"}
    fill(folder)
    fill(folder, "review-2.csv", d1_agent=wrong)
    review.report(folder)
    text = (folder / "report.md").read_text()
    assert "Answer success: 83% agreement" in text and "settle these in review-final.csv" in text
    assert "| visual | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |" in text
    fill(folder, review.FINAL, d1_agent=wrong)
    review.report(folder)
    text = (folder / "report.md").read_text()
    assert "| visual | 1/1 (100%) | 1/1 (100%) | 0/1 (0%) |" in text
    assert "Answer success: 83% agreement" in text  # The final file is not a third opinion.


@pytest.mark.parametrize(
    "change, message",
    [
        ({"claims": ""}, "rate every claim"),
        ({"claims": "exact"}, "cannot be exact"),
        ({"facts": "2"}, "every required fact"),
        ({"misleading": ""}, "enter 0 or 1"),
        ({"seconds": "-1"}, "nonnegative"),
    ],
)
def test_incomplete_or_impossible_scores_are_refused(study, change, message):
    folder = study(study.steps)
    fill(folder, d1_transcript=change)
    with pytest.raises(ValueError, match=message):
        review.report(folder)


def test_failed_requests_count_as_failures_without_review(study):
    down = FrameCiteError("provider_error", "Provider failed", 502)
    folder = study([down, *study.steps[1:]])
    assert len(json.loads((folder / "review.json").read_text())["answers"]) == 5
    fill(folder)
    review.report(folder)
    text = (folder / "report.md").read_text()
    assert "| visual | 0/1 (0%) | 1/1 (100%) | 1/1 (100%) |" in text
    assert "| API errors | 1 | 0 | 0 |" in text and "(error): Provider failed" in text


def test_agreement_and_sign_test_match_known_values():
    raw, kappa = review.kappa([(1, 1)] * 20 + [(1, 0)] * 5 + [(0, 1)] * 10 + [(0, 0)] * 15)
    assert raw == 0.7 and round(kappa, 3) == 0.4
    assert review.kappa([(1, 1)] * 5) == (1.0, None)
    assert round(review.sign_test(8, 2), 4) == 0.1094 and review.sign_test(0, 0) == 1.0


def test_interval_matches_known_values():
    assert [round(x, 3) for x in review.interval(16, 20)] == [0.563, 0.943]
    assert [round(x, 3) for x in review.interval(20, 20)] == [0.832, 1.0]
    assert [round(x, 3) for x in review.interval(0, 20)] == [0.0, 0.168]


@pytest.mark.parametrize("name", ["candidates.json", "study-2/candidates.json"])
def test_candidates_match_the_study(name):
    path = Path(__file__).parents[1] / "evaluation" / name
    data = json.loads(path.read_text(encoding="utf-8"))
    held_out = Counter(c["category"] for c in data["cases"] if c["split"] == "heldout")
    assert held_out == dict.fromkeys(review.CATEGORIES, evaluation.HELD_OUT_PER_TYPE)
    ids = [c["id"] for c in data["cases"] + data.get("reserve", [])]
    assert len(set(ids)) == len(ids)


def test_long_gold_intervals_are_refused(study):
    # A 30-second section could never cover half of a much longer interval.
    study.cases.write_text(study.cases.read_text().replace('"end": 2', '"end": 46'))
    with pytest.raises(ValueError, match="within 45 seconds"):
        study([])


@pytest.fixture
def lecture(settings, store, retriever, video, monkeypatch, tmp_path):
    """One corpus lecture in the library, and a builder for the annotation page."""
    vid, _, path = video
    (path.parent / "input.json").write_text(json.dumps({"url": "https://youtu.be/abc?si=x"}))
    cue = {"start": 0, "end": 3, "text": "</script><b>An array"}
    (path.parent / "transcript.json").write_text(json.dumps([cue]))
    candidate = {"id": "d1", "split": "dev", "category": "spoken", "question": "Q?"}
    (tmp_path / "candidates.json").write_text(json.dumps({"cases": [candidate]}))
    app = create_app(settings, store, retriever, ScriptedProvider([]))
    client = contextlib.nullcontext(TestClient(app))
    monkeypatch.setattr(annotate.httpx, "Client", lambda **_: client)

    def build(*urls):
        corpus = {
            "videos": [
                {"corpus_id": f"L{i}", "title": f"Lecture {i}", "url": u}
                for i, u in enumerate(urls)
            ]
        }
        (tmp_path / "corpus.json").write_text(json.dumps(corpus))
        names = ("candidates.json", "corpus.json", "cases.jsonl", "out/page.html")
        annotate.build(*(tmp_path / name for name in names), API)
        page = (tmp_path / "out/page.html").read_text()
        assert page.count("</script>") == 2
        return json.loads(page.split('type="application/json">')[1].split("</script>")[0])

    build.video, build.folder = vid, tmp_path
    yield build
    app.state.ingestor.executor.shutdown()


def test_annotation_page_contains_lectures_and_earlier_work(lecture):
    data = lecture("https://www.youtube.com/watch?v=abc")
    assert [(v["id"], v["title"]) for v in data["videos"]] == [(lecture.video, "Lecture 0")]
    assert data["videos"][0]["cues"] == [[0, "</script><b>An array"]] and data["cases"] == []
    case = {"id": "d1", "split": "dev", "category": "spoken", "question": "Q?", "answerable": True}
    case |= {"video_ids": [lecture.video], "required_facts": ["f"], "reviewed": True}
    case["evidence"] = [{"video_id": lecture.video, "start": 0, "end": 2}]
    (lecture.folder / "cases.jsonl").write_text(json.dumps(case))
    assert lecture("https://www.youtube.com/watch?v=abc")["cases"] == [case]
    (lecture.folder / "cases.jsonl").write_text(json.dumps(case).replace(lecture.video, "gone"))
    with pytest.raises(ValueError, match="no longer in the library"):
        lecture("https://www.youtube.com/watch?v=abc")


def test_annotation_page_names_missing_lectures(lecture):
    with pytest.raises(ValueError, match="Lecture 1: https://youtu.be/other"):
        lecture("https://youtu.be/abc", "https://youtu.be/other")


def test_annotation_page_says_where_to_start_watching(lecture):
    path = lecture.folder / "candidates.json"
    case = json.loads(path.read_text())["cases"][0]
    path.write_text(json.dumps({"cases": [case | {"look": ["L0@12:30"]}]}))
    places = lecture("https://youtu.be/abc")["questions"][0]["look"]
    assert places == [{"video_id": lecture.video, "start": 750}]
    path.write_text(json.dumps({"cases": [case | {"look": ["L9@12:30"]}]}))
    with pytest.raises(ValueError, match="d1 names a lecture not in the corpus: L9"):
        lecture("https://youtu.be/abc")


def scored(stated=True, support="exact", misleading=False, facts=1, claims=1):
    return call(
        "submit_score",
        {
            "facts": [{"reason": "r", "stated": stated}] * facts,
            "claims": [{"reason": "Not shown", "support": support}] * claims,
            "misleading_reason": "",
            "misleading": misleading,
            "abstained": not facts,
        },
    )


def test_model_scores_a_run_without_seeing_the_system(study, settings, monkeypatch):
    monkeypatch.setattr(judge, "WORKERS", 1)
    folder = study(study.steps)
    packet = json.loads((folder / "review.json").read_text())
    steps = [scored() if a["facts"] else scored(facts=0, claims=0) for a in packet["answers"]]
    first = next(i for i, a in enumerate(packet["answers"]) if a["facts"])
    steps.insert(first, scored(facts=2))  # The wrong number of entries is asked for again.
    provider = ScriptedProvider(steps)
    assert judge.run(folder, settings, provider)[0] == 6
    sent = json.dumps(provider.messages)
    assert "Elements are contiguous" in sent and "multimodal_rag" not in sent
    assert judge.run(folder, settings, ScriptedProvider([]))[0] == 0  # Nothing is paid for twice.
    rows = list(csv.DictReader((folder / review.JUDGE).open()))
    # The speech-only answer cites no moment, so its claim cannot be exact.
    assert Counter(r["claims"] for r in rows) == {"exact": 2, "section": 1, "": 3}
    review.report(folder)
    text = (folder / "report.md").read_text()
    assert "Scored by an AI model, not by a person" in text and "| all | 2/2 (100%)" in text

    fill(folder, d1_agent={"claims": "none", "facts": "0"})  # A person's scores take over.
    table = "\n".join(judge.agreement(folder))
    assert "| Answer correct | 83% |" in table and "human wrong, model correct" in table
    review.report(folder)
    assert "Scored by an AI model" not in (folder / "report.md").read_text()


def test_a_run_can_cover_one_system(study):
    folder = study([study.steps[1], ABSENT], variants=["multimodal_rag"])
    fill(folder)
    review.report(folder)
    text = (folder / "report.md").read_text()
    assert "| Questions | multimodal_rag |" in text and "agent" not in text
