"""The evaluation: running every system, hiding which one answered, and scoring."""

import contextlib
import csv
import json
import random

import pytest
from conftest import ScriptedProvider, call
from fastapi.testclient import TestClient

from framecite import evaluation, review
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
        answer(segment, frame_ids=["F7"]),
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
