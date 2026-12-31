"""Freeze reviewed annotations and run every system on the same questions.

`review.py` turns the outputs into a blind packet and the scored packet into a report.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field

from .agent import COMPLETE, SYSTEM, TOOLS
from .review import CATEGORIES, VARIANTS, write_packet
from .schema import StrictModel

# A retrieved section lasts 30 seconds and must cover half of a gold interval to count as found.
MAX_GOLD_SECONDS = 45
HELD_OUT_PER_TYPE = 4
# These say nothing about answer quality, so the run stops and can be resumed.
STOP = {
    "budget_exhausted",
    "provider_auth",
    "provider_quota",
    "provider_rate_limited",
    "provider_unconfigured",
}


class GoldInterval(StrictModel):
    video_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class Case(StrictModel):
    id: str
    split: Literal["dev", "heldout"]
    category: Literal["spoken", "visual", "temporal", "cross_video", "absent"]
    question: str
    video_ids: list[str] = Field(min_length=1)
    required_facts: list[str]
    evidence: list[GoldInterval]
    answerable: bool
    reviewed: bool = False


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_digests():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def load(cases_path):
    lines = Path(cases_path).read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines if line.strip()]


def check(case):
    if not case.reviewed:
        raise ValueError(f"Human annotation review required: {case.id}")
    if case.answerable and (not case.required_facts or not case.evidence):
        raise ValueError("Answerable cases require facts and evidence intervals")
    if not case.answerable and (case.required_facts or case.evidence):
        raise ValueError("Absent-answer cases must not contain supporting facts or intervals")
    if case.answerable == (case.category == "absent"):
        raise ValueError("Only absent cases may be unanswerable")
    if case.category == "cross_video" and len({e.video_id for e in case.evidence}) < 2:
        raise ValueError("Cross-video cases require evidence from two videos")
    if case.category == "temporal" and len(case.evidence) < 2:
        raise ValueError("Temporal cases require evidence of two stages")
    for interval in case.evidence:
        if interval.end <= interval.start or interval.video_id not in case.video_ids:
            raise ValueError("Invalid gold evidence interval")
        if interval.end - interval.start > MAX_GOLD_SECONDS:
            raise ValueError(f"{case.id}: keep gold intervals within {MAX_GOLD_SECONDS} seconds")


def freeze(cases_path, output, settings):
    cases = load(cases_path)
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Case IDs must be unique")
    if len({c.question.strip().casefold() for c in cases}) != len(cases):
        raise ValueError("Questions must be unique across development and held-out cases")
    held_out = Counter(c.category for c in cases if c.split == "heldout")
    if held_out != dict.fromkeys(CATEGORIES, HELD_OUT_PER_TYPE):
        raise ValueError(
            f"Expected {HELD_OUT_PER_TYPE} held-out questions of each type, found "
            + ", ".join(f"{held_out[c]} {c}" for c in CATEGORIES)
        )
    for case in cases:
        check(case)
    lock = {
        "cases_sha256": digest(cases_path),
        "prompt_sha256": hashlib.sha256(
            (SYSTEM + COMPLETE + json.dumps(TOOLS, sort_keys=True)).encode()
        ).hexdigest(),
        "settings": settings.model_dump(mode="json"),
        "configuration_sha256": settings.fingerprint(),
        "status": "frozen",
    }
    lock["code_sha256"] = code_digests()
    Path(output).write_text(json.dumps(lock, indent=2), encoding="utf-8")


def first_search(client, base_url, body, case):
    """Whether the first search returned a segment covering half of a gold interval."""
    trace_id = body.get("trace_id") or body.get("error", {}).get("trace_id")
    if not case.answerable or not trace_id:
        return None
    events = client.get(f"{base_url}/traces/{trace_id}").raise_for_status().json()
    found = next((e["segment_ids"] for e in events if e["event"] == "search"), None)
    if found is None:
        return None
    intervals = {}
    for video_id in {sid.rsplit("-", 1)[0] for sid in found}:
        segments = client.get(f"{base_url}/videos/{video_id}/segments").raise_for_status().json()
        intervals |= {s["id"]: s for s in segments}
    return any(
        s["video_id"] == gold.video_id
        and min(s["end"], gold.end) - max(s["start"], gold.start) >= (gold.end - gold.start) / 2
        for s in (intervals[sid] for sid in found)
        for gold in case.evidence
    )


def run(cases_path, frozen_path, output, base_url, split="heldout", variants=VARIANTS):
    """Ask every question once per system. A stopped run continues where it ended."""
    lock = None
    if frozen_path:
        lock = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
        if digest(cases_path) != lock["cases_sha256"]:
            raise ValueError("Annotations changed after freeze")
        if code_digests() != lock["code_sha256"]:
            raise ValueError("Code changed after freeze")
    elif split == "heldout":
        raise ValueError("Held-out questions require a freeze file")
    cases = [c for c in load(cases_path) if c.split == split]
    if not cases:
        raise ValueError(f"No {split} cases")
    for case in cases:
        check(case)
    destination = Path(output)
    outputs = destination / "outputs.jsonl"
    with httpx.Client(timeout=130, trust_env=False) as client:
        health = client.get(base_url + "/health").raise_for_status().json()
        if lock and health["model"] != lock["settings"]["model"]:
            raise ValueError("Serving model differs from frozen configuration")
        if lock and health["configuration_sha256"] != lock["configuration_sha256"]:
            raise ValueError("Serving settings differ from frozen configuration")
        if health["code_sha256"] != code_digests():
            raise ValueError("The server runs different code: restart it, then try again")
        manifest = {
            "split": split,
            "variants": list(variants),
            "cases_sha256": digest(cases_path),
            "model": health["model"],
            "answer_model": health["answer_model"],
            "configuration_sha256": health["configuration_sha256"],
            "code_sha256": code_digests(),
            "freeze": lock,
        }
        if destination.exists():
            started = destination / "run.json"
            if not started.is_file() or json.loads(started.read_text("utf-8")) != manifest:
                raise ValueError("The output folder belongs to a different run")
            if (destination / "review.json").exists():
                raise ValueError("This run is complete")
        else:
            destination.mkdir(parents=True)
            (destination / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        records = []
        if outputs.exists():
            records = [json.loads(line) for line in outputs.read_text("utf-8").splitlines()]
        done = {(r["id"], r["variant"]) for r in records}
        for case in cases:
            for variant in variants:
                if (case.id, variant) in done:
                    continue
                response = client.post(
                    base_url + "/ask",
                    json={
                        "question": case.question,
                        "video_ids": case.video_ids,
                        "variant": variant,
                        "save": False,
                    },
                )
                body = response.json()
                error = body.get("error", {})
                if error.get("code") in STOP:
                    raise RuntimeError(
                        f"Stopped before {case.id}: {error['message']}. "
                        "Run the same command again to continue."
                    )
                record = {
                    "id": case.id,
                    "category": case.category,
                    "variant": variant,
                    "http_status": response.status_code,
                    "first_search_hit": first_search(client, base_url, body, case),
                    "output": body,
                }
                records.append(record)
                with outputs.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
        videos = {
            vid: client.get(f"{base_url}/videos/{vid}").raise_for_status().json()
            for vid in sorted({v for c in cases for v in c.video_ids})
        }
    write_packet(destination, [c.model_dump() for c in cases], records, videos, base_url)
