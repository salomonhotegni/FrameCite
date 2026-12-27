"""Freeze reviewed annotations, run systems, and aggregate human scoring."""

import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field

from .agent import SYSTEM, TOOLS
from .schema import StrictModel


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


def freeze(cases_path, output, settings):
    cases = [
        Case.model_validate(json.loads(line))
        for line in Path(cases_path).read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Case IDs must be unique")
    if len({c.question.strip().casefold() for c in cases}) != len(cases):
        raise ValueError("Questions must be unique across development and held-out cases")
    if sum(c.split == "dev" for c in cases) != 20 or sum(c.split == "heldout" for c in cases) != 40:
        raise ValueError("Expected 20 dev and 40 held-out cases")
    for case in cases:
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
    from collections import Counter

    expected = {"spoken": 8, "visual": 8, "temporal": 8, "cross_video": 8, "absent": 8}
    if Counter(c.category for c in cases if c.split == "heldout") != expected:
        raise ValueError("Held-out category counts must be eight each")
    lock = {
        "cases_sha256": digest(cases_path),
        "prompt_sha256": hashlib.sha256(
            (SYSTEM + json.dumps(TOOLS, sort_keys=True)).encode()
        ).hexdigest(),
        "settings": settings.model_dump(mode="json"),
        "configuration_sha256": settings.fingerprint(),
        "status": "frozen",
    }
    code_dir = Path(__file__).parent
    lock["code_sha256"] = {p.name: digest(p) for p in sorted(code_dir.glob("*.py"))}
    Path(output).write_text(json.dumps(lock, indent=2), encoding="utf-8")


def run(cases_path, frozen_path, output, base_url):
    lock = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    if digest(cases_path) != lock["cases_sha256"]:
        raise ValueError("Annotations changed after freeze")
    for name, value in lock["code_sha256"].items():
        if digest(Path(__file__).parent / name) != value:
            raise ValueError("Code changed after freeze")
    cases = [
        Case.model_validate(json.loads(line))
        for line in Path(cases_path).read_text(encoding="utf-8").splitlines()
        if line
    ]
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    with httpx.Client(timeout=130, trust_env=False) as client:
        health = client.get(base_url + "/health").raise_for_status().json()
        if health["model"] != lock["settings"]["model"]:
            raise ValueError("Serving model differs from frozen configuration")
        if health["configuration_sha256"] != lock["configuration_sha256"]:
            raise ValueError("Serving settings differ from frozen configuration")
        for case in cases:
            if case.split != "heldout":
                continue
            for variant in ("transcript", "multimodal_rag", "agent"):
                response = client.post(
                    base_url + "/ask",
                    json={
                        "question": case.question,
                        "video_ids": case.video_ids,
                        "variant": variant,
                        "save": False,
                    },
                )
                record = {
                    "id": case.id,
                    "category": case.category,
                    "variant": variant,
                    "http_status": response.status_code,
                    "output": response.json(),
                }
                records.append(record)
                with (destination / "outputs.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
    fields = [
        "id",
        "category",
        "variant",
        "answer_success",
        "cited_claims",
        "supported_claims",
        "required_facts",
        "covered_facts",
        "correct_abstention",
        "retrieval_hit_at_5",
        "notes",
    ]
    with (destination / "review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record[key] for key in ("id", "category", "variant")})
    (destination / "freeze.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


def report(folder):
    folder = Path(folder)
    with (folder / "review.csv").open(encoding="utf-8") as f:
        reviews = list(csv.DictReader(f))
    outputs = [
        json.loads(line)
        for line in (folder / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    lines = ["# FrameCite evaluation", "", "Human-reviewed descriptive results; small samples.", ""]
    expected_keys = {(r["id"], r["variant"]) for r in outputs}
    if (
        len(reviews) != len(expected_keys)
        or {(r["id"], r["variant"]) for r in reviews} != expected_keys
    ):
        raise ValueError("Review rows must match every output exactly once")
    for row in reviews:
        if row["answer_success"] not in {"0", "1"}:
            raise ValueError("Complete every review row before generating quality metrics")
        for field in ("cited_claims", "supported_claims", "required_facts", "covered_facts"):
            if not row[field].isdigit():
                raise ValueError(f"Enter a nonnegative count for {field}")
        if int(row["supported_claims"]) > int(row["cited_claims"]) or int(
            row["covered_facts"]
        ) > int(row["required_facts"]):
            raise ValueError("Supported/covered counts cannot exceed total counts")
        if row["category"] == "absent" and row["correct_abstention"] not in {"0", "1"}:
            raise ValueError("Score abstention for every absent case")
        if row["category"] != "absent" and row["retrieval_hit_at_5"] not in {"0", "1"}:
            raise ValueError("Score retrieval for every answerable case")
    for variant in ("transcript", "multimodal_rag", "agent"):
        rows = [r for r in reviews if r["variant"] == variant]
        if not rows or any(not r["answer_success"] for r in rows):
            raise ValueError("Complete every review row before generating quality metrics")
        lines.append(f"## {variant}")
        for category in ("spoken", "visual", "temporal", "cross_video", "absent"):
            group = [r for r in rows if r["category"] == category]
            score = sum(int(r["answer_success"]) for r in group)
            lines.append(f"- {category}: {score}/{len(group)} successful answers")
        total = sum(int(r["cited_claims"] or 0) for r in rows)
        supported = sum(int(r["supported_claims"] or 0) for r in rows)
        lines.append(f"- Supported citations: {supported}/{total}")
        answerable = [r for r in rows if r["category"] != "absent"]
        success = sum(int(r["answer_success"]) for r in answerable)
        retrieved = sum(int(r["retrieval_hit_at_5"]) for r in answerable)
        lines.append(
            f"- Answerable success: {success}/{len(answerable)}; 80% target: {'met' if answerable and success / len(answerable) >= 0.8 else 'missed'}"
        )
        lines.append(f"- First-search evidence hit@5: {retrieved}/{len(answerable)}")
        lines.append(
            f"- 90% supported-citation target: {'met' if total and supported / total >= 0.9 else 'missed'}"
        )
        facts = sum(int(r["required_facts"] or 0) for r in rows)
        covered = sum(int(r["covered_facts"] or 0) for r in rows)
        lines.append(f"- Required fact coverage: {covered}/{facts}")
        absent = [r for r in rows if r["category"] == "absent"]
        lines.append(
            f"- Correct abstention: {sum(int(r['correct_abstention'] or 0) for r in absent)}/{len(absent)}"
        )
        usages = [
            r["output"]["usage"]
            for r in outputs
            if r["variant"] == variant and "usage" in r["output"]
        ]
        if usages:
            latencies = sorted(u["latency_seconds"] for u in usages)
            import math

            lines.append(
                f"- Successful-request latency: median {statistics.median(latencies):.2f}s; p95 {latencies[math.ceil(0.95 * len(latencies)) - 1]:.2f}s"
            )
            lines.append(
                f"- Successful-request mean cost: EUR {statistics.mean(u['estimated_eur'] for u in usages):.4f}"
            )
            lines.append(
                f"- Mean provider attempts: {statistics.mean(u['model_calls'] for u in usages):.2f}"
            )
        lines.append(
            f"- API errors: {sum(r['http_status'] != 200 for r in outputs if r['variant'] == variant)}"
        )
        lines.append("")
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
