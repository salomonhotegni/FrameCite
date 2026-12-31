"""Blind human scoring: a packet that hides which system answered, and the report built from it."""

import csv
import json
import math
import random
import statistics
import uuid
from collections import Counter
from importlib.resources import files
from pathlib import Path

VARIANTS = ("transcript", "multimodal_rag", "agent")
CATEGORIES = ("spoken", "visual", "temporal", "cross_video", "absent")
FIELDS = ["review_id", "reviewer", "claims", "facts", "misleading", "abstained", "seconds", "notes"]
# How a reviewer rates one claim against its citation.
EXACT, SECTION, NONE = "exact", "section", "none"
FINAL = "review-final.csv"
JUDGE = "judge.csv"  # An AI model's scores. Used only where no person has scored the run.


def points(claim, sources):
    """The places a claim cites, without naming the kind of evidence behind each."""
    found = []
    for sid in claim["segment_ids"]:
        source = sources[sid]
        times = [f["time"] for f in claim["frames"] if f["segment_id"] == sid]
        if claim["quote_segment_id"] == sid:
            times.append(claim["quote_start"])
        place = {"video_id": source["video_id"], "title": source["title"]}
        place |= {"start": source["start"], "end": source["end"]}
        found += [place | {"at": time} for time in sorted(set(times)) or [None]]
    return found


def write_packet(folder, cases, records, videos, base_url, rng=None):
    """Write review.html for reviewers and key.json, which must stay with the study owner."""
    cases = {c["id"]: c for c in cases}
    answered = [r for r in records if r["http_status"] == 200]
    (rng or random.SystemRandom()).shuffle(answered)
    key, answers = {}, []
    for number, record in enumerate(answered, 1):
        review_id, case, output = f"R{number:03}", cases[record["id"]], record["output"]
        key[review_id] = {"id": record["id"], "variant": record["variant"]}
        sources = {s["segment_id"]: s for s in output["sources"]}
        answers.append(
            {
                "review_id": review_id,
                "question": case["question"],
                "answerable": case["answerable"],
                "facts": case["required_facts"],
                "gold": case["evidence"],
                "status": output["status"],
                "limitations": output["limitations"],
                "claims": [
                    {"text": c["text"], "quote": c["quote"], "points": points(c, sources)}
                    for c in output["claims"]
                ],
            }
        )
    packet = {
        "packet_id": uuid.uuid4().hex,
        "api": base_url,
        "videos": {i: {"title": v["title"], "url": v["url"]} for i, v in videos.items()},
        "answers": answers,
    }
    folder = Path(folder)
    (folder / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    (folder / "cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    # "<" is escaped so that no answer can close the script element that carries the data.
    data = json.dumps(packet).replace("<", "\\u003c")
    page = files("framecite").joinpath("review.html").read_text(encoding="utf-8")
    (folder / "review.html").write_text(page.replace("__PACKET__", data), encoding="utf-8")
    (folder / "review.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")


def read_reviews(folder, packet, pattern="review*.csv"):
    """Validated scores by answer, in file order, with the adjudicated file first."""
    answers = {a["review_id"]: a for a in packet["answers"]}
    paths = sorted(folder.glob(pattern), key=lambda p: (p.name != FINAL, p.name))
    if not paths:
        raise ValueError(f"No {pattern} files in this folder")
    reviews = {review_id: [] for review_id in answers}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if len({r["review_id"] for r in rows}) != len(rows):
            raise ValueError(f"{path.name}: an answer is scored twice")
        for row in rows:
            where = f"{path.name}, {row['review_id']}"
            if row["review_id"] not in answers:
                raise ValueError(f"{where}: unknown answer")
            answer = answers[row["review_id"]]
            claims, facts = row["claims"].split(), row["facts"].split()
            exact_allowed = [
                any(p["at"] is not None for p in c["points"]) for c in answer["claims"]
            ]
            if len(claims) != len(answer["claims"]) or set(claims) - {EXACT, SECTION, NONE}:
                raise ValueError(f"{where}: rate every claim as exact, section or none")
            if any(c == EXACT and not ok for c, ok in zip(claims, exact_allowed)):
                raise ValueError(f"{where}: a claim that cites only a section cannot be exact")
            if len(facts) != len(answer["facts"]) or set(facts) - {"0", "1"}:
                raise ValueError(f"{where}: score every required fact as 0 or 1")
            needed = ["misleading"] if answer["answerable"] else ["misleading", "abstained"]
            if any(row[field] not in {"0", "1"} for field in needed):
                raise ValueError(f"{where}: enter 0 or 1 for {' and '.join(needed)}")
            seconds = float(row["seconds"] or "nan")
            if not (math.isnan(seconds) or 0 <= seconds < math.inf):
                raise ValueError(f"{where}: seconds must be a nonnegative number")
            right = "0" not in facts if answer["answerable"] else row["abstained"] == "1"
            reviews[row["review_id"]].append(
                {
                    "file": path.name,
                    "claims": claims,
                    "pointed": sum(exact_allowed),
                    "facts": [int(f) for f in facts],
                    "success": right and row["misleading"] == "0",
                    "misleading": row["misleading"] == "1",
                    "abstained": row["abstained"] == "1",
                    "seconds": None if math.isnan(seconds) else seconds,
                    "notes": (row["notes"] or "").strip(),
                }
            )
    missing = [review_id for review_id, found in reviews.items() if not found]
    if missing:
        raise ValueError(f"{len(missing)} answers are not scored yet, starting with {missing[0]}")
    return reviews


def kappa(pairs):
    """Raw agreement and Cohen's kappa. Kappa is None when chance agreement is certain."""
    n = len(pairs)
    raw = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[k] * right[k] for k in left) / n**2
    return raw, None if chance == 1 else (raw - chance) / (1 - chance)


def sign_test(wins, losses):
    """Exact two-sided p-value for paired answers on which exactly one system succeeded."""
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def interval(part, whole):
    """Exact 95% (Clopper-Pearson) interval for a share."""

    def solve(k, goal):
        """The rate at which k or fewer successes have the probability `goal`."""
        low, high = 0.0, 1.0
        for _ in range(50):
            p = (low + high) / 2
            chance = sum(math.comb(whole, i) * p**i * (1 - p) ** (whole - i) for i in range(k + 1))
            low, high = (p, high) if chance > goal else (low, p)
        return low

    return (
        solve(part - 1, 0.975) if part else 0.0,
        solve(part, 0.025) if part < whole else 1.0,
    )


def ratio(part, whole):
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def middle(values, unit):
    values = [v for v in values if v is not None]
    return f"{statistics.median(values):.1f} {unit} (n={len(values)})" if values else "n/a"


def report(folder):
    folder = Path(folder)
    if not (folder / "review.json").is_file():
        raise ValueError("This run is not complete: run `framecite evaluate` again to finish it")
    load = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))  # noqa: E731
    key, cases, manifest = load("key.json"), load("cases.json"), load("run.json")
    variants = [v for v in VARIANTS if v in manifest.get("variants", VARIANTS)]
    by_model = (folder / JUDGE).is_file() and not any(folder.glob("review*.csv"))
    reviews = read_reviews(folder, load("review.json"), JUDGE if by_model else "review*.csv")
    records = {}
    for line in (folder / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[record["id"], record["variant"]] = record | {"score": None}
    for review_id, found in reviews.items():
        records[key[review_id]["id"], key[review_id]["variant"]]["score"] = found[0]
    rows = list(records.values())
    present = [c for c in CATEGORIES if any(r["category"] == c for r in rows)]

    def group(variant, category=None):
        return [r for r in rows if r["variant"] == variant and category in (None, r["category"])]

    def won(r):
        return bool(r["score"] and r["score"]["success"])  # An API error is a failed answer.

    def scores(found):
        return [r["score"] for r in found if r["score"]]

    def ratings(found):
        return [c for s in scores(found) for c in s["claims"]]

    def cost(found):
        return [r["output"]["usage"]["estimated_eur"] for r in found if r["score"]]

    def abstentions(found):
        absent = [r for r in found if r["category"] == "absent"]
        rest = [r for r in found if r["category"] != "absent"]
        good = sum(bool(r["score"] and r["score"]["abstained"]) for r in absent)
        needless = sum(r["output"].get("status") == "insufficient_evidence" for r in rest)
        parts = [f"correct {ratio(good, len(absent))}"] if absent else []
        return ", ".join(parts + ([f"unnecessary {ratio(needless, len(rest))}"] if rest else []))

    def mean_cost(found):
        paid = cost(found)
        return f"€{statistics.mean(paid):.4f} (n={len(paid)})" if paid else "n/a"

    def table(title, note, cell):
        names = [*present, "all"]
        lines = [f"## {title}", "", note, "", "| Questions | " + " | ".join(variants) + " |"]
        lines.append("|---" * (len(variants) + 1) + "|")
        for name in names:
            found = [group(v, None if name == "all" else name) for v in variants]
            lines.append(f"| {name} | " + " | ".join(cell(g) for g in found) + " |")
        return [*lines, ""]

    lines = [
        "# FrameCite evaluation",
        "",
        f"{len(cases)} {manifest['split']} questions, {len(rows)} answers, model "
        f"{manifest['model']}. The reviewer page does not say which system produced an answer.",
        "",
        "Groups are small, so the figures by question type are descriptive.",
        "",
    ]
    if by_model:
        lines += ["**Scored by an AI model, not by a person.**", ""]
    if manifest["split"] == "dev":
        lines += [
            "**Development questions: use these to refine the system, not to claim quality.**",
            "",
        ]
    lines += table(
        "Answer quality",
        "Every required fact is correct and nothing misleading changes the answer. For absent "
        "questions, the answer says that the videos do not cover it. API errors count as failures.",
        lambda g: ratio(sum(map(won, g)), len(g)),
    )
    ranges = []
    for variant in variants:
        found = group(variant)
        low, high = interval(sum(map(won, found)), len(found))
        ranges.append(f"{variant} {low:.0%} to {high:.0%}")
    lines += [f"95% intervals over all questions: {', '.join(ranges)}.", ""]
    lines += table(
        "Required facts covered",
        "Facts of failed requests count as missed.",
        lambda g: ratio(
            sum(sum(s["facts"]) for s in scores(g)),
            sum(len(cases[r["id"]]["required_facts"]) for r in g),
        ),
    )
    lines += table(
        "Citation support",
        "Claims that their cited section supports.",
        lambda g: ratio(sum(c != NONE for c in ratings(g)), len(ratings(g))),
    )
    lines += table(
        "Citation precision",
        "Among claims that cite an exact moment (a quote or a frame), those supported at that "
        "moment and not only elsewhere in the section.",
        lambda g: ratio(ratings(g).count(EXACT), sum(s["pointed"] for s in scores(g))),
    )
    lines += table(
        "Abstentions",
        "Correct: declined an absent question. Unnecessary: declined an answerable one.",
        abstentions,
    )
    lines += table(
        "Verification time",
        "Median time a reviewer needed to check one answer that makes claims.",
        lambda g: middle([s["seconds"] for s in scores(g) if s["claims"]], "s"),
    )
    lines += table("Cost", "Mean estimated cost of a completed request.", mean_cost)
    lines += table(
        "First search",
        "One of the sections from the first search covers at least half of a gold interval.",
        lambda g: ratio(
            sum(r["first_search_hit"] is True for r in g),
            sum(r["first_search_hit"] is not None for r in g),
        ),
    )

    others = [v for v in variants if v != "agent"] if "agent" in variants else []
    if others:
        lines += ["## When the agent earns its cost", ""]
        lines.append(
            "Answers to the same question compared in pairs. The last column is the extra cost of "
            "the agent for each additional correct answer."
        )
    for other in others:
        lines += ["", f"### agent against {other}", ""]
        lines += [
            "| Questions | Only agent right | Only other right | Both | Neither | Extra cost |"
        ]
        lines.append("|---" * 6 + "|")
        for name in [*present, "all"]:
            chosen = None if name == "all" else name
            pairs = [(won(r), won(records[r["id"], other])) for r in group("agent", chosen)]
            count = Counter(pairs)
            wins, losses = count[True, False], count[False, True]
            extra = sum(cost(group("agent", chosen))) - sum(cost(group(other, chosen)))
            price = f"€{extra / (wins - losses):.4f}" if wins > losses else "no gain"
            lines.append(
                f"| {name} | {wins} | {losses} | {count[True, True]} | {count[False, False]} "
                f"| {price} |"
            )
        lines += ["", f"Exact sign test over all questions: p = {sign_test(wins, losses):.3f}."]

    lines += ["", "## Evidence, speed and errors", ""]
    lines += ["| Measure | " + " | ".join(variants) + " |", "|---" * (len(variants) + 1) + "|"]
    groups = [group(v) for v in variants]
    kinds = [
        Counter(c["evidence"] for r in g if r["score"] for c in r["output"]["claims"])
        for g in groups
    ]
    usage = [[r["output"]["usage"] for r in g if r["score"]] for g in groups]
    slow = [sorted(u["latency_seconds"] for u in found) for found in usage]
    measures = {
        "Claims with a verified quote": [str(k["quote"]) for k in kinds],
        "Claims with a cited frame": [str(k["frame"]) for k in kinds],
        "Claims citing only a section": [str(k["segment"]) for k in kinds],
        "Median answer time": [middle(s, "s") for s in slow],
        "95th percentile answer time": [
            f"{s[math.ceil(0.95 * len(s)) - 1]:.1f} s" if s else "n/a" for s in slow
        ],
        "Mean model calls": [
            f"{statistics.mean(u['model_calls'] for u in found):.1f}" if found else "n/a"
            for found in usage
        ],
        "API errors": [str(sum(r["score"] is None for r in g)) for g in groups],
    }
    lines += [f"| {name} | " + " | ".join(cells) + " |" for name, cells in measures.items()]

    lines += ["", "## Targets", ""]
    for variant, found in zip(variants, groups):
        answerable = [r for r in found if r["category"] != "absent"]
        absent = [r for r in found if r["category"] == "absent"]
        checks = {
            "80% of answerable questions": (sum(map(won, answerable)), len(answerable), 0.8),
            "90% of claims supported": (
                sum(c != NONE for c in ratings(found)),
                len(ratings(found)),
                0.9,
            ),
            "3 of 4 correct abstentions": (
                sum(bool(r["score"] and r["score"]["abstained"]) for r in absent),
                len(absent),
                0.75,
            ),
        }
        lines.append(
            f"- {variant}: "
            + "; ".join(
                f"{name} {'met' if whole and part / whole >= goal else 'missed'} "
                f"({ratio(part, whole)})"
                for name, (part, whole, goal) in checks.items()
            )
        )

    lines += ["", "## Reviewer agreement", ""]
    # An adjudicated score was written with the others in view, so it is not an independent rating.
    independent = {i: [s for s in found if s["file"] != FINAL] for i, found in reviews.items()}
    twice = {i: found[:2] for i, found in independent.items() if len(found) > 1}
    if twice:
        compared = {
            "Answer success": [(a["success"], b["success"]) for a, b in twice.values()],
            "Claim support": [
                (x != NONE, y != NONE)
                for a, b in twice.values()
                for x, y in zip(a["claims"], b["claims"])
            ],
        }
        lines += [
            f"{len(twice)} of {len(reviews)} answers were scored independently by two people.",
            "",
        ]
        for name, pairs in compared.items():
            if pairs:
                raw, value = kappa(pairs)
                shown = "undefined, only one rating used" if value is None else f"{value:.2f}"
                lines.append(
                    f"- {name}: {raw:.0%} agreement, Cohen's kappa {shown} (n={len(pairs)})"
                )
        split = [i for i, (a, b) in twice.items() if a["success"] != b["success"]]
        if split:
            lines.append(f"- Different verdicts, settle these in {FINAL}: {', '.join(split)}")
    else:
        who = "an AI model" if by_model else "one person"
        lines.append(f"Each answer was scored by {who}, so agreement is unknown.")

    lines += ["", "## Failed answers", ""]
    if all(map(won, rows)):
        lines.append("None.")
    names = {(k["id"], k["variant"]): review_id for review_id, k in key.items()}
    for r in rows:
        if won(r):
            continue
        reason = r["score"]["notes"] if r["score"] else r["output"].get("error", {}).get("message")
        reason = " ".join((reason or "no note").split())
        review_id = names.get((r["id"], r["variant"]), "error")
        lines.append(f"- {r['id']}, {r['variant']} ({review_id}): {reason}")
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
