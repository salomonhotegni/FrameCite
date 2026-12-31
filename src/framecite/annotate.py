"""A page on which a person checks candidate questions against the original videos.

It proposes no answers: facts and times must come from the person, not from the system under test.
A candidate may only say where to start watching.
"""

import json
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from .evaluation import MAX_GOLD_SECONDS, load


def youtube_id(url):
    parts = urlsplit(url or "")
    if parts.hostname == "youtu.be":
        return parts.path.strip("/")
    if parts.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return parse_qs(parts.query).get("v", [None])[0]
    return None


def starts(candidate, videos):
    """Where to start watching: "corpus-id@12:30" becomes a library video and seconds."""
    for place in candidate.get("look", []):
        lecture, _, at = place.partition("@")
        if lecture not in videos:
            raise ValueError(f"{candidate['id']} names a lecture not in the corpus: {lecture}")
        minutes, seconds = at.split(":")
        yield {"video_id": videos[lecture], "start": int(minutes) * 60 + int(seconds)}


def corpus_videos(client, base_url, corpus, cases):
    """The library copy of each corpus lecture, in corpus order, with its transcript."""
    used = {vid for case in cases for vid in case.video_ids}
    copies = {}
    for video in client.get(base_url + "/videos").raise_for_status().json():
        if video["state"] == "ready":
            url = client.get(f"{base_url}/videos/{video['id']}").raise_for_status().json()["url"]
            copies.setdefault(youtube_id(url), []).append(video)
    copies.pop(None, None)
    missing = [entry for entry in corpus if youtube_id(entry["url"]) not in copies]
    if missing:
        raise ValueError(
            "Add these videos to FrameCite first and wait until they are ready:\n"
            + "\n".join(f"  {entry['title']}: {entry['url']}" for entry in missing)
        )
    found = []
    for entry in corpus:
        # Checked questions name one copy. Without any, the newest is as good as another.
        same = copies[youtube_id(entry["url"])]
        video = next((v for v in same if v["id"] in used), same[0])
        cues = client.get(f"{base_url}/videos/{video['id']}/transcript").raise_for_status().json()
        found.append(
            {
                "id": video["id"],
                "title": entry["title"],
                "url": entry["url"],
                "duration": video["duration"],
                "cues": [[c["start"], c["text"]] for c in cues],
            }
        )
    if unknown := used - {v["id"] for v in found}:
        raise ValueError(
            "Checked questions refer to videos that are no longer in the library: "
            + ", ".join(sorted(unknown))
        )
    return found


def build(candidates_path, corpus_path, cases_path, output, base_url):
    candidates = json.loads(Path(candidates_path).read_text(encoding="utf-8"))["cases"]
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))["videos"]
    cases = load(cases_path) if Path(cases_path).exists() else []
    if unknown := {c.id for c in cases} - {c["id"] for c in candidates}:
        raise ValueError(f"Not among the candidate questions: {', '.join(sorted(unknown))}")
    with httpx.Client(timeout=60, trust_env=False) as client:
        videos = corpus_videos(client, base_url, corpus, cases)
    ids = {entry.get("corpus_id"): v["id"] for entry, v in zip(corpus, videos, strict=True)}
    fields = ("id", "split", "category", "question")
    data = {
        "api": base_url,
        "max_seconds": MAX_GOLD_SECONDS,
        "videos": videos,
        "questions": [
            {field: c[field] for field in fields} | {"look": list(starts(c, ids))}
            for c in candidates
        ],
        "cases": [c.model_dump() for c in cases],
    }
    # "<" is escaped so that no transcript can close the script element that carries the data.
    text = json.dumps(data).replace("<", "\\u003c")
    page = files("framecite").joinpath("annotate.html").read_text(encoding="utf-8")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(page.replace("__DATA__", text), encoding="utf-8")
