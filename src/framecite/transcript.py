"""Transcript access: cue lookup, verbatim-quote verification and subtitle export."""

import json

from .retrieval import words
from .schema import Cue

MIN_QUOTE_WORDS = 3


def load_cues(folder):
    path = folder / "transcript.json"
    if not path.is_file():
        return []
    return [Cue.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def locate_quote(quote, cues, start, end):
    """Return the (start, end) of a verbatim quote inside an interval, or None.

    Matching ignores case and punctuation but never word order or missing words, so a
    paraphrase cannot be presented as a quotation.
    """
    target = words(quote)
    if len(target) < MIN_QUOTE_WORDS:
        return None
    inside = [c for c in cues if c.start < end and c.end > start]
    stream = [(word, cue) for cue in inside for word in words(cue.text)]
    for i in range(len(stream) - len(target) + 1):
        if all(stream[i + j][0] == word for j, word in enumerate(target)):
            first, last = stream[i][1], stream[i + len(target) - 1][1]
            return max(start, first.start), min(end, last.end)
    return None


def best_cue(query, cues, start, end):
    """The cue in an interval sharing the most distinct query words, if any."""
    wanted = {w for w in words(query) if len(w) > 2}
    best, score = None, 0
    for cue in cues:
        if cue.start < end and cue.end > start:
            overlap = len(wanted & set(words(cue.text)))
            if overlap > score:
                best, score = cue, overlap
    return best


def _stamp(seconds, separator):
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{millis:03}"


def export(cues, kind):
    if kind == "txt":
        return "\n".join(c.text for c in cues) + "\n"
    if kind == "srt":
        return "\n".join(
            f"{i}\n{_stamp(c.start, ',')} --> {_stamp(c.end, ',')}\n{c.text}\n"
            for i, c in enumerate(cues, 1)
        )
    return "WEBVTT\n\n" + "\n".join(
        f"{_stamp(c.start, '.')} --> {_stamp(c.end, '.')}\n{c.text}\n" for c in cues
    )
