"""Transcript access: cue lookup, verbatim-quote verification and subtitle export."""

import json
import re
from typing import NamedTuple

from .retrieval import words
from .schema import Cue

MIN_QUOTE_WORDS = 3
MIN_PARTIAL_WORDS = 6  # Shorter shared runs are often coincidence.
MAX_QUOTE_WORDS = 40


def load_cues(folder):
    path = folder / "transcript.json"
    if not path.is_file():
        return []
    return [Cue.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


class Quote(NamedTuple):
    text: str  # The transcript's own words, never the model's version of them.
    start: float
    end: float
    matched: int  # Consecutive words shared with the requested quote.
    exact: bool


def find_quote(quote, cues, start, end):
    """Find what was really said inside an interval for a quote submitted by the model.

    Matching ignores case and punctuation but never word order or missing words. If only part of
    the quote matches, a long enough run is widened to its sentence and returned instead, so a
    paraphrase is replaced by the spoken words or dropped.
    """
    target = words(quote)
    inside = [c for c in cues if c.start < end and c.end > start]
    spoken = [(m, cue) for cue in inside for m in re.finditer(r"\w+", cue.text)]
    first, matched = _longest_run(target, [m.group().lower() for m, _ in spoken])
    exact = matched == len(target)
    if matched < (MIN_QUOTE_WORDS if exact else MIN_PARTIAL_WORDS):
        return None
    last = first + matched - 1

    def closing(i):
        """Sentence-ending punctuation right after a word, or None."""
        match, cue = spoken[i]
        return re.match(r"[^\w\s]*[.?!][^\w\s]*(?=\s|$)", cue.text[match.end() :])

    if not exact:
        left, right = first, last
        while left > 0 and not closing(left - 1):
            left -= 1
        while right < len(spoken) - 1 and not closing(right):
            right += 1
        if right - left < MAX_QUOTE_WORDS:
            first, last = left, right
    if last - first >= MAX_QUOTE_WORDS:
        limit = first + MAX_QUOTE_WORDS
        ends = [i for i in range(first + MIN_QUOTE_WORDS - 1, limit) if closing(i)]
        last = ends[-1] if ends else limit - 1

    (opening, begin), (final, finish) = spoken[first], spoken[last]
    stop = final.end() + (len(mark.group()) if (mark := closing(last)) else 0)
    if begin is finish:
        text = begin.text[opening.start() : stop]
    else:
        between = [c.text for c in inside[inside.index(begin) + 1 : inside.index(finish)]]
        text = " ".join([begin.text[opening.start() :], *between, finish.text[:stop]])
    text = " ".join(text.split())
    return Quote(text, max(start, begin.start), min(end, finish.end), matched, exact)


def _longest_run(target, stream):
    """Start in stream and length of the longest run of words shared with target."""
    best, at, previous = 0, 0, [0] * (len(stream) + 1)
    for word in target:
        current = [0] * (len(stream) + 1)
        for i, other in enumerate(stream, 1):
            if word == other:
                current[i] = previous[i - 1] + 1
                if current[i] > best:
                    best, at = current[i], i - current[i]
        previous = current
    return at, best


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
