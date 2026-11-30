"""Host-side check that a beat's prose only names things its own source units contain.

Pure and model-free. It reports numbers, capitalised terms and quoted terms found in a
beat's prose that are absent from that beat's own source text. The words are the model's
own output, never book text, so they are safe to hand back as retry feedback.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

PROSE_FIELDS = ("meaning", "qualification", "causal_link")
_BEAT_ID = re.compile(r"beat-\d+")
_NUMBER = re.compile(r"\d[\d,.]*\d|\d")
_CAPITALISED = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b")
_QUOTED = re.compile(r'"([^"]{3,60})"|\u201c([^\u201d]{3,60})\u201d')

MAX_TERMS_PER_BEAT = 12


def ungrounded_terms(prose: Mapping[str, str], own_text: str) -> list[str]:
    """Return distinct prose terms (in order of appearance) missing from own_text."""
    own = own_text.lower()
    found: list[str] = []
    for field in PROSE_FIELDS:
        text = _BEAT_ID.sub("", prose.get(field, ""))
        values = list(_NUMBER.findall(text))
        values += _CAPITALISED.findall(text)
        values += [a or c for a, c in _QUOTED.findall(text)]
        for value in values:
            if value.lower() not in own and value not in found:
                found.append(value)
    return found[:MAX_TERMS_PER_BEAT]


def ungrounded_by_beat(
    beats: Sequence[Mapping[str, str]], own_text_by_beat: Mapping[str, str]
) -> dict[str, list[str]]:
    """Map beat_id to its ungrounded terms, omitting beats that are clean."""
    result: dict[str, list[str]] = {}
    for beat in beats:
        terms = ungrounded_terms(beat, own_text_by_beat.get(beat["beat_id"], ""))
        if terms:
            result[beat["beat_id"]] = terms
    return result


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def chunk_argument(argument: str, own_texts: str | Sequence[str]) -> str:
    """Keep only the argument sentences that every given own text supports.

    The chapter argument is shared context for every reconcile chunk. A small model copies
    terms from it into beats whose units never mention them, which the grounding check then
    rejects every time. A sentence stays only when each beat's own units contain every term
    it names, so no beat can copy a term from a sibling beat in the same chunk.
    """
    texts = [own_texts] if isinstance(own_texts, str) else list(own_texts)
    if not texts:
        return ""
    kept = [
        sentence
        for sentence in _SENTENCE_BREAK.split(argument.strip())
        if sentence and all(not ungrounded_terms({"meaning": sentence}, text) for text in texts)
    ]
    return " ".join(kept)


def repair_request(
    offending: Mapping[str, Sequence[str]],
) -> dict[str, object]:
    """Bounded retry feedback: which beats and which words, nothing else."""
    return {
        "reason": "UNGROUNDED_PROSE",
        "message": "hybrid beat prose names terms outside its own units",
        "beats": {bid: list(words) for bid, words in offending.items()},
    }
