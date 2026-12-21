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
ISSUE_CODES = (
    "REPEATED_SENTENCE",
    "INCOMPLETE_PROSE",
    "UNSUPPORTED_CAUSE",
    "UNTESTED_CLAIM",
    "OUTCOME_REVERSED",
    "UNSUPPORTED_CONTRADICTION",
    "UNSUPPORTED_RESOLUTION",
    "COPIED_DISPUTE",
)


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


# Conservative English conflict signals. A match warrants repair or review. Absence of a
# match is never a semantic attestation. Compare against original text, not generated context.
_WORDS = re.compile(r"[^\W_]+")
_UNTESTED = re.compile(
    r"\b(?:untested|unexamined|unverified|not (?:yet )?(?:test(?:ed)?|establish(?:ed)?|"
    r"confirm(?:ed)?|examine(?:d)?|evaluat(?:e|ed))|never (?:tested|examined))\b"
)
_TENTATIVE = re.compile(
    r"\b(?:whether|might|may|could|would|if|unclear|unknown|further testing|"
    r"needed|needs|remains to be|proposed|suggested|should have|not determine|not show)\b"
)
_ASSERTED = re.compile(
    r"\b(?:tested|testing|established|confirmed|demonstrated|proved|caused|evaluated|"
    r"was responsible for|led to|resulted in|was the cause)\b"
)
_DENIAL = re.compile(
    r"\b(?:not (?:the |a )?(?:cause|reason|responsible)|did not cause|"
    r"was ruled out|is ruled out|ruled out|unrelated to|had no (?:effect|impact))\b"
)
_STOP = frozenset(
    [
        "the",
        "and",
        "for",
        "this",
        "that",
        "was",
        "were",
        "which",
        "these",
        "those",
        "when",
        "with",
        "into",
        "would",
        "could",
        "had",
        "have",
        "has",
        "did",
        "not",
        "after",
        "before",
        "then",
        "from",
        "they",
        "same",
        "only",
        "also",
        "each",
        "their",
        "whether",
        "than",
        "how",
        "result",
        "results",
        "condition",
        "conditions",
        "tested",
        "untested",
        "remained",
        "stayed",
        "been",
        "again",
        "different",
        "tests",
        "testing",
        "test",
        "establish",
        "confirm",
    ]
)
_OPPOSITES = (
    (
        r"move[ds]?|was moving|started moving|turn(?:ed|s)?|rotat(?:e[ds]?|ing)|spun|spins?",
        r"(?:remained|stayed|was|is) (?:still|stationary|motionless|on its mark)|stopped",
    ),
    (r"open(?:s|ed)?", r"close[ds]?|shut|(?:remained|stayed|was|is) (?:shut|closed)"),
    (r"rose|rises?|increase[ds]?|grew|went up", r"fell|falls?|decrease[ds]?|dropped|went down"),
    (r"passed|succeeded|worked", r"failed"),
    (r"(?:was |is )?(?:enabled|on)", r"(?:was |is )?(?:disabled|off)"),
)
_EVENT = re.compile(
    r"\b(?P<subject>[a-z]{3,})\s+(?P<negative>(?:did|does|do|was|is) not |"
    r"didn[\x27\u2019]t |never |"
    r"failed to )?(?:"
    + "|".join(
        f"(?P<v{i}{sign}>{verb})"
        for i, pair in enumerate(_OPPOSITES)
        for sign, verb in enumerate(pair)
    )
    + r")\b"
)
_UNFINISHED = re.compile(
    r"(?:[,;:]|\b(?:a|an|and|because|with|which|that|the|to|but|or|would|could|should|"
    r"must|of|from|into|whether|while|when|whose|their|its|our|without|by|onto))\s*$"
)
_CONTRADICTION = re.compile(
    r"\b(?:contradict(?:s|ed|ing|ion|ory)?|disprov(?:e[ds]?|en|ing)|refut(?:e[ds]?|ing)|"
    r"falsif(?:y|ied|ies)|inconsistent with|counterexample|ruled out|invalidat(?:e[ds]?|ing)|"
    r"(?:claim|hypothesis|explanation) (?:is|was|proved) (?:incorrect|false|wrong))\b"
)
_NEGATED_CONFLICT = re.compile(
    r"\b(?:no|not|never|cannot|can't|doesn't|didn't|isn't|wasn't)\s+"
    r"(?:(?:a|an|directly|been|be|necessarily|itself|actually|evidence of)\s+)*$"
)
_MIXED_FRAGMENT = re.compile(r"[a-z][\u3400-\u9fff]|[\u3400-\u9fff][a-z]")


def _anchors(text: str) -> set[str]:
    return {w for w in _WORDS.findall(text) if len(w) > 2 and w not in _STOP}


def _events(text: str) -> list[tuple[str, bool, set[str]]]:
    events = []
    for sentence in _SENTENCE_BREAK.split(text):
        if sentence.endswith("?"):
            continue
        context = _anchors(sentence)
        for match in _EVENT.finditer(sentence):
            subject = match["subject"]
            if subject in _STOP or subject in {
                "can",
                "will",
                "should",
                "must",
                "still",
                "may",
                "might",
            }:
                continue
            group = str(match.lastgroup)
            direction = (group[-1] == "0") != bool(match["negative"])
            events.append((subject + group[:-1], direction, context - _anchors(match[0])))
    return events


def sentences(text: str) -> list[str]:
    return _SENTENCE_BREAK.split(text.strip())


def _unfinished(text: str, sources: Sequence[str]) -> bool:
    if _UNFINISHED.search(text):
        return True
    # Detect a partial last source word without requiring punctuation on headings,
    # symbolic labels, short notes or correctly copied units.
    if not text or not text[-1].isalpha() or text in sources:
        return False
    last = text.split()[-1]
    if not last.isascii() or not last.isalpha():
        return False
    if len(last) == 1 and last not in {"a", "i"} and text.endswith(("the " + last, "a " + last)):
        return True
    if len(last) < 3:
        return False
    words = {w for source in sources for w in _WORDS.findall(source)}
    return last not in words and any(
        w.startswith(last)
        and len(w) >= len(last) + 2
        and w[len(last) :] not in {"ed", "ing", "er", "ers", "es", "ly"}
        for w in words
    )


def _repeats(text: str) -> bool:
    seen: set[tuple[str, ...]] = set()
    limits: set[frozenset[str]] = set()
    for sentence in _SENTENCE_BREAK.split(text):
        # Normalise a moved introductory condition without sorting subjects and
        # objects, dropping negation or collapsing a distinct trial number.
        for clause in re.split(r"(?:;\s+|,\s+(?:but|yet|however|although)\s+)", sentence):
            words = tuple(_WORDS.findall(clause))
            if not words:
                continue
            # Rotate an unambiguous trailing time clause to the front. Preserve
            # the order within both clauses, including negation and measurements.
            markers = [i for i, w in enumerate(words) if w in {"after", "before", "when", "while"}]
            if len(markers) == 1 and 2 <= markers[0] <= len(words) - 3:
                pos = markers[0]
                words = words[pos:] + words[:pos]
            if len(words) >= 5 and words in seen:
                return True
            seen.add(words)
            if _UNTESTED.search(clause):
                terms = frozenset(_anchors(clause) | set(_NUMBER.findall(clause))) - {
                    "another",
                    "test",
                    "never",
                    "unverified",
                    "unexamined",
                    "yet",
                }
                if len(terms) >= 3:
                    if terms in limits:
                        return True
                    limits.add(terms)
    # Catch a decoder looping without sentence breaks.
    tokens = _WORDS.findall(text)
    return any(
        tokens[i : i + size] == tokens[i + size : i + 2 * size]
        for size in range(3, min(24, len(tokens) // 2) + 1)
        for i in range(len(tokens) - 2 * size + 1)
    )


def claim_issues(text: str, units: Sequence[str]) -> list[str]:
    """Return fixed, source-free codes. Match the subject and the closest condition."""
    claim = text.casefold().strip()
    sources = [unit.casefold().strip() for unit in units]
    issues: list[str] = []
    if _repeats(claim):
        issues.append("REPEATED_SENTENCE")
    if _unfinished(claim, sources) or (
        _MIXED_FRAGMENT.search(claim) and not any(_MIXED_FRAGMENT.search(u) for u in sources)
    ):
        issues.append("INCOMPLETE_PROSE")
    if not claim or any(claim == unit for unit in sources):
        return issues
    for sentence in sentences(claim):
        denial = _DENIAL.search(sentence)
        if not denial or sentence.endswith("?") or _TENTATIVE.search(sentence):
            continue
        subject = _anchors(sentence[: denial.start()]) - {"cause", "reason"}
        if not any(
            (m := _DENIAL.search(source)) and bool(subject & _anchors(source[: m.start()]))
            for unit in sources
            for source in sentences(unit)
        ):
            issues.append("UNSUPPORTED_CAUSE")
            break
    limits = [_anchors(u) for u in sources if _UNTESTED.search(u)]
    if limits:
        # Shared words can describe the control too. Only match distinctive terms.
        baseline = {w for u in sources if not _UNTESTED.search(u) for w in _anchors(u)}
        limits = [limit - baseline for limit in limits]
    parts = sentences(claim)
    for index, sentence in enumerate(parts):
        if (
            not limits
            or sentence.endswith("?")
            or not _ASSERTED.search(sentence)
            or _UNTESTED.search(sentence)
            or _TENTATIVE.search(sentence)
        ):
            continue
        words = _anchors(sentence)
        if index and re.search(r"\b(?:these|both|those|them)\b", sentence):
            words |= _anchors(parts[index - 1])
        if any(words & limit for limit in limits):
            issues.append("UNTESTED_CLAIM")
            break
    observations = _events(claim)
    if observations:
        evidence = [event for u in sources for event in _events(u)]
        for key, direction, anchors in observations:
            support = reverse = -1
            for kind, positive, context in evidence:
                if kind == key:
                    similarity = len(anchors & context)
                    if positive == direction:
                        support = max(support, similarity)
                    else:
                        reverse = max(reverse, similarity)
            if reverse > support:
                issues.append("OUTCOME_REVERSED")
                break
    return issues


def _asserts_contradiction(text: str) -> bool:
    return any(
        not _NEGATED_CONFLICT.search(text[: m.start()]) for m in _CONTRADICTION.finditer(text)
    )


def evidence_issues(
    text: str, units: Sequence[str], *, resolution: str = "", dispute: str = ""
) -> list[str]:
    """Check the rationale against its actual citations, independent of model role labels."""
    issues = claim_issues(text, units)
    claim = text.casefold().strip()
    challenge = dispute.casefold().strip()
    evidence = [u.casefold().strip() for u in units]
    if (
        claim
        and claim[-1] not in ".!?\u3002\uff01\uff1f\u061f\u2026\"'\u201d\u2019)]"
        and claim not in evidence
        and "INCOMPLETE_PROSE" not in issues
    ):
        issues.append("INCOMPLETE_PROSE")
    if resolution and challenge and _WORDS.findall(claim) == _WORDS.findall(challenge):
        issues.append("COPIED_DISPUTE")
    opposing = _asserts_contradiction(claim) or (
        resolution == "accepted" and _asserts_contradiction(challenge)
    )
    if opposing:
        # Scope limits do not establish the opposite outcome. An unrelated
        # observation alongside a limitation cannot supply that missing proof.
        facts = [
            s
            for unit in evidence
            for s in sentences(unit)
            if not _UNTESTED.search(s) and not _TENTATIVE.search(s) and not s.endswith("?")
        ]
        if not any(_anchors(s) & _anchors(claim) for s in facts):
            issues.append("UNSUPPORTED_CONTRADICTION")
    if resolution and not any(_anchors(claim) & _anchors(u) for u in evidence):
        issues.append("UNSUPPORTED_RESOLUTION")
    return issues
