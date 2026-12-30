"""Local OCR noise filtering and adjacent subtitle consolidation."""

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache

import cv2
import numpy as np


def comparison_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    # Keep word boundaries, combining marks, signs and embedded decimal separators.
    text = re.sub(r"(?<!\d)[,。!?:;.\"“”]+(?!\d)", " ", text)
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
    return " ".join(text.split()).rstrip("|/@").strip()


def duration(row):
    return row["end"] - row["start"]


_AL = re.compile(r"\bAl\b")
_TECH_TOPIC = re.compile(
    r"\b(?:LLMs?|GPUs?|AI|ChatGPT|(?i:artificial intelligence|machine learning|"
    r"neural networks?|language models?|data centers?))\b"
)
_AI_NOUN = re.compile(
    r"[\s-]+(?:data centers?|models?|algorithms?|companies|systems?|"
    r"chatbots?|assistants?|tools?|technology|research|training)\b"
)
_AI_PREFIX = re.compile(
    r"\b(?:an|generative|conversational|ever-[a-z]+er|"
    r"(?:smarter|larger|faster|better)|(?:demand|need|market|appetite|hunger|use) for)\s+$", re.I
)


def resolve_ai(rows, index):
    """Disambiguate capital I and lowercase l without renaming people called Al."""
    row = rows[index]
    text = row["text"]
    if not _AL.search(text):
        return text
    # Require technical context nearby as well as a compatible grammatical
    # position. A single reference to a GPU elsewhere in a movie isn't enough.
    context = " ".join(
        r["text"] for r in rows[max(0, index - 10):index + 11]
        if abs(r["start"] - row["start"]) <= 45000
    )
    topics = {word.lower().removesuffix("s") for word in _TECH_TOPIC.findall(" ".join(context.split()))}
    if not topics:
        return text

    def replace(match):
        before, after = text[:match.start()], text[match.end():]
        if re.match(r"[-\s]+[A-Z][a-z]", after) or after.startswith(("'", "’")):
            return match.group()
        if _AI_NOUN.match(after) or (len(topics) >= 2 and _AI_PREFIX.search(before)):
            return "AI"
        return match.group()

    return _AL.sub(replace, text)


def english_fixes(rows):
    """Return text/timing updates and redundant IDs for untouched local readings."""
    updates, duplicates = {}, []
    previous = None
    for i, row in enumerate(rows):
        if (row["reviewed"] or row["proposal"] is not None or row["draft"] is not None
                or not row["text"] or row["text"] != row["original"]):
            previous = None
            continue
        text = resolve_ai(rows, i)
        ident, score = row["id"], row["score"]
        # Independent frame votes can settle on the same text after a
        # transient misread. Only join touching, exactly equal final readings.
        if previous and previous[0] == row["start"] and previous[1] == text:
            duplicates.append(ident)
            ident, score = previous[2], max(previous[3], score)
            updates[ident] = (text, row["end"], score)
        elif text != row["text"]:
            updates[ident] = (text, row["end"], score)
        previous = row["end"], text, ident, score
    return updates, duplicates


def fragment_strength(text):
    """0 for plausible dialogue, 1 for a fragment, 2 for strong clutter."""
    text = unicodedata.normalize("NFKC", text).strip()
    # Keep counts, timestamps, ellipses and other short expressive captions.
    if re.fullmatch(r"[\d.,:!?%+\-…。，！？\s]+", text) and text != "-":
        return 0
    if re.fullmatch(r"(?:[£$€¥¢]?\d+(?:[.,]\d+)?[£$€¥¢]?|[a-zA-Z]+[’'][a-zA-Z]+[!?.]?)", text):
        return 0
    debris = sum(ch in "|\\_~=<>^©™»«£¢" for ch in text)
    # Never apply Latin word heuristics to Han, Myanmar or other scripts.
    if any(ch.isalpha() and not ch.isascii() for ch in text):
        return int(bool(debris))
    words = re.findall(r"[a-zA-Z]+", text)

    # A readable word is evidence against noise, even in a very short cue.
    def plausible(w):
        return (w.lower() in ("i", "a", "ok") or
                (len(w) >= 2 and len(set(w.lower())) > 1 and re.search("[aeiouy]", w, re.I)
                 and (w.islower() or w.istitle() or w.isupper())))

    readable = sum(len(w) for w in words if plausible(w) and len(w) >= 3)
    letters = sum(map(len, words))
    if readable and readable * 2 >= letters and (not debris or (debris == 1 and readable >= 4)):
        return 0
    if (words and all(map(plausible, words)) and re.fullmatch(r"""[a-zA-Z'"‘“][a-zA-Z\s.,!?'"’‘“”]*""", text)
            and (len(words) <= 2 or readable or text[1:].islower() or text.isupper() or text.istitle())):
        return 0
    # A lone acronym or clipped word is ambiguous. Require corroboration
    # from nearby changing fragments before suppressing it.
    if debris >= 2 or (debris and readable < 4) or (len(words) >= 4 and readable * 3 < letters):
        return 2
    return 1


def ocr_noise_ids(rows):
    """Find fleeting, low-confidence clutter in time order without retiming cues."""
    discard, burst = [], []

    def flush():
        # A single bad sample is weaker evidence than rapidly changing
        # fragments. Do not discard a run just because its scores are low.
        noisy = (any(s == 2 or (s and len(r["text"].split()) > 1) for r, s in burst)
                 and len({r["text"] for r, s in burst if s}) >= 3
                 and sum(s > 0 and r["score"] < 50 for r, s in burst) * 2 >= len(burst))
        for row, strength in burst:
            if (noisy and strength) or (strength == 2 and row["score"] < 45):
                discard.append(row["id"])
        burst.clear()

    for row in rows:
        eligible = (0 < duration(row) <= 250 and row["score"] < 80
                    and not row["reviewed"] and row["proposal"] is None
                    and row["draft"] is None and row["text"] == row["original"])
        if burst and (not eligible or row["start"] - burst[-1][0]["end"] > 375):
            flush()
        if eligible:
            burst.append((row, fragment_strength(row["text"])))
    flush()
    return discard


def near_match(a, b, brief):
    if min(len(a), len(b)) < 4:
        return False
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        # A stray digit at the end of an otherwise identical Han line can be
        # misread punctuation. Never combine two different spoken numbers.
        if not (brief and re.search(r"[\u3400-\u9fff]", a)
                and not (re.search(r"\d", a) and re.search(r"\d", b))
                and a.rstrip("0123456789").rstrip() == b.rstrip("0123456789").rstrip()):
            return False
    match = SequenceMatcher(None, a, b, autojunk=False)
    return match.ratio() >= 0.8 or (brief and match.find_longest_match().size >= 3)


def stroke_similarity(a, b):
    if a.shape != b.shape:
        return 0
    # Bright strokes survive a moving background. Require detail in both
    # frames so blank or uniformly lit pictures cannot confirm a match.
    if min(cv2.countNonZero(cv2.inRange(a, 60, 255)),
           cv2.countNonZero(cv2.inRange(b, 60, 255))) < 80:
        return 0
    return float(cv2.matchTemplate(a, b, cv2.TM_CCORR_NORMED)[0, 0])


def representative(group):
    if len(group) == 1:
        return group[0]
    counts = Counter(comparison_key(row["text"]) for row in group)

    def rank(row):
        key = comparison_key(row["text"])
        # Prefer corroborated readings, then a complete line over a brief fragment.
        fragment = duration(row) <= 150 and any(
            len(other.replace(" ", "")) >= len(key.replace(" ", "")) + 2 for other in counts
        )
        punctuated = row["text"].endswith(("。", "！", "？", "!", "?", "."))
        return (not fragment, counts[key], punctuated, row["reviewed"], row["score"], duration(row))

    best = max(group, key=rank)
    text = best["text"]
    if text.startswith("”") and "“" not in text:
        text = text[1:].lstrip()
    return dict(best, text=text, start=group[0]["start"], end=group[-1]["end"])


def consolidate(rows, crop, cancelled, *, include_members=False):
    """Return one cue per run, or None on pause. Never bridge a silent gap."""
    @lru_cache(maxsize=4)
    def strokes(ms):
        frame = crop(ms)
        return cv2.morphologyEx(frame, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))

    def matches(left, right):
        if left["end"] != right["start"]:
            return False
        a, b = comparison_key(left["text"]), comparison_key(right["text"])
        if not a or not b:
            return False
        if a == b:
            return True
        short, long = sorted((left, right), key=duration)
        brief = duration(short) <= 150
        if not near_match(a, b, brief):
            return False
        reference = strokes((long["start"] + long["end"]) // 2)
        samples = [(short["start"] + short["end"]) // 2]
        if brief:
            # A single OCR sample may land on a fade. Check its interior edge.
            samples.append(short["start"] if short is right else short["end"] - 1)
        return any(stroke_similarity(reference, strokes(ms)) >= (0.91 if brief else 0.95)
                   for ms in samples)

    def combine(group):
        result = representative(group)
        if include_members:
            result = dict(result, members=[r["id"] for r in group])
        return result

    result, group = [], []
    for row in rows:
        if cancelled():
            return None
        if group and not matches(group[-1], row):
            result.append(combine(group))
            group = []
        group.append(row)
    if group:
        result.append(combine(group))
    return result
