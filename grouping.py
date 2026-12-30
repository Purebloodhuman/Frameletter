"""Accumulate competing OCR readings within a visually stable caption."""

import base64
import re
import unicodedata
from difflib import SequenceMatcher

import cv2
import numpy as np


def accent_variant(old, new):
    """One Latin diacritic changed, with enough identical surrounding text."""
    if len(old) != len(new) or len(old) < 8 or (old.isascii() and new.isascii()):
        return False
    differences = [(a, b) for a, b in zip(old, new) if a != b]
    if len(differences) != 1:
        return False
    a, b = differences[0]
    plain, marked = (a, b) if a.isascii() else (b, a)
    parts = unicodedata.normalize("NFD", marked)
    return (plain.isascii() and plain.isalpha() and parts[0] == plain
            and len(parts) > 1 and all(unicodedata.combining(c) for c in parts[1:]))


def same_letters(anchor, mask, old, new, *, english=False):
    if anchor is None or mask is None or anchor.shape != mask.shape:
        return False
    union = cv2.countNonZero(cv2.bitwise_or(anchor, mask))
    intersection = cv2.countNonZero(cv2.bitwise_and(anchor, mask))
    smaller = min(cv2.countNonZero(anchor), cv2.countNonZero(mask))
    if not union or (intersection < 0.65 * union and intersection < 0.88 * smaller):
        return False
    if intersection < 0.65 * union and SequenceMatcher(None, old, new).ratio() < 0.45:
        return False
    if (
        re.sub(r"\d+", "#", old) == re.sub(r"\d+", "#", new)
        and re.findall(r"\d+", old) != re.findall(r"\d+", new)
        and union - intersection >= 4
    ):
        return False
    # A moving highlight may resemble an accent. Pool readings only when the
    # caption remains visually stable, and let the normal vote retain names.
    if english and intersection >= .92 * union and accent_variant(old, new):
        return True
    # A decorative stroke beside a Chinese punctuation mark can look like a
    # trailing digit. Let the stable caption vote, never pool two numbers.
    if (intersection >= .92 * union and len(old) >= 5 and old[:-1] == new[:-1]
            and re.search(r"[\u3400-\u9fff]$", old[:-1])
            and ((old[-1].isdigit() and new[-1:] in ("？", "。", "！"))
                 or (new[-1:].isdigit() and old[-1] in ("？", "。", "！")))):
        return True
    # A changed digit can occupy less than 1% of a long line. Check for a
    # localized stroke change even when the overall overlap is excellent.
    kernel = np.ones((3, 3), np.uint8)
    removed = anchor & ~cv2.dilate(mask, kernel)
    added = mask & ~cv2.dilate(anchor, kernel)
    delta = removed | added
    if cv2.countNonZero(delta) < 4:
        return True
    _, _, dw, dh = cv2.boundingRect(delta)
    _, _, w, h = cv2.boundingRect(mask | anchor)
    old_words = old.split()
    new_words = new.split()
    single_word_change = (
        len(old_words) == len(new_words)
        and sum(a != b for a, b in zip(old_words, new_words)) == 1
    )
    if (
        single_word_change
        and dw < w * 0.45
        and dh >= h * 0.18
        and intersection < 0.985 * union
    ):
        # Unmatched strokes from a substituted word lie inside the text line;
        # moving scenery beside unchanged letters can create a similar blob.
        x, y, _, _ = cv2.boundingRect(delta)
        prior = anchor[y : y + dh, x : x + dw]
        after = mask[y : y + dh, x : x + dw]
        if (
            cv2.countNonZero(removed[y : y + dh, x : x + dw]) >= 4
            and cv2.countNonZero(added[y : y + dh, x : x + dw]) >= 4
            and cv2.countNonZero(prior & after) > 0
        ):
            return False
    return True


def stable_caption_center(anchor, mask):
    """Check for unchanged letter detail when moving scenery dominates the sides."""
    if anchor is None or mask is None or anchor.shape != mask.shape:
        return False
    width = mask.shape[1]
    middle = slice(width // 3, width - width // 3)
    a, b = anchor[:, middle], mask[:, middle]
    shared = a & b
    size = cv2.countNonZero(shared)
    if size < 350 or size < .94 * cv2.countNonZero(a | b):
        return False
    # A static stripe or logo alone does not establish a line of text.
    stats = cv2.connectedComponentsWithStats(shared)[2][1:]
    return np.count_nonzero((stats[:, 3] >= 6) & (stats[:, 4] >= 12)) >= 10


class CaptionGroup:
    def __init__(self, saved, *, bridge_dropout=False, english=False):
        self.english = english
        self.bridge_dropout = bridge_dropout
        self.cue = saved
        self.mask = None
        if saved and saved.get("mask"):
            data = base64.b64decode(saved.pop("mask"))
            self.mask = cv2.imdecode(
                np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE
            )
        self.votes = saved.pop("votes", {}) if saved else {}
        if saved and not self.votes:
            self.votes[saved["text"]] = [1, saved["score"], saved["original"]]

    def checkpoint(self):
        if not self.cue:
            return None
        encoded = None
        if self.mask is not None:
            encoded = base64.b64encode(cv2.imencode(".png", self.mask)[1]).decode()
        return dict(self.cue, votes=self.votes, mask=encoded)

    def observe(self, start, end, reading, mask, suggestion=None):
        text, original, score = reading
        finished = None
        # Hold through one missed sample without extending the cue. Only
        # bridge if both the words and their visible strokes return.
        if self.bridge_dropout and self.cue and self.mask is not None and not text:
            if self.cue["end"] == start and end - start <= 250:
                return None
        if self.bridge_dropout and self.cue and self.cue["end"] < start:
            matches = (
                start - self.cue["end"] <= 250 and text == self.cue["text"]
                and same_letters(self.mask, mask, text, text)
            )
        else:
            matches = self.cue and (
                text == self.cue["text"]
                or same_letters(self.mask, mask, self.cue["text"], text, english=self.english)
            )
            # A single garbled first sample can contain exactly the same
            # letters as the clear frame that follows it. Keep its timestamp
            # and let the stronger reading anchor subsequent votes.
            if (not matches and self.english and self.cue and self.cue["end"] == start
                    and start - self.cue["start"] <= 250 and self.cue["score"] < 70
                    and score >= 92 and len(text) >= 16 and len(self.cue["text"]) >= 10
                    and re.findall(r"\d+", self.cue["text"]) == re.findall(r"\d+", text)
                    and stable_caption_center(self.mask, mask)):
                matches = True
                self.mask = mask
        if not matches:
            finished = self.cue
            self.cue = None
            self.votes = {}
            self.mask = None
        if text:
            if self.cue is None:
                self.cue = dict(start=start, text=text, score=score, original=original)
            if self.mask is None:
                self.mask = mask
            if text not in self.votes and len(self.votes) >= 32:
                del self.votes[min(self.votes, key=lambda t: self.votes[t][:2])]
            vote = self.votes.setdefault(text, [0, score, original])
            if suggestion is not None and (len(vote) == 3 or score > vote[1]):
                vote[3:] = [suggestion]
            vote[0] += 1
            if score > vote[1]:
                vote[1:] = [score, original]
            winner = max(
                self.votes,
                key=lambda t: self.votes[t][0] * (0.25 + self.votes[t][1] / 100) ** 2,
            )
            _, best, source, *draft = self.votes[winner]
            self.cue.update(text=winner, score=best, original=source)
            if draft:
                self.cue["draft"] = draft[0]
            else:
                self.cue.pop("draft", None)
        if self.cue:
            self.cue["end"] = end
        return finished
