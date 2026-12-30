"""Recover English punctuation from the grayscale samples used by local OCR."""

import re
from collections import Counter, deque

import cv2
import numpy as np

import engine as e


CANDIDATE = re.compile(r"""['"]|[A-Za-z]-?$""", re.MULTILINE)


def line_boxes(frame, count):
    mask, boxes = e.outlined_english(frame) or (None, None)
    if boxes and len(boxes) == count:
        return boxes
    # The general reader can recognize a panel without returning line boxes.
    if mask is None:
        mask = e.outlined_letters(frame)
    boxes = []
    for i in range(count):
        top = i * len(frame) // count
        band = mask[top:(i + 1) * len(frame) // count]
        if not band.size:
            return []
        x, y, w, h = cv2.boundingRect(band)
        boxes.append((x, y + top, w, h))
    return boxes


def marks(frame, box):
    """Find high quote strokes and long, thin horizontal strokes at the right edge."""
    x, y, w, h = box
    left, top = max(0, x - 2*h), max(0, y - 2)
    # The outline detector often excludes the dash itself as too wide.
    crop = frame[top:y+h+2, left:x+w+2*h]
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(crop, 170, 255))
    ticks, bars = [], []
    for a, b, width, height, area in stats[1:].tolist():
        dx, dy = a + left - x, b + top - y
        if (.32*h < dy < .68*h and .8*h <= width <= 1.55*h and width >= 6*height
                and area >= .64*height*width and min(abs(dx+width-w), abs(dx-w)) < .22*h):
            bars.append((dx, width, height))
        if not (-1 <= dy <= .14*h and b > 0 and .16*h <= height <= .37*h
                and 2 <= width <= .2*h and area >= 8 and -.25*h <= dx <= w+.25*h):
            continue
        # Subpixel horizontal centers distinguish a curved tail from a
        # straight or slanted tick, even on antialiased three-pixel strokes.
        ink = np.maximum(crop[b:b+height, a:a+width].astype(float) - 75, 0)
        centers = (ink @ np.arange(width)) / np.maximum(1, ink.sum(axis=1))
        middle = centers[height//3:height-height//3].mean()
        bend = middle - (centers[:2].mean() + centers[-2:].mean()) / 2
        ticks.append((dx, bend))
    return sorted(ticks), bars


def correct_line(text, frame, box, last, center):
    _, _, w, h = box
    if h < 18 or not CANDIDATE.search(text):
        return text
    ticks, bars = marks(frame, box)
    result = list(text)
    if len(bars) == 1:
        dx, width, height = bars[0]
        if re.search(r"[A-Za-z]-$", text):
            result[-1] = "—"
        elif last and re.search(r"[A-Za-z]$", text):
            # Adding a missing dash requires stronger evidence than replacing
            # a hyphen. The extended line must also be centered.
            if (abs(dx-w) <= .16*h and width >= max(.95*h, 8*height)
                    and abs(box[0] + (dx+width)/2 - center) < .25*h):
                result.append("—")

    # Already-curved quotes also occupy two strokes. Account for them
    # when the recognizer returned a mixed pair, e.g. "words”.
    quotes = text.translate(str.maketrans("‘’“”", "''\"\""))
    if len(ticks) != quotes.count("'") + 2 * quotes.count('"'):
        return "".join(result)
    strokes = iter(ticks)
    for i, char in enumerate(quotes):
        if char not in ("'", '"'):
            continue
        x, bend = next(strokes)
        if char == '"':
            second, other = next(strokes)
            if second - x > .28*h:
                continue
        if char != text[i]:
            continue
        if abs(x - i*w/len(text)) > .12*w + .2*h:
            continue
        before, after = text[max(0, i-1):i], text[i+1:i+2]
        if char == "'":
            possessive = before.lower() == "s" and after in ("", " ")
            if before.isalpha() and (after.isalpha() or possessive) and bend > .32:
                result[i] = "’"
        elif max(bend, other) < -.32 and after.isalpha():
            result[i] = "“"
        elif min(bend, other) > .32 and before.isalnum():
            result[i] = "”"
    return "".join(result)


def read_marks(frame, text):
    lines = text.split("\n")
    boxes = line_boxes(frame, len(lines))
    if not boxes:
        return text
    x, _, w, _ = boxes[0]
    center = x + w/2 if len(lines) > 1 else frame.shape[1]/2
    return "\n".join(correct_line(line, frame, box, i == len(lines)-1, center)
                     for i, (line, box) in enumerate(zip(lines, boxes)))


class Punctuation:
    """Collect samples for one open cue. Only text votes cross a checkpoint."""

    def __init__(self, saved=None):
        self.frames = deque()
        self.text = saved["text"] if saved else None
        self.votes = Counter(saved["votes"] if saved else {})

    def observe(self, frame):
        self.frames.append(frame)
        while len(self.frames) * frame.nbytes > 16 * 2**20:
            self.frames.popleft()

    def checkpoint(self, text):
        if self.text != text:
            self.votes.clear()
            self.text = text
        if CANDIDATE.search(text):
            # Distinct timestamps only. A two-frame cue must get two votes.
            n = len(self.frames)
            indices = {n*i//4 for i in (1, 2, 3)} if n else set()
            readings = [read_marks(self.frames[i], text) for i in indices]
            # Moving scenery can obscure a stroke in the middle of a cue.
            # Break disagreements with two more distinct samples when available.
            if len(set(readings)) > 1:
                extra = {n//8, 7*n//8} - indices
                readings.extend(read_marks(self.frames[i], text) for i in extra)
            self.votes.update(readings)
        self.frames.clear()
        return dict(text=text, votes=dict(self.votes)) if self.votes else None

    def finish(self, cue):
        self.checkpoint(cue["text"])
        if self.votes:
            best, count = self.votes.most_common(1)[0]
            if count >= 2 and 2 * count > self.votes.total():
                cue["text"] = cue["original"] = best
        self.votes.clear()
        self.text = None
