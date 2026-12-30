"""Local Chinese subtitle recognition with PP-OCRv6 Medium."""

import ctypes
import re
from functools import lru_cache

import cv2
import numpy as np

import engine


# Limit width folding to punctuation. Normalizing the whole line could hide
# changes to numbers, letters, units or the length of an ellipsis.
_WIDTH = str.maketrans("！＂＇（），．：；？［］｛｝｡｢｣､", """!"'(),.:;?[]{}。「」、""")
_HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
_PUNCT = "!?.,:;()[]{}\"'。、…“”‘’「」《》【】"
_DIALOGUE_MARKS = str.maketrans(",.!?:;", "，。！？：；")
_MARK_RUN = re.compile(r"[,.!?:;]+|--")
_URL = re.compile(r"((?:https?://|www\.)[^\s，。！？；：“”‘’（）<>\"']+)", re.I)


def _review_spacing(line):
    """Ignore horizontal padding in Chinese, keeping word and number breaks."""
    if not _HAN.search(line):
        return line

    def space(match):
        left, right = line[match.start()-1], line[match.end()]
        if (_HAN.match(left) or _HAN.match(right)
                or (left.translate(_WIDTH) in _PUNCT and right.translate(_WIDTH) in _PUNCT)):
            return ""
        return match[0]

    line = line.strip(" \t\u3000\u00a0")
    return re.sub(r"[ \t\u3000\u00a0]+", space, line)


def _review_punctuation(line):
    """Backstop for AI drafts only. Leave punctuation inside other tokens alone."""
    if not _HAN.search(line):
        return line

    # Match pairs only. A single quote may span cues or be an apostrophe.
    def pair(match):
        body = match[1]
        opening = match[0][0]
        context = match.string[max(0, match.start()-1):match.end()+1] if opening == "(" else body
        if not _HAN.search(context):
            return match[0]
        if opening == "(":
            return "（" + body + "）"
        left, right = ("“", "”") if opening in '"＂' else ("‘", "’")
        return left + body + right

    line = re.sub(r'["＂]([^"＂\n]+)["＂]', pair, line)
    line = re.sub(r"(?<![a-zA-Z0-9])['＇]([^'＇\n]+)['＇](?![a-zA-Z0-9])", pair, line)
    line = re.sub(r"\(([^()\n]+)\)", pair, line)

    def marks(match):
        left = line[match.start()-1] if match.start() else ""
        right = line[match.end():match.end()+1]
        if not (_HAN.match(left) or _HAN.match(right)
                or left in ("”", "’", "」", "』", "》", "）")
                or right in ("“", "‘", "「", "『", "《", "（")):
            return match[0]
        run = re.sub(r"(?<!\.)\.{3}(?:\.{3})?(?!\.)", "……", match[0])
        return run.replace("--", "——").translate(_DIALOGUE_MARKS)

    return _MARK_RUN.sub(marks, line)


def _format_review_line(line):
    # URLs can contain Chinese paths, query marks and parentheses.
    parts = _URL.split(line)
    parts[::2] = [_review_punctuation(_review_spacing(part)) for part in parts[::2]]
    return "".join(parts)


def review_draft(lang, current, suggested):
    """None keeps the current cue. An empty string still proposes removal."""
    if suggested is None:
        return None
    if lang not in ("chi_sim", "chi_tra") or not suggested:
        return None if suggested == current else suggested
    before = "\n".join(map(_review_spacing, current.split("\n")))
    after = "\n".join(map(_format_review_line, suggested.split("\n")))
    if before.translate(_WIDTH) == after.translate(_WIDTH):
        return None
    return after


@lru_cache(maxsize=2)
def model(reader_id=engine.CHINESE_V6):
    try:
        return engine.recognition_model(engine.RECOGNIZERS[reader_id])
    except Exception:
        # Keep Tesseract usable if the ONNX model or runtime cannot load.
        return None


def tidy(text):
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text.strip(" ·"))
    text = re.sub(r"\s*([，。！？；：、])\s*", r"\1", text)
    return re.sub(
        r"(?<=[\u3400-\u9fff])\s*([,!?;:])",
        lambda m: m[1].translate(str.maketrans(",!?;:", "，！？；：")),
        text,
    )


def normalize_caption(text):
    """Resolve script and punctuation conflicts using evidence in the same line."""
    # In a list of lettered codes, the same numeral may alternate with kana.
    # Leave Japanese words and standalone ハ untouched.
    if "ハ" in text and re.search(r"八[A-Z](?![a-zA-Z])", text):
        text = re.sub(r"(?<![\u3040-\u30ff])ハ(?=[A-Z](?![a-zA-Z]))", "八", text)
    if not re.search(r"[\u3400-\u9fff]", text):
        return text

    # The model often switches to ASCII after an ellipsis or a Latin code.
    text = re.sub(r"(?<=[…A-Za-z0-9])\?$", "？", text)
    text = re.sub(r"(?<=[…A-Za-z0-9])!$", "！", text)
    # Keep consistent curly or straight pairs. Repair mixed pairs such as “字".
    return re.sub(
        r'“([^"“”\n]+)"|"([^"“”\n]+)”',
        lambda m: '"' + (m[1] or m[2]) + '"',
        text,
    )


def simplified(text):
    """Normalize variant glyphs using the local Windows language tables."""
    if not text or not hasattr(ctypes, "windll"):
        return text
    # LCMapStringEx counts UTF-16 code units, including the terminator.
    buffer = ctypes.create_unicode_buffer(2 * len(text) + 1)
    mapped = ctypes.windll.kernel32.LCMapStringEx(
        "zh-CN", 0x02000000, text, -1, buffer, len(buffer), None, None, 0
    )
    return buffer.value if mapped else text


def dot_runs(ink):
    """Locate six equally spaced dots near the center of a line."""
    h = ink.shape[0]
    dots = sorted(
        (x, y, width)
        for x, y, width, height, area in cv2.connectedComponentsWithStats(ink)[2][1:]
        if 0.08 * h <= height <= 0.27 * h
        and 0.75 <= width / height <= 1.35
        and 0.25 * h < y < 0.65 * h
        and area >= width * height * 0.6
    )
    next_dot = 0
    for i in range(len(dots) - 5):
        if i < next_dot:
            continue
        group = dots[i : i + 6]
        steps = np.diff([d[0] for d in group])
        if (
            min(steps) < 0.18 * h
            or max(steps) > 0.6 * h
            or max(steps) > 1.25 * min(steps)
            or np.ptp([d[1] for d in group]) > 0.07 * h
        ):
            continue
        yield group[0][0], group[-1][0] + group[-1][2], steps.mean()
        next_dot = i + 6


def ellipsis(text, ink):
    """Recover a six-dot Chinese ellipsis that the recognizer often skips."""
    if not text:
        return text
    h, w = ink.shape
    for left, right, step in dot_runs(ink):
        # Only treat stray dots/zeroes as punctuation with visual evidence.
        text = re.sub(r"·*…[·…]*", "……", text)
        if left < h * 0.12:
            text = "……" + re.sub(r"^(?:[.…·]+|0{1,3}[.]?(?=[\u3400-\u9fff]))", "", text)
            continue
        if w - right < h * 0.12:
            text = re.sub(r"(?:[.…·]+|(?<=[\u3400-\u9fff])0{1,3})$", "", text) + "……"
            continue
        if "……" in text:
            continue
        position = round(left * len(text) / max(1, w - 6 * step))
        if 0 < position <= len(text):
            return text[:position] + "……" + text[position:].lstrip("。.")
    return text


def white_strokes(frame, peak=247):
    """Keep whole bright components outlined in dark ink, including wide 一 strokes."""
    bright = cv2.inRange(frame, 210, 255)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    _, _, width, height, area = stats.T
    near_dark = cv2.erode(frame, np.ones((15, 15), np.uint8)) < 105
    outlined = np.bincount(labels[near_dark], minlength=count)
    white = np.bincount(labels[frame >= peak], minlength=count)
    keep = (
        (white >= 0.52 * area) & (outlined > 0.90 * area) & (area >= 3)
        & (width <= 12 * height) & (height <= 12 * width) & (height < 200)
    )
    keep[0] = False
    return (keep.astype(np.uint8) * 255)[labels]


def bands(frame):
    """Prefer outlined white captions, falling back to contrast for dimmer text."""
    mask, boxes = find_bands(white_strokes(frame), outlined=True)
    if boxes:
        return mask, boxes
    ink = cv2.morphologyEx(frame, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    return find_bands(cv2.inRange(ink, 135, 255), outlined=False)


def find_bands(mask, outlined):
    """Separate smaller pronunciation guides without splitting horizontal strokes."""
    counts = np.count_nonzero(mask, axis=1)
    threshold = counts.max() * (0.045 if outlined else 0.10)
    active = (counts >= max(3, threshold)).astype(np.uint8)
    active = cv2.morphologyEx(
        active[:, None], cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)
    )
    edges = np.flatnonzero(np.diff(np.r_[0, active.ravel(), 0]))
    lines = []
    for start, stop in edges.reshape(-1, 2):
        height = stop - start
        if height < 8:
            continue
        strip = mask[start:stop]
        joined = cv2.dilate(strip, np.ones((height, height), np.uint8))
        count, labels, _, _ = cv2.connectedComponentsWithStats(joined)
        mass = np.bincount(labels[strip > 0], minlength=count)
        if mass.max() < max(20, height * height * 0.07):
            continue
        # Exclude isolated scenery and keep punctuation next to the main line.
        selected = mass >= max(15, mass.max() * (0.12 if outlined else 0.08))
        strip[~selected[labels]] = 0
        x, y, w, h = cv2.boundingRect(strip)
        # A tiny solid fragment cut by the crop boundary can look like one
        # character when enlarged. Keep complete glyphs and outlined text.
        if (
            not outlined and max(w, h) <= 10
            and (start + y == 0 or start + y + h == mask.shape[0])
            and cv2.countNonZero(strip) >= 0.60 * w * h
            and cv2.connectedComponents(strip)[0] == 2
        ):
            continue
        if h >= 7 and w >= h * 0.5:
            lines.append((x, start + y, w, h))
    tallest = max((h for _, _, _, h in lines), default=0)
    return mask, [box for box in lines if box[3] >= tallest * 0.62]


def read_line(reader, frame, box):
    x, y, w, h = box
    pad = max(3, round(0.14 * h))
    crop = frame[max(0, y - pad) : y + h + pad, max(0, x - 2 * pad) : x + w + 2 * pad]
    line, confidence = engine.read_strip(reader, crop)
    short_line = len(line) <= 3
    mixed_ending = bool(re.search(r"[\u3400-\u9fff]\d$", line))
    if (
        len(confidence)
        and min(confidence) >= 0.8
        and not short_line
        and not mixed_ending
    ):
        return line, confidence
    # Check uncertain glyphs with background suppressed and a different margin.
    ink = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    tight = frame[max(0, y - 3) : y + h + 3, max(0, x - pad) : x + w + pad]
    choices = [
        (line, confidence),
        engine.read_strip(reader, 255 - ink),
        engine.read_strip(reader, tight),
    ]
    if mixed_ending or short_line or re.search(r"[\u3400-\u9fff]\d", line):
        whole = cv2.morphologyEx(frame, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
        for margin in (pad, 2 * pad):
            clean = whole[
                max(0, y - margin) : y + h + margin,
                max(0, x - 2 * margin) : x + w + 2 * margin,
            ]
            choices.append(engine.read_strip(reader, 255 - clean))
    choices = [(tidy(line), scores) for line, scores in choices]

    def rank(item):
        text, scores = item
        if not text or not len(scores):
            return 0
        return (
            0.7 * scores.mean()
            + 0.15 * min(scores)
            + 0.09 * sum(t == text for t, _ in choices)
        )

    return max(choices, key=rank)


def read_strokes(reader, ink):
    """Read dark text on white, changing the margin for uncertain predictions."""
    choices = []
    for margin in (0.17, 0.30, 0.08):
        pad = max(1, round(ink.shape[0] * margin))
        clean = cv2.copyMakeBorder(
            255 - ink, pad, pad, 2 * pad, 2 * pad, cv2.BORDER_CONSTANT, value=255
        )
        text, scores = engine.read_strip(reader, clean)
        if text and len(scores):
            choices.append((tidy(text), scores))
            if min(scores) > 0.90:
                break
    if not choices:
        return "", np.array([])
    return max(choices, key=lambda item: item[1].mean() + 0.3 * min(item[1]))


def check_strokes(reader, frame, box, ink, line, scores):
    """Recheck ambiguous strokes against two margins of the original image."""
    x, y, w, h = box
    candidates = set()
    if line.startswith(("-", "一", "—")) and _HAN.search(line[1:]):
        # A thin sliver of scenery can survive just beside the first glyph.
        # Protect full-width strokes, including an actual leading 一.
        parts = cv2.connectedComponentsWithStats(ink)[2][1:]
        if any(
            a == 0 and 0.3 * h < b < 0.65 * h and width < 0.8 * h
            and height <= 0.1 * h and width >= 4 * height
            and area < 0.92 * width * height
            for a, b, width, height, area in parts
        ):
            candidates.add(line[1:])

    # Bright bands can add a dot below 大 and false punctuation between
    # characters. Fading text can lose its central stroke and resemble 六.
    stripe = "太" in line and (frame[y:y+h] >= 210).mean(axis=1).max() > 0.55
    faded = ("六" in line and min(scores) < 0.8
             and (frame[y:y+h, x:x+w][ink > 0] >= 247).mean() < 0.25)
    if not (stripe or faded or candidates):
        return line, scores
    for i, char in enumerate(line):
        if not ((char == "太" and stripe) or (char == "六" and faded)):
            continue
        corrected = line[:i] + "大" + line[i+1:]
        candidates.add(corrected)
        if stripe and len(scores) == len(line):
            for j, mark in enumerate(line):
                if mark in "，-" and scores[j] < 0.8:
                    candidates.add(corrected[:j] + corrected[j+1:])
    # Only accept a complete match on both views. Never infer a change
    # from the wording alone or replace unrelated characters or punctuation.
    for pad in (round(0.14 * h), 3):
        crop = frame[max(0, y-pad):y+h+pad, max(0, x-2*pad):x+w+2*pad]
        raw, confidence = engine.read_strip(reader, crop)
        raw = tidy(raw)
        if (raw not in candidates or not len(confidence)
                or min(confidence) < 0.5 or confidence.mean() < 0.85):
            return line, scores
        candidates = {raw}
    return raw, confidence


def extend_edges(frame, box):
    """Recover a faint punctuation mark or a horizontal stroke just outside the line."""
    x, y, w, h = box
    left, right = x, x + w
    start = max(x - h, 0)
    soft = white_strokes(frame[:, start:right + h], peak=235)[y:y+h]
    for area, offset in ((soft[:, :x-start], start), (soft[:, right-start:], right)):
        if not area.size:
            continue
        for a, top, width, height, size in cv2.connectedComponentsWithStats(area)[2][1:]:
            dot = (top > 0.48*h and 0.14*h < height < 0.46*h
                   and 0.65*height < width < 1.5*height and size > 0.25*width*height)
            bar = width > 0.58*h and height < 0.18*h and 0.28*h < top < 0.68*h
            if (dot or bar) and min(abs(offset+a+width-x), abs(offset+a-x-w)) <= 0.48*h:
                left = min(left, int(offset + a))
                right = max(right, int(offset + a + width))
    return left, y, right-left, h


def prepare_line(frame, mask, box, single):
    x, y, w, h = box
    height, width = frame.shape
    if abs((2*x + w) / width - 1) > 0.21:
        return None
    # Try to rejoin separated horizontal strokes (一、二、三). If there is
    # no larger outline, keep the original line even in a tall selection.
    if single and 0.25 * height <= h < 0.45 * height and w > 5 * h:
        full = white_strokes(frame, peak=235)
        _, top, _, span = cv2.boundingRect(full[:, x:x+w])
        if 0.45 * height <= span <= 0.92 * height:
            mask = full
            y, h = top, span
            box = (x, y, w, h)
    # Leave isolated horizontal runs to the stable-gap reader.
    if not single and h < 0.25 * height and w > 12 * h:
        return None
    ink = mask[y:y+h, x:x+w]
    if cv2.countNonZero(ink) < 0.055 * w * h:
        return None
    expanded = extend_edges(frame, box)
    if expanded != box:
        x, y, w, h = expanded
        # Do not change the mask used for temporal comparisons and voting.
        soft = white_strokes(frame, peak=235)
        ink = cv2.bitwise_or(mask[y:y+h, x:x+w], soft[y:y+h, x:x+w])
    return expanded, ink


def recognize(reader, frame, mask, boxes, reader_id=None):
    lines, scores = [], []
    for box in boxes:
        x, y, w, h = box
        ink = mask[y : y + h, x : x + w]
        if reader_id != "ppocr-v5":
            prepared = prepare_line(frame, mask, box, len(boxes) == 1)
            if prepared is None:
                continue
            box, ink = prepared
            x, y, w, h = box
            line, confidence = engine.read_strip(reader, engine.line_crop(frame, box))
            if not line or not len(confidence) or confidence.mean() < 0.65:
                line, confidence = read_strokes(reader, ink)
        elif cv2.countNonZero(ink) < 0.055 * w * h:
            continue
        elif h < 34:
            line, confidence = read_line(reader, frame, box)
        else:
            line, confidence = read_strokes(reader, ink)
            if not line or confidence.mean() < 0.65:
                line, confidence = read_line(reader, frame, box)
            else:
                line, confidence = check_strokes(reader, frame, box, ink, line, confidence)
        if not line or not re.search(r"[\u3400-\u9fff0-9]", line):
            continue
        if confidence.mean() < 0.65 or (len(line) == 1 and confidence.mean() < 0.85):
            continue
        if not re.search(r"[\u3400-\u9fff]", line) and confidence.mean() < 0.9:
            continue
        line = ellipsis(tidy(line), ink)
        if "…" in line and "……" not in line:
            # Compression can push one dot below the normal brightness cutoff.
            # Still require six regularly spaced, outlined dots.
            softer = white_strokes(frame, peak=235)[y:y+h, x:x+w]
            line = ellipsis(line, softer)
        lines.append(normalize_caption(line))
        scores.extend(confidence)
    if not lines:
        return "", 0
    return "\n".join(lines), round(
        100 * float(0.7 * np.mean(scores) + 0.3 * min(scores))
    )


def gap_mask(frame):
    """Try a single outlined line without splitting its horizontal strokes."""
    # Small punctuation loses brightness during compression.
    mask = white_strokes(frame, peak=235)
    x, y, w, h = cv2.boundingRect(mask)
    if h < 12 or not 1.5 * h <= w <= 36 * h or y == 0 or y + h == frame.shape[0]:
        return None
    if not 0.06 <= cv2.countNonZero(mask) / (w * h) <= 0.6:
        return None
    return mask


def read_gap(reader, mask):
    """Read a stable gap. Only reinsert punctuation with unambiguous alignment."""
    x, y, w, h = cv2.boundingRect(mask)
    ink = mask[y:y+h, x:x+w]
    runs = list(dot_runs(ink))
    if runs:
        # A long sequence of dots can overwhelm the line decoder. Compact
        # isolated glyphs and let PaddleOCR recognize their actual sequence.
        spans = []
        start = 0
        for left, right, _ in runs:
            spans.append(ink[:, start:left])
            start = right
        spans.append(ink[:, start:])
        glyphs = []
        for span in spans:
            if not span.size or not np.any(span):
                continue
            left, _, width, _ = cv2.boundingRect(span)
            if not 0.35 * h <= width <= 1.6 * h:
                return "", 0
            glyphs.append(span[:, left:left+width])
        if len(glyphs) < 2:
            return "", 0
        spacer = np.zeros((h, max(1, h // 8)), np.uint8)
        ink = np.hstack([part for glyph in glyphs for part in (glyph, spacer)][:-1])
    text, scores = read_strokes(reader, ink)
    if runs and len(scores) and scores.mean() < 0.90:
        # A wider border helps v6 distinguish compacted glyphs. Keep the
        # confidence threshold and require agreement with the first reading.
        pad = max(1, round(0.4 * h))
        alternate, confidence = engine.read_strip(reader, np.pad(ink, pad))
        if alternate == text and len(confidence) and confidence.mean() > scores.mean():
            scores = confidence
    if (not len(scores) or scores.mean() < 0.90 or min(scores) < 0.75
            or len(re.findall(r"[\u3400-\u9fff]", text)) < 2):
        return "", 0
    if runs:
        if len(text) != len(glyphs) or not re.fullmatch(r"[\u3400-\u9fff]+", text):
            return "", 0
        chars = iter(text)
        text = "……".join(next(chars) if span.size and np.any(span) else "" for span in spans)
    return normalize_caption(text), round(100 * float(0.7 * scores.mean() + 0.3 * min(scores)))


def stabilize(previous, current, following):
    """Replace one faded sample only if its strokes belong to a fuller neighbor."""
    text, _, mask = current
    if not text or mask is None or text in (previous[0], following[0]):
        return current
    size = cv2.countNonZero(mask)
    for neighbor in (previous, following):
        other = neighbor[2]
        if not neighbor[0] or other is None or other.shape != mask.shape:
            continue
        if 0 < size < 0.78 * cv2.countNonZero(other):
            overlap = cv2.countNonZero(cv2.bitwise_and(mask, other))
            if overlap >= 0.92 * size:
                return neighbor
    return current


class Reader:
    def __init__(self, reader, lang=None, *, fps=engine.DEFAULT_FPS, reader_id=None):
        self.reader = reader
        self.reader_id = reader_id
        self.lang = lang
        self.gap_samples = fps // 2
        self.last = None
        self.reading = ("", 0)
        self.sampled = -1

    def samples(self, frames):
        return self.finish((ms, f, self.read(ms, f)) for ms, f in frames)

    def finish(self, readings):
        """Look ahead one frame within each resumable chunk."""
        empty = ("", 0, None)
        previous = empty
        pending = None
        for ms, reading in self.with_gap_recovery(readings):
            if pending is not None:
                yield when, stabilize(previous, pending, reading)
                previous = pending
            when, pending = ms, reading
        if pending is not None:
            yield when, stabilize(previous, pending, empty)

    def with_gap_recovery(self, readings):
        """Only retry unread frames that show stable ink for half a second."""
        anchor = retry = None
        waiting = []
        for ms, frame, reading in readings:
            mask = None if reading[0] else gap_mask(frame)
            if anchor is not None and mask is not None:
                delta = cv2.countNonZero(cv2.bitwise_xor(anchor, mask))
                if delta <= cv2.countNonZero(anchor) * 0.10:
                    if retry is None:
                        waiting.append((ms, reading))
                        if len(waiting) == self.gap_samples:
                            text, score = read_gap(self.reader, anchor)
                            if text and self.lang == "chi_sim":
                                text = simplified(text)
                            retry = (text, score, anchor) if text else ()
                            for when, original in waiting:
                                yield when, retry or original
                            waiting.clear()
                    else:
                        yield ms, retry or reading
                    continue
            yield from waiting
            waiting.clear()
            anchor, retry = mask, None
            if mask is None:
                yield ms, reading
            else:
                waiting.append((ms, reading))
        yield from waiting

    def prepare(self, ms, frame):
        """Return the strokes and new boxes, or reuse the last recognition."""
        mask, boxes = bands(frame)
        if not boxes:
            self.last = None
            return None, None
        selected = np.zeros_like(mask)
        for x, y, w, h in boxes:
            selected[y : y + h, x : x + w] = mask[y : y + h, x : x + w]
        if self.last is not None and ms - self.sampled < 1250:
            delta = cv2.countNonZero(cv2.bitwise_xor(self.last, selected))
            if delta <= cv2.countNonZero(selected) * 0.06:
                return self.last, None
        self.last, self.sampled = selected, ms
        return selected, boxes

    def read(self, ms, frame):
        selected, boxes = self.prepare(ms, frame)
        if selected is None:
            return "", 0, None
        if boxes is None:
            return *self.reading, selected
        text, score = recognize(self.reader, frame, selected, boxes, self.reader_id)
        if self.lang == "chi_sim":
            text = simplified(text)
        self.reading = text, score
        return *self.reading, selected
