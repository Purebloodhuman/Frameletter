"""Burmese line isolation and local CPU recognition for cropped grayscale video."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import engine

KRAKEN = "kraken"
BURVISION = "burvision"
MODELS = Path(__file__).resolve().parent / "models" / "burmese"
CHECKSUMS = {
    "burvision.onnx": "aa97ed306f275cd96bc56fa792a3b4408f813625ad41eb123677800845eb415f",
    "burvision.txt": "62ca22af0c52f30639d627069aaac473f2c13ab6e0eefe065ef3a77b948dfff2",
    "kraken.json": "c8acd4e92d3ec5ad61e289553eead904b03e155e4a3e425f377aa40d37220839",
    "kraken.onnx": "eadfbc374d878b8d040876509690db40f06bff2970a9cda5f8fe722384e1eb1c",
}
LINE = 74
_RING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_THIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def vocabulary(model):
    if model == KRAKEN:
        codec = json.loads((MODELS / "kraken.json").read_text(encoding="utf8"))
        return [""] + [codec[str(i)] for i in range(1, 119)]
    if model == BURVISION:
        return [""] + (MODELS / "burvision.txt").read_text(encoding="utf8").splitlines() + [" "]
    raise ValueError("Unknown Burmese model")


@lru_cache(maxsize=2)
def available(model):
    try:
        import onnxruntime

        for filename, expected in CHECKSUMS.items():
            if filename.startswith(model + "."):
                with (MODELS / filename).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        return False
        return bool(vocabulary(model))
    except (OSError, ImportError, KeyError, ValueError):
        return False


def stroke_radius(crop):
    """Estimate stroke radius at local distance maxima before resizing."""
    distance = cv2.distanceTransform(cv2.inRange(crop, 120, 255), cv2.DIST_L2, 5)
    ridges = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8))) & (distance > 1)
    return float(np.median(distance[ridges])) if ridges.any() else 0.0


def adaptive_ink(crop, radius=None):
    if radius is None:
        radius = stroke_radius(crop)
    if radius >= 3:
        return cv2.erode(crop, _THIN)
    return crop


class Reader:
    def __init__(self, spec, lang, adapter):
        import onnxruntime as ort

        self.plain = None
        self.alphabet = vocabulary(spec.model)
        self.burvision = spec.model == BURVISION
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(MODELS / (spec.model + ".onnx")), opts, providers=["CPUExecutionProvider"]
        )
        self.name = self.session.get_inputs()[0].name

    def recognize(self, crop, stretch=1.0, pad=3):
        img = cv2.copyMakeBorder(crop, pad, pad, 24, 24, cv2.BORDER_CONSTANT)
        width = round(img.shape[1] * 48 * stretch / img.shape[0])
        resized = cv2.resize(img, (width, 48), interpolation=cv2.INTER_LANCZOS4)
        tensor = resized[None, None].astype(np.float32) / 255
        if self.burvision:
            tensor = np.repeat(1 - tensor, 3, axis=1) * 2 - 1
            tensor = np.pad(tensor, ((0, 0), (0, 0), (0, 0), (0, -width % 8)))
        probs = self.session.run(None, {self.name: tensor})[0][0]
        text, scores = engine.decode_strip(probs, self.alphabet)
        if not len(scores):
            return "", 0.0, 0.0
        return text, float(scores.mean()), float(scores.min())

    def line(self, crop):
        radius = stroke_radius(crop)
        primary = adaptive_ink(crop, radius)
        text, mean, weakest = self.recognize(primary)
        # A high mean can hide an uncertain mark in a long line.
        confidence = 0.70 * mean + 0.30 * weakest
        if not text or self.burvision:
            return text, confidence
        # Borderline strokes change the most around the thinning threshold.
        if not 2.6 <= radius <= 3.4 and weakest >= 0.55:
            return text, confidence

        # Give neighboring strokes more horizontal space. Check stacks, medial
        # signs and tightly packed vowel marks even when the mean looks good.
        complex_marks = any(ch in text for ch in "\u1039\u103d\u1036")
        short_vowels = len(text) <= 16 and "\u1030" in text
        if not (complex_marks or short_vowels or weakest < 0.65 or any(ch in text for ch in "‘’“”")):
            return text, confidence
        lighter = crop
        if primary is not crop and not short_vowels:
            lighter = cv2.erode(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        alt, alt_mean, alt_min = self.recognize(lighter, 1.2)
        if alt == text:
            return text, max(confidence, 0.70 * alt_mean + 0.30 * alt_min)

        # Require agreement between two distinct views before changing text.
        # Preserve the primary reading when the evidence is inconclusive.
        if short_vowels and primary is not crop:
            vote, vote_mean, vote_min = self.recognize(primary, pad=0)
        elif len(alt) > len(text) and lighter is not crop:
            vote, vote_mean, vote_min = self.recognize(crop, 1.2)
        else:
            vote, vote_mean, vote_min = self.recognize(primary, 1.25)
        if vote == text:
            return text, confidence
        # A stacked pair may have two uncertain consonants. Accept a
        # substitution only when both views support every symbol.
        stack_vote = (
            "\u1039" in alt
            and "\u1039" in text
            and len(alt) == len(text)
            and min(alt_mean, vote_mean) >= 0.95
            and min(alt_min, vote_min) >= 0.50
        )
        # Stretching can turn the short lower vowel of a diphthong into a long one.
        if (
            alt
            and vote == alt
            and min(alt_mean, vote_mean) >= 0.90
            and abs(len(text) - len(alt)) <= 2
            and not ("\u102d\u1030" in alt and "\u102d\u1030" not in text)
            and (stack_vote or max(alt_min, vote_min) >= 0.60)
        ):
            return alt, min(alt_mean, vote_mean, 0.70 * alt_mean + 0.30 * max(alt_min, vote_min))
        return text, min(0.79, confidence)

    def __call__(self, lines):
        if isinstance(lines, np.ndarray):
            # A flat panel without outlines needs the original image, not a stroke mask.
            if self.plain is None:
                self.plain = engine.tesserocr.PyTessBaseAPI(
                    path=str(engine.MODELS), lang="mya", psm=engine.tesserocr.PSM.SINGLE_BLOCK
                )
            text, score, _ = engine.local_read(self.plain, lines, "mya", model=None)
            return text, score, None
        answers = [self.line(crop) for crop in lines]
        text = "\n".join(t for t, _ in answers if t)
        score = sum(v for _, v in answers) / len(answers)
        weakest = min(v for _, v in answers)
        if weakest < 0.80:
            score = weakest
        return text, round(100 * score), None


def outlined_rows(frame):
    """Locate complete outlined components before splitting stacked rows."""
    height, width = frame.shape
    center = frame[:, max(0, width // 2 - 150) : width // 2 + 150]
    if cv2.countNonZero(cv2.inRange(center, 175, 255)) < 120:
        return
    # Ignore bright scenery without a nearby dark border.
    dark = cv2.erode(center, np.ones((13, 13), np.uint8))
    if np.count_nonzero((center > 165) & (dark < 25)) < 180:
        return
    ink = cv2.inRange(frame, 117, 255)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    x, top, w, h, area = stats.T
    low = cv2.erode(frame, np.ones((13, 13), np.uint8))
    outside = cv2.dilate(ink, np.ones((5, 5), np.uint8))
    bad = cv2.dilate((~outside) & cv2.inRange(frame, 38, 255), _RING)
    good = (frame > 159) & (low < 25) & (bad == 0)
    totals = np.bincount(labels[good], minlength=n)
    ids = np.flatnonzero(
        (area >= 32) & (h >= 5) & (h < LINE) & (top > 0) & (top + h < height) & (totals > 0.60 * area)
    )
    if not len(ids):
        return
    # Thin square characters can belong to a second, Chinese subtitle track.
    # Measure stroke thickness before resizing or thinning the letters.
    core = cv2.erode(ink, np.ones((3, 3), np.uint8))
    solid = np.bincount(labels[core > 0], minlength=n)
    density = solid / np.maximum(1, area)
    # Reject holes of bright background enclosed by adjacent lines and
    # isolated thin lettering alongside heavier Burmese strokes.
    if np.median(density[ids]) < 0.70:
        ids = ids[(density[ids] < 0.77) | (w[ids] <= 2 * h[ids])]
    rows = _row_candidates(ids, stats, density, solid, height, width)
    result = []
    for _, a, b, part in sorted(rows, key=lambda item: -item[0]):
        y = (a + b) // 2 - LINE // 2
        if any(abs(y - other) < 42 for other, _, _ in result):
            continue
        if 162 <= height <= 171:
            # Keep the original alignment for regular two-row selections.
            fixed = 13 if y < 50 else 87
            if fixed + 3 <= a and b <= fixed + LINE - 3:
                y = fixed
        left = max(0, int(x[part].min()) - 2)
        right = min(width, int((x + w)[part].max()) + 2)
        start, stop = max(0, y + 3), min(height, y + LINE - 3)
        lut = np.zeros(n, np.uint8)
        lut[part] = 255
        region = np.s_[start:stop, left:right]
        keep = cv2.dilate(lut[labels[region]], np.ones((3, 3), np.uint8))
        crop = cv2.convertScaleAbs(frame[region] & keep, alpha=255 / 225)
        crop = cv2.copyMakeBorder(crop, start - y - 3, y + LINE - 3 - stop, 0, 0, cv2.BORDER_CONSTANT)
        result.append((y, left, crop))
    yield from sorted(result, key=lambda item: item[0])


def _row_candidates(ids, stats, density, solid, height, width):
    x, top, w, h, area = stats.T
    # Find the strongest shared baseline and assign complete shapes to it.
    # This keeps marks on the correct row, even when the background is white.
    middle = top + h // 2
    rows = []
    while len(ids) and len(rows) < 4:
        weights = np.bincount(middle[ids], weights=area[ids], minlength=height)
        peak = int(np.convolve(weights, np.ones(min(19, height)), mode="same").argmax())
        body_ids = ids[np.abs(middle[ids] - peak) <= 10]
        peak = (int(top[body_ids].min()) + int((top + h)[body_ids].max())) // 2
        nearby = np.abs(middle[ids] - peak) <= 31
        group, ids = ids[nearby], ids[~nearby]
        group = group[np.argsort(x[group])]
        gaps = x[group[1:]] - np.maximum.accumulate((x + w)[group])[:-1]
        best = None
        for part in np.split(group, np.flatnonzero(gaps > 60) + 1):
            if np.median(density[part]) > 0.46:
                part = part[(density[part] > 0.34) | ((h[part] < 18) & (w[part] < 18))]
            l, r = int(x[part].min()), int((x + w)[part].max())
            weight = area[part].sum()
            if abs(l + r - width) > 90 or weight < 325 or h[part].max() < 18 or r - l < 21:
                continue
            if best is None or weight > best[0]:
                best = weight, part
        if best is None:
            continue
        weight, part = best
        a, b = int(top[part].min()), int((top + h)[part].max())
        body = part[h[part] >= 16]
        squares = (w[body] <= 1.2 * h[body]) & (h[body] >= 20)
        ratio = solid[part].sum() / weight
        square_row = (
            np.median(density[body]) < 0.43
            and squares.mean() >= 0.6
            and np.median(h[body]) <= 40
            and (b - a <= 39 or (squares.sum() >= 5 and squares.mean() >= 0.75))
        )
        if ratio < 0.33 or square_row:
            continue
        rows.append((weight, a, b, part))

    return rows


def windows(frame, scale):
    height, width = frame.shape
    if 162 <= height <= 195 and width >= 24:
        if height > 171:
            width = min(width, max(10, round(width * 171 / height / 10) * 10))
            frame = cv2.resize(frame, (width, 171), interpolation=cv2.INTER_AREA)
    elif scale < 1:
        dims = (max(1, round(width * scale)), max(1, round(height * scale)))
        frame = cv2.resize(frame, dims, interpolation=cv2.INTER_AREA)
    yield from outlined_rows(frame)


def isolate(frame, scale):
    lines = list(windows(frame, scale))
    if not lines:
        # Plain captions on uniform panels may lack a black outline.
        if frame.max() < 175 or np.percentile(frame[::6, ::6], 85) > 68:
            return (), None
        ink = cv2.inRange(frame, 145, 255)
        x, y, w, h = cv2.boundingRect(ink)
        if (
            y == 0
            or y + h == len(frame)
            or h < 12
            or w < 14
            or abs(2 * x + w - frame.shape[1]) > frame.shape[1] * 0.12
        ):
            return (), None
        if h > 100 or cv2.countNonZero(ink) < 0.07 * w * h:
            return (), None
        if np.std(frame[frame < 85]) > 2.5:
            return (), None
        return frame, ink
    # Compare strokes at their frame positions so a small shift in the
    # detector window cannot turn a held subtitle into multiple readings.
    mask = np.zeros(frame.shape, np.uint8)
    for y, x, crop in lines:
        top = y + 3
        start, stop = max(0, top), min(len(frame), top + len(crop))
        if start < stop:
            mask[start:stop, x : x + crop.shape[1]] |= crop[start - top : stop - top] > 120
    return tuple(c for _, _, c in lines), mask


def groups(frames, detect, fps, job):
    """Recognize the middle sample of each stable caption, bounding long stills."""
    _, _, _, height = json.loads(job["region"])
    # Keep outline width and line spacing comparable across crop widths.
    scale = min(1, 795 * height / engine.crop_filter(job)[2])
    times, samples = [], []
    anchor = None
    for ms, frame in frames:
        crops, mask = isolate(frame, scale)
        if times and (
            not detect
            or len(times) >= fps * 8
            or mask is None
            or len(crops) != len(samples[0])
            or mask.shape != anchor.shape
            or np.count_nonzero(anchor ^ mask) > 0.37 * np.count_nonzero(anchor)
        ):
            yield times, samples[len(times) // 2]
            times, samples = [], []
        if mask is None:
            yield [ms], None
            continue
        if not times:
            anchor = mask
        times.append(ms)
        samples.append(crops)
    if times:
        yield times, samples[len(times) // 2]
