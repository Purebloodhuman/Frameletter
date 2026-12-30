"""Estimate a fixed burned-in subtitle band from a bounded sample of video frames."""
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from PIL import Image

import engine


def sample_times(start, end):
    # Midpoints avoid the leading fade and never sample outside the requested interval.
    count = min(20, max(3, math.ceil((end - start) / 350)))
    return sorted({start + (2 * i + 1) * (end - start) // (2 * count) for i in range(count)})


def sample_frame(job, ms):
    scale = min(1, 1100 / job["width"], 960 / job["height"])
    w, h = [max(2, round(job[key] * scale)) for key in ("width", "height")]
    command = engine.decoder(job["path"], ms) + [
        "-frames:v", "1", "-vf", f"scale={w}:{h},format=gray",
        "-threads", "1", "-f", "rawvideo", "pipe:1",
    ]
    try:
        raw = subprocess.check_output(command, stderr=subprocess.DEVNULL, timeout=8,
                                      creationflags=engine.HIDDEN)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    if len(raw) != w * h:
        return None
    return np.frombuffer(raw, np.uint8).reshape(h, w)


@dataclass
class Line:
    ms: int
    x: int
    y: int
    w: int
    h: int
    quality: float

    @property
    def mid(self):
        return self.y + self.h / 2


def lines(gray, ms):
    """Join nearby letter-sized components on contrasting backgrounds into rows."""
    height, width = gray.shape
    # Use two polarities for light lettering and dark captions on light panels.
    for light in (True, False):
        image = gray if light else 255 - gray
        radius = max(3, round(min(width, height) / 125))
        bg = cv2.erode(image, np.ones((radius*2+1, radius*2+1), np.uint8))
        ink = cv2.bitwise_and(cv2.inRange(image, 163, 255), cv2.inRange(cv2.subtract(image, bg), 80, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        x, y, w, h, area = stats.T
        keep = ((h >= 3) & (h < max(42, height * .12)) & (w <= width * .1) &
                (area >= 5) & (w <= 5*h) & (h <= 20*w))
        keep[0] = False
        if keep.sum() < 3:
            continue
        ink = keep.astype(np.uint8)[labels]
        gap = max(16, round(min(height, width) * .035))
        joined = cv2.dilate(ink, np.ones((3, gap+1), np.uint8))
        _, _, boxes, _ = cv2.connectedComponentsWithStats(joined)
        for left, top, span, depth, _ in boxes[1:].tolist():
            if span < gap + .055 * width or depth < 9 or depth > max(42, .115 * height):
                continue
            roi = ink[top:top+depth, left:left+span]
            a, b, length, size = cv2.boundingRect(roi)
            if length < 2.25 * size or size < max(7, height * .012):
                continue
            fill = cv2.countNonZero(roi) / (length * size)
            if not .08 <= fill <= .79:
                continue
            gx, gy = left+a, top+b
            components = keep & (x >= gx) & (x+w <= gx+length) & (y >= gy) & (y+h <= gy+size)
            substantial = components & (h >= size*.44)
            if components.sum() < 3 or substantial.sum() < 2:
                continue
            mid = (gx + length / 2) / width
            if abs(mid - .5) > .32:
                continue
            score = min(1, length / (.28 * width)) * (1 - abs(mid-.5)*1.8)
            score *= min(1, substantial.sum()/6) * (1 if light else .75)
            yield Line(ms, gx, gy, length, size, float(score))


def clusters(frames):
    """Rank rows that recur at a consistent height and position across frames."""
    groups = []
    for ms, frame in frames:
        for line in sorted(lines(frame, ms), key=lambda r: -r.quality):
            for group in groups:
                anchor = group[0]
                if abs(line.mid-anchor.mid) <= .36 * anchor.h and .62 <= line.h/anchor.h <= 1.62:
                    if group[-1].ms != ms:
                        group.append(line)
                    break
            else:
                groups.append([line])
    height = frames[0][1].shape[0]

    def rank(group):
        y = group[0].mid / height
        prior = 1.25 if y > .59 else 1 if y < .35 else .85
        return sum(r.quality for r in group) * prior
    return sorted(groups, key=rank, reverse=True)


def matches(text, lang):
    if lang.startswith("chi_"):
        return any("\u3400" <= ch <= "\u9fff" for ch in text)
    if lang == "mya":
        return any("\u1000" <= ch <= "\u109f" for ch in text)
    return sum("a" <= ch <= "z" for ch in text.lower()) >= 2


def check_line(frame, line, lang, model, api):
    crop = engine.line_crop(frame, (line.x, line.y, line.w, line.h), .13)
    if model is not None:
        text, scores = engine.read_strip(model, crop)
        if not len(scores) or scores.mean() < .76:
            return ""
    elif lang == "mya":
        score, text = max(engine.burmese_readings(api, crop), default=(0, ""))
        if score < 32:
            return ""
    else:
        api.SetImage(Image.fromarray(crop))
        text = api.GetUTF8Text().strip()
        if api.MeanTextConf() < 32:
            return ""
    return "".join(c.lower() for c in text if c.isalnum()) if matches(text, lang) else ""


def locate(frames, lang, model, api=None):
    """Verify short-listed rows locally, then include adjacent dialogue in the same script."""
    height, width = frames[0][1].shape
    by_time = dict(frames)
    groups = clusters(frames)
    anchor = None
    for group in groups[:5]:
        if len(group) < max(2, math.ceil(.15 * len(frames))) or sum(r.quality for r in group) < .52:
            continue
        # Choose widely different line lengths first. A fixed watermark tends to
        # repeat both its bounding box and its reading across the whole video.
        candidates = sorted(group, key=lambda r: (r.w, r.ms))
        positions = np.linspace(0, len(candidates)-1, min(5, len(candidates)), dtype=int)
        candidates = sorted([candidates[k] for k in positions], key=lambda r: -r.quality)
        readings = set()
        for line in candidates:
            text = check_line(by_time[line.ms], line, lang, model, api)
            if text:
                readings.add(text)
            if len(readings) >= 2:
                break
        if len(readings) >= 2:
            anchor = group
            break
    if not anchor:
        return None

    y = float(np.median([r.y for r in anchor]))
    size = float(np.median([r.h for r in anchor]))
    mid = y + size / 2
    top, bottom = y - .38*size, y + size*1.40
    members = {r.ms for r in anchor}
    examples = sorted(anchor, key=lambda r: -r.w)
    verified_top, verified_bottom = y, y + size
    for group in groups:
        if group is anchor:
            continue
        # A two-line caption can appear only once in the sample. Keep such
        # rows only when they accompany the main row and use the same script.
        paired = [r for r in group if r.ms in members and r.quality >= .24
                  and .69*size <= r.h <= 1.36*size and .88*size <= abs(r.mid-mid) <= 1.88*size]
        if not paired:
            continue
        verified = next((r for r in sorted(paired, key=lambda r: -r.quality)[:2]
                         if check_line(by_time[r.ms], r, lang, model, api)), None)
        if verified:
            top = min(top, verified.y - .30*size)
            bottom = max(bottom, verified.y + verified.h + .32*size)
            verified_top = min(verified_top, verified.y)
            verified_bottom = max(verified_bottom, verified.y + verified.h)
            examples.insert(0, verified)

    # A small pronunciation guide or a second language may sit just outside
    # the main caption. Don't let the safety margin reach into that row.
    for group in groups:
        if group is anchor or len(group) < 3 or sum(r.quality for r in group) < 1.2:
            continue
        neighbor = float(np.median([r.mid for r in group]))
        if neighbor < top and neighbor > top-size:
            top = min(verified_top - 1, max(top, float(np.median([r.y+r.h for r in group])) + 1))
        if bottom < neighbor < bottom + size:
            bottom = max(verified_bottom + 1, min(bottom, float(np.median([r.y for r in group])) - 1))
    # Short phrases can be much narrower than the longest line in a film.
    left = max(0, min(.05 * width, min(r.x for r in examples) - size))
    right = min(width, max(.95 * width, max(r.x+r.w for r in examples) + size))
    top, bottom = max(0, math.floor(top)), min(height, math.ceil(bottom))
    if bottom-top < .025*height or bottom-top > .40*height:
        return None
    # Spread the preview choices over time instead of showing repeated frames.
    samples = [examples[0].ms]
    while len(samples) < min(3, len(members)):
        samples.append(max(members - set(samples), key=lambda t: min(abs(t-u) for u in samples)))
    return dict(region=[left/width, top/height, (right-left)/width, (bottom-top)/height],
                examples=samples, hits=len(anchor))


def detect(job, start, end, lang):
    times = sample_times(start, end)
    with ThreadPoolExecutor(max_workers=3) as workers:
        samples = workers.map(lambda ms: sample_frame(job, ms), times)
        frames = [(ms, frame) for ms, frame in zip(times, samples) if frame is not None]
    if not frames:
        raise ValueError("No readable frames")
    # The multilingual Small model distinguishes English from Chinese even
    # on bilingual videos. Use the installed language pack for other setups.
    model = engine.installed_english_model() if lang != "mya" else None
    if model:
        result = locate(frames, lang, model)
    else:
        with engine.tesserocr.PyTessBaseAPI(path=str(engine.MODELS), lang=lang,
                                            psm=engine.tesserocr.PSM.SINGLE_LINE) as api:
            result = locate(frames, lang, None, api)
    return dict(sampled=len(frames), **(result or {"region": None}))
