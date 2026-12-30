"""Look for stable English caption strokes between saved cues, without OCR calls."""
from contextlib import closing

import cv2
import numpy as np

import engine


SCAN_FPS = 30
MIN_MS = 130


def uncovered(rows, start, stop):
    """Complement of sorted cue intervals, including the intro and tail of the selected range."""
    cursor = start
    for row in rows:
        if row["start"] >= stop:
            break
        if row["start"] - cursor >= MIN_MS:
            yield cursor, row["start"]
        cursor = max(cursor, row["end"])
    if stop - cursor >= MIN_MS:
        yield cursor, stop


def lettering(frame):
    # A centered row of distinct, similarly sized glyphs with a shared baseline
    # is much stronger evidence than a high-contrast reflection or a logo.
    result = engine.outlined_english(frame)
    if result is None or result[0] is None:
        return None
    mask = result[0]
    width = mask.shape[1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, area = stats.T
    chars = np.flatnonzero((h >= 7) & (w >= 2) & (w <= 1.6*h) &
                           (area >= 1.6*h) & (area <= .9*h*w))
    chars = chars[chars != 0]
    if len(chars) < 2:
        return None
    bottom = y + h
    keep = np.zeros(len(stats), np.uint8)
    for i in chars:
        if abs(2*x[i] + w[i] - width) > .42*width:
            continue
        line = chars[(abs(bottom[chars] - bottom[i]) <= .27*h[i]) &
                     (h[chars] >= .6*h[i]) & (h[chars] <= 1.65*h[i]) &
                     (abs(x[chars] - x[i]) <= 2.5*h[i])]
        if len(line) >= 2:
            keep[line] = 255
    return keep[labels] if keep.any() else None


def candidates(job, gaps, cancelled, checkpoint):
    """Stream one decode. Only inspect uncovered samples and retain a single stroke mask."""
    if not gaps:
        return
    anchor = None
    index = 0
    # Anchor the sampling grid to video time, independent of the OCR start
    # offset, so a resumed scan hits exactly the same frames.
    start, stop = gaps[0][0] // 1000 * 1000, gaps[-1][1]
    with closing(engine.frames(job, start, stop, scan_fps=SCAN_FPS)) as frames:
        for ms, frame in frames:
            if cancelled():
                return
            while ms >= gaps[index][1]:
                end = gaps[index][1]
                if anchor is not None and end - first >= MIN_MS:
                    yield first, end
                anchor = None
                index += 1
                checkpoint(end)
                if index == len(gaps):
                    return
            if ms < gaps[index][0]:
                continue
            ink = lettering(frame)
            if anchor is not None:
                if ink is not None and cv2.countNonZero(anchor & ink) >= .68 * max(
                        cv2.countNonZero(anchor), cv2.countNonZero(ink)):
                    continue
                if ms - first >= MIN_MS:
                    yield first, ms
            first, anchor = ms, ink
            if ink is None:
                # Long stretches without dialogue can be resumed from a blank frame.
                checkpoint(ms)
        if anchor is not None and stop - first >= MIN_MS:
            yield first, stop
