"""Continuous local extraction with bounded read-ahead and ordered OCR results."""

from collections import deque
from contextlib import closing
from itertools import groupby

import cv2

import ocr_batch
import ocr_readers as readers
import engine as e
import performance as perf


class Paused(Exception):
    pass


class WorkerError(Exception):
    pass


class Block:
    """One ordered group sent to a worker. Flush a partial group on first use."""

    def __init__(self, pool, func, limit):
        self.pool, self.func, self.limit = pool, func, limit
        self.items = []
        self.future = None

    def flush(self):
        if self.future is None:
            self.future = self.pool.submit(ocr_batch.read_block, self.func, self.items, self.limit)
            self.items = None


class Reading:
    def __init__(self, block, index):
        self.block, self.index = block, index

    def result(self, timeout):
        self.block.flush()
        return self.block.future.result(timeout=timeout)[self.index]


class BatchQueue:
    """Collect independent tasks for the same reader before matching crop widths."""

    def __init__(self, pool, limit, size):
        self.pool, self.limit, self.size = pool, limit, size
        self.block = None

    def submit(self, func, *args):
        if self.block is not None and self.block.func is not func:
            self.block.flush()
        if self.block is None or self.block.future is not None:
            self.block = Block(self.pool, func, self.limit)
        block = self.block
        reading = Reading(block, len(block.items))
        block.items.append(args)
        if len(block.items) >= self.size:
            block.flush()
        return reading


def stable(anchor, ink):
    """A few changed pixels are fine, a concentrated change can be a new digit."""
    size = cv2.countNonZero(anchor)
    if size < 350 or size > anchor.size * .42:
        return False
    delta = cv2.bitwise_xor(anchor, ink)
    diff = cv2.countNonZero(delta)
    if diff > size * .04:
        return False
    if diff < 6:
        return True
    local = cv2.boxFilter(delta, cv2.CV_32F, (10, 10), normalize=False)
    return cv2.minMaxLoc(local)[1] < 255 * 13


def segment(frames):
    def read(frame):
        return perf.read_frame(frame)

    def sharpness(index):
        frame = frames[index]
        edges = cv2.convertScaleAbs(cv2.Laplacian(frame, cv2.CV_16S))
        return cv2.mean(edges, mask=cv2.inRange(frame, 200, 255))[0]

    if len(frames) <= 2:
        return [read(f) for f in frames]
    mid = len(frames) // 2
    # Check one clear image from each half. Reuse only confident agreement.
    indices = [max(part, key=sharpness) for part in (range(mid), range(mid, len(frames)))]
    pair = {i: read(frames[i]) for i in indices}
    first, last = pair.values()
    if first[0] and first[0] == last[0] and min(first[1], last[1]) >= 90:
        return [max(pair.values(), key=lambda p: p[1])] * len(frames)
    return [pair[i] if i in pair else read(f) for i, f in enumerate(frames)]


def submit(pool, func, *args):
    try:
        return pool.submit(func, *args)
    except Exception as exc:
        raise WorkerError from exc


def result(future):
    try:
        return future.result(timeout=90)
    except Exception as exc:
        raise WorkerError from exc


def read_prepared(frames, pool, reader, depth):
    """Keep temporal decisions ordered while independent reads run in parallel."""
    queue = deque()
    last = None

    def drain():
        ms, frame, task = queue.popleft()
        return ms, frame, result(task) if task else ("", 0, None)

    for ms, frame in frames:
        args = reader.prepare(ms, frame)
        if args is None:
            last = None
        elif args is not readers.REUSE:
            last = submit(pool, perf.read_frame, frame, *args)
        queue.append((ms, frame, last))
        if len(queue) >= depth:
            yield drain()
    while queue:
        yield drain()


def read_groups(groups, pool, depth):
    """Prefetch representative inputs and replay each result at its original timestamps."""
    queue = deque()

    def drain():
        times, task = queue.popleft()
        reading = result(task) if task is not None else ("", 0, None)
        for ms in times:
            yield ms, reading

    for times, payload in groups:
        task = submit(pool, perf.read_frame, payload) if payload is not None else None
        queue.append((times, task))
        if len(queue) >= depth:
            yield from drain()
    while queue:
        yield from drain()


def read_segments(frames, pool, detect, depth, maximum, capacity, latency, *, keep_frames=False):
    queue = deque()
    queued = 0
    items, offsets = [], []
    previous = anchor = None

    def size():
        return len(offsets) if keep_frames else len(items)

    def enqueue():
        nonlocal queued, items, offsets
        weight = size()
        queue.append((submit(pool, segment, items), offsets, weight))
        queued += weight
        items, offsets = [], []

    def drain():
        nonlocal queued
        future, labels, size = queue.popleft()
        queued -= size
        readings = result(future)
        for when, index, image in labels:
            reading = readings[index]
            yield when, (*reading, image) if keep_frames else reading

    for ms, frame in frames:
        sig = e.signature(frame)
        if not e.same_frame(previous, sig):
            ink = cv2.inRange(frame, 200, 255) if detect else None
            if items and (not detect or len(items) >= maximum or not stable(anchor, ink)):
                enqueue()
                if len(queue) >= depth:
                    yield from drain()
            if not items:
                anchor = ink
            items.append(frame)
            previous = sig
        # Reusing the text is fine, but punctuation needs independent images
        # even when two timestamps have the same coarse frame signature.
        offsets.append((ms, len(items) - 1, frame if keep_frames else None))
        # Bound latency even when a long still image never changes.
        if len(offsets) >= 32 or (keep_frames and size() >= capacity):
            enqueue()
            previous = None
        while queue and (len(queue) >= depth or queued + size() >= capacity
                         or ms - queue[0][1][0][0] >= latency):
            yield from drain()
    if items:
        enqueue()
    while queue:
        yield from drain()


def prefetched(frames, pool, reader, count, pixels, detect, limit, *, keep_frames=False):
    """Use the same bounded work queue for extraction and hardware calibration."""
    capacity = max(1, (48 * 2**20) // pixels)
    depth = min(count * 3, capacity)
    maximum = min(16, capacity // depth)
    latency = e.CHUNK
    if limit is not None:
        # A second wave of blocks allows independent reads to find compatible batches.
        capacity = max(1, (96 * 2**20) // pixels)
        block = min(32, max(1, capacity // count))
        pool = BatchQueue(pool, limit, block)
        depth = (count + 1) * block
        latency = 180_000
    if reader is not None:
        return read_prepared(frames, pool, reader, min(1024, capacity, depth * 5))
    return read_segments(frames, pool, detect, 2 * depth if limit is not None else depth,
                         maximum, capacity, latency, keep_frames=keep_frames)


def local_chunks(job, adapter, count, detect, cancel, limit=e.MAX_OCR_BATCH, observe_frame=None):
    """Prefetch cropped frames into a bounded pool while FFmpeg continues decoding."""
    lang = job["lang"]
    spec = readers.resolve(lang, job["model"])
    reader = spec.coordinator(lang, job["fps"])
    _, width, height = e.crop_filter(job)

    def checked(scan):
        for ms, frame in scan:
            if cancel.is_set():
                raise Paused
            if observe_frame is not None:
                observe_frame(ms, frame)
            yield ms, frame

    # Anchor checkpoints to the seek position, including fractional start times.
    origin, end = job["pos"], e.extraction_end(job)
    with perf.workers(count, adapter, lang, spec) as pool, closing(
        e.frames(job, origin, end)
    ) as scan:
        frames = checked(scan)
        if spec.groups:
            groups = spec.groups(frames, detect and spec.detect_changes, job["fps"], job)
            stream = read_groups(groups, pool, count * 3)
        else:
            stream = prefetched(frames, pool, reader, count, width * height,
                                detect and spec.detect_changes, limit if spec.batching else None,
                                keep_frames=lang == "eng")
        last = origin
        for start, group in groupby(stream, key=lambda row: origin + (row[0] - origin) // e.CHUNK * e.CHUNK):
            yield start, reader.finish(group) if reader else group
            last = start + e.CHUNK
        # FFmpeg can round a fractional final frame down to zero samples.
        if last < end:
            if end - last > e.sample_step(job["fps"]):
                raise ValueError("Incomplete video")
            yield last, ()
