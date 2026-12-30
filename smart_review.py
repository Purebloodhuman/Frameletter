"""Local checks for Smart review. No provider calls or subtitle edits here."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from difflib import SequenceMatcher
import hashlib
import json
import re
import unicodedata

import chinese
import engine as e
from grouping import CaptionGroup
from pipeline import Paused

LANGUAGES = {"eng": "english", "chi_sim": "chinese", "chi_tra": "chinese"}
DEFAULTS = {
    f"smart_{language}_{option}": language == "chinese" or option == "parallel"
    for language in ("english", "chinese")
    for option in ("parallel", "selective", "combine")
}


def options(settings, lang):
    prefix = f"smart_{LANGUAGES[lang]}_"
    return {k[len(prefix):]: settings[k] for k in DEFAULTS if k.startswith(prefix)}


def signature(rows, selective):
    # Keep the cache local to this job. A manual edit, deletion, or retiming
    # invalidates the index mapping. Combining batches doesn't affect selection.
    data = json.dumps([1, selective, rows], ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def norm(text):
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans("‘’“”", "''\"\""))
    return " ".join(text.split())


def content(text):
    return "".join(c for c in norm(text) if c.isalnum()).lower()


def signals(row, english):
    start, end, text, score = row
    length = len(content(text))
    dense = length > max(14, (end - start) * (.027 if english else .012))
    suspect = (length <= 1 or end - start <= 400 or len(text.splitlines()) > 2 or
               re.search(r"[|~_=<>^@#\\]|(?<!\.)\.\.(?!\.)|([,，。])\1", text))
    if english:
        suspect = suspect or re.search(r"[^\x00-\x7F“”‘’…—–♪♫]|[A-Za-z]\d|\d[A-Za-z]|(?i:\b\w+['’]l\b)|[a-z][A-Z]", text)
        suspect = suspect or (re.search(r"\b[b-hj-zB-HJ-Z]\b(?!['’.-])", text)
                              and not re.search(r"['’][std]\b", text))
    else:
        suspect = suspect or re.search(r"[a-zA-Z]|[\u3400-\u9fff]\s+[\u3400-\u9fff]", text)
    probe = suspect or score < 98 or dense or (not english and not re.search(r"[，。？！，、：；…！?!,.：“”」]$", text))
    flag = (suspect or score < 80 or (score < 95 and dense)
            or text.count("(") != text.count(")") or text.count("“") != text.count("”")
            or (english and re.search(r"[A-Za-z][,;:!?][A-Za-z]", text)))
    return bool(flag), bool(probe)


def select(rows, english, conflicts):
    chosen, last = set(), {}
    previous = ""
    for i, row in enumerate(rows):
        a, b, text, _ = row
        key, letters = norm(text), content(text)
        if signals(row, english)[0] or (a, b) in conflicts:
            chosen.add(i)
        if previous and letters and 0 <= a - rows[i-1][1] <= 500:
            if ((min(len(letters), len(previous)) >= 3 and (letters in previous or previous in letters))
                    or SequenceMatcher(None, previous, letters).ratio() >= .82):
                chosen.update((i-1, i))
        if key in last and len(letters) >= 10:
            j = last[key]
            if i-j <= 5 and a-rows[j][1] <= 5000:
                chosen.update((j, i))
        last[key] = i
        previous = letters
    return sorted(chosen)


def english_conflict(row, frames):
    _, _, text, score = row
    for reader_id, frame in zip((e.ENGLISH_V4, e.ENGLISH_V6), frames):
        model = e.installed_english_model(reader_id)
        if model is None:
            raise MissingReader()
        line, confidence, minimum, edge = e.cross_read(frame, model)
        if confidence >= 85 and norm(line) != norm(text):
            return True
        if reader_id == e.ENGLISH_V6 and (edge or (score < 95 and minimum < .80)):
            return True
    return False


def chinese_lines(samples, lang, fps):
    model = chinese.model("ppocr-v5")
    if model is None:
        raise MissingReader()
    reader = chinese.Reader(model, lang, fps=fps, reader_id="ppocr-v5")
    group = CaptionGroup(None)
    for ms, (text, score, mask) in reader.samples(samples):
        closed = group.observe(ms, ms + e.sample_step(fps), (text, text, score), mask)
        if closed:
            yield closed
    if group.cue:
        yield group.cue


class MissingReader(Exception):
    pass


class Analysis:
    """Share decoded frames during extraction or replay the same checks on saved cues."""

    def __init__(self, job, selective, cancel):
        self.lang = job["lang"]
        self.english = self.lang == "eng"
        self.selective = selective
        self.cancel = cancel
        self.fps = job["fps"]
        self.step = e.sample_step(self.fps)
        self.start = self.cursor = job["ocr_start"]
        self.stop = e.extraction_end(job)
        self.frames = deque()
        self.tasks = deque()
        self.pending_bytes = 0
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.conflicts = set()
        self.gaps = []
        self.failed = False

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.frames.clear()

    def observe(self, ms, frame):
        if self.failed:
            return
        self.frames.append((ms, frame))
        # A decoder can run far ahead on very large crops. Defer the checks
        # to review time rather than keep unbounded video data in memory.
        if len(self.frames) * frame.nbytes > 160 * 1024**2:
            self.failed = True
            self.frames.clear()

    def drain(self):
        row, future, size = self.tasks.popleft()
        self.pending_bytes -= size
        if row is None:
            self.gaps.extend(future.result())
        elif future.result():
            self.conflicts.add(row[:2])

    def check(self, row, samples):
        if self.cancel.is_set():
            raise Paused
        if self.english:
            return english_conflict(row, samples)
        readings = list(chinese_lines(samples, self.lang, self.fps))
        if row is None:
            return [[max(self.start, r["start"]), min(self.stop, r["end"])]
                    for r in readings if r["end"] - r["start"] >= 400]
        best = max(readings, key=lambda r: r["end"]-r["start"], default=None)
        return not best or norm(best["text"]) != norm(row[2])

    def submit(self, row, samples):
        if not samples:
            return
        size = len(samples) * (samples[0] if self.english else samples[0][1]).nbytes
        self.pending_bytes += size
        self.tasks.append((row, self.pool.submit(self.check, row, samples), size))
        while self.tasks and (len(self.tasks) >= 12 or self.pending_bytes > 48 * 1024**2):
            self.drain()

    def take(self, end):
        while self.frames and self.frames[0][0] < end:
            yield self.frames.popleft()

    def gap(self, end):
        while self.cursor < end:
            stop = min(end, self.cursor + e.CHUNK)
            frames = list(self.take(stop))
            if not self.english and stop-self.cursor >= 400:
                self.submit(None, frames)
            self.cursor = stop

    def cue(self, row):
        a, b, _, _ = row
        self.gap(a)
        frames = list(self.take(b))
        self.cursor = max(b, self.cursor)
        if not frames or (self.selective and not signals(row, self.english)[1]):
            return
        if self.english:
            self.submit(row, [frames[int(len(frames)*p)][1] for p in (.33, .67)])
        else:
            self.submit(row, frames[:self.fps*5])

    def result(self, rows):
        if self.failed:
            return None
        self.gap(self.stop)
        while self.tasks:
            self.drain()
        if self.cancel.is_set():
            raise Paused
        return dict(signature=signature(rows, self.selective),
                    selected=select(rows, self.english, self.conflicts), gaps=self.gaps)

    def extracted(self, cue, through):
        """A secondary reader failure should never interrupt primary extraction."""
        if self.failed:
            return
        try:
            if cue:
                self.cue(tuple(cue[k] for k in ("start", "end", "text", "score")))
            if through - self.cursor >= e.CHUNK:
                self.gap(through)
        except Exception:
            self.failed = True


def analyze(job, rows, selective, cancel, checkpoint):
    """Saved runs, changed timelines and resumed extractions use a fresh local scan."""
    with closing(Analysis(job, selective, cancel)) as analysis:
        index = 0
        with closing(e.frames(job, analysis.start, analysis.stop)) as frames:
            for ms, frame in frames:
                if cancel.is_set():
                    raise Paused
                if index < len(rows) and rows[index][0] <= ms < rows[index][1]:
                    a, b, _, _ = rows[index]
                    # Keep at most the two sample frames for unusually long English cues.
                    if analysis.english:
                        if any(ms <= a+(b-a)*p < ms+analysis.step for p in (.33, .67)):
                            analysis.observe(ms, frame)
                    elif ms < a+5000:
                        analysis.observe(ms, frame)
                elif not analysis.english:
                    analysis.observe(ms, frame)
                while index < len(rows) and rows[index][1] <= ms+analysis.step:
                    analysis.cue(rows[index])
                    index += 1
                if index == len(rows) or rows[index][0] > ms:
                    if ms + analysis.step - analysis.cursor >= e.CHUNK:
                        analysis.gap(ms+analysis.step)
                checkpoint(ms)
        return analysis.result(rows)
