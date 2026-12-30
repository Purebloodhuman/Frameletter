"""Local OCR calibration. Only the worker processes load the optional GPU runtime."""

import ctypes as ct
import multiprocessing as mp
import os
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

import engine as e
import ocr_readers as readers

MAX_WORKERS = 8
# Keep the optimized v4 reader's existing batch keys (20, 22, ..., 34).
PROFILES = {"english": 36, "chinese": 37, "english_v4": 20}
# Saved profile -> representative reader, language, repeats, timed captions.
SAMPLES = {
    "english": (e.ENGLISH_V6, "eng", 2, 384),
    "chinese": (e.CHINESE_V6, "chi_sim", 4, 192),
    "english_v4": (e.ENGLISH_V4, "eng", 2, 384),
}
DML = e.ROOT / ".runtime/directml"


def calibration_id(profile, batch):
    return PROFILES[profile] + 2 * (e.MAX_OCR_BATCH - batch)


def gpu_adapter():
    """Use DXGI's device order, preferring the largest dedicated graphics memory."""
    if sys.platform != "win32" or not (DML / "onnxruntime").is_dir():
        return None

    class Description(ct.Structure):
        _fields_ = [
            ("name", ct.c_wchar * 128), ("ids", ct.c_uint32 * 4),
            ("dedicated", ct.c_size_t), ("system", ct.c_size_t),
            ("shared", ct.c_size_t), ("luid", ct.c_uint32 * 2), ("flags", ct.c_uint32),
        ]

    def method(obj, index, *args):
        table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
        return ct.WINFUNCTYPE(ct.c_long, ct.c_void_p, *args)(table[index])

    factory = ct.c_void_p()
    try:
        iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
        if ct.windll.dxgi.CreateDXGIFactory1(iid, ct.byref(factory)):
            return None
        candidates = []
        try:
            enum = method(factory, 12, ct.c_uint, ct.POINTER(ct.c_void_p))
            for index in range(32):
                adapter = ct.c_void_p()
                if enum(factory, index, ct.byref(adapter)):
                    break
                try:
                    desc = Description()
                    describe = method(adapter, 10, ct.POINTER(Description))
                    if not describe(adapter, ct.byref(desc)) and not desc.flags & 2:
                        candidates.append((desc.dedicated, index))
                finally:
                    method(adapter, 2)(adapter)
        finally:
            method(factory, 2)(factory)
        return max(candidates)[1] if candidates else None
    except (OSError, AttributeError, ValueError):
        return None


def worker_limit():
    """Budget two inference threads and memory for each reader, leaving OS headroom."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    limit = max(1, min(6, count // 2))
    if sys.platform == "win32":
        # MEMORYSTATUSEX starts with two DWORDs, total RAM and available RAM.
        status = (ct.c_uint64 * 8)(64)
        if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
            limit = min(limit, max(1, (status[2] // 2**20 - 1024) // 512))
    return limit


def choose(device, workers, results, *, neural=True):
    """Resolve each Auto control independently, including CPU-only readers."""
    adapter = gpu_adapter() if neural and device != "cpu" else None
    limit = worker_limit() if not workers else MAX_WORKERS
    speeds = {
        name: {n: rate for n, rate in trials.items() if int(n) <= limit}
        for name, trials in results.items() if adapter is not None or name == "cpu"
    }
    if device == "auto":
        def speed(name):
            trials = speeds[name]
            return trials.get(str(workers), max(trials.values()))
        device = max(speeds, key=speed) if speeds else "cpu"
    if adapter is None:
        device = "cpu"
    trials = speeds.get(device, {})
    if not workers:
        workers = int(max(trials, key=trials.get)) if trials else 1
    return (adapter if device == "gpu" else None), workers


def init_worker(adapter, lang, spec):
    global _read, _lang, _spec
    cv2.setNumThreads(1)
    if adapter is not None:
        sys.path.insert(0, str(DML))
    _lang, _spec = lang, spec
    _read = spec.factory(spec, lang, adapter)


def read_frame(frame, *args):
    """Dispatch inside the worker. Never transfer a live OCR session between processes."""
    return _read(frame, *args)


@contextmanager
def workers(count, adapter, lang, spec):
    pool = ProcessPoolExecutor(
        max_workers=count, mp_context=mp.get_context("spawn"),
        initializer=init_worker, initargs=(adapter, lang, spec)
    )
    try:
        yield pool
    except BaseException:
        # A stalled GPU driver must not hold up CPU recovery or a pause.
        # Python 3.13 has no public terminate_workers() yet.
        if hasattr(pool, "terminate_workers"):
            pool.terminate_workers()
        else:
            for process in list(pool._processes.values()):
                if process.is_alive():
                    process.terminate()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


@lru_cache(maxsize=1)
def sample_strips(lang):
    """Use local samples without opening user videos."""
    strips = []
    if lang == "chi_sim":
        # Fixed Simplified and Traditional crops work even when this Windows
        # installation has no Chinese fonts. Both scripts use the same model.
        with Image.open(e.ROOT / "samples/chinese.png") as sheet:
            return np.vsplit(np.asarray(sheet), 48)
    # Vary line widths, with occasional dark panels and a possible I/l check.
    captions = (
        "Next stop", "A new day begins", "We will meet again tomorrow",
        "The train is already here", "Turn right", "After the rain",
        "Have you seen my keys?", "We came back before sunset",
        "Almost there", "Take the stairs to the first floor", "One last question",
        "The weather is changing", "This way", "Thanks for waiting",
        "We have plenty of time", "Across the river", "Inside the station",
        "Look up", "They found the missing map", "Ready to go?",
        "Give me a minute", "Wait for the next bus", "On the left",
        "Can we stop for lunch?", "Follow the path", "Bring a jacket",
        "You made it just in time", "The road curves ahead",
        "Good night", "Here comes the sun", "Meet me at the entrance", "See you soon",
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, text in enumerate(captions):
        width = cv2.getTextSize(text, font, 1.15, 2)[0][0]
        x = (960 - width) // 2
        panel = i % 8 == 1
        frame = np.full((80, 960), 155 if panel else 48, np.uint8)
        if panel:
            cv2.rectangle(frame, (x - 14, 12), (x + width + 14, 68), 40, -1)
        cv2.putText(frame, text, (x, 52), font, 1.15, 255, 2, cv2.LINE_AA)
        strips.append(frame)
    return strips


def benchmark_batch(repetitions):
    strips = sample_strips(_lang)
    timeline = _spec.coordinator(_lang, e.DEFAULT_FPS, benchmark=True)
    for i in range(repetitions):
        frame = strips[i % len(strips)]
        args = timeline.prepare(i * 250, frame) if timeline is not None else ()
        if args is None or args is readers.REUSE or not read_frame(frame, *args)[0]:
            raise RuntimeError("No benchmark reading")
    return os.getpid()


def timed_samples(pool, profile, count, total, batch):
    """Exercise the extraction queue and the registered reader on local samples."""
    import pipeline

    model, lang, hold, _ = SAMPLES[profile]
    spec = readers.resolve(lang, model)
    strips = sample_strips(lang)
    frames = ((i * 250, strips[(i // hold) % len(strips)]) for i in range(total * hold))
    reader = spec.coordinator(lang, e.DEFAULT_FPS, benchmark=True)
    stream = pipeline.prefetched(frames, pool, reader, count, strips[0].size,
                                 spec.detect_changes, batch if spec.batching else None)
    for row in stream:
        if not row[-1][0]:
            raise RuntimeError("No benchmark reading")


def measure(adapter, limit, progress, profile, batch=e.MAX_OCR_BATCH):
    """Estimate throughput for 1,000 readings, paying worker startup once per run."""
    scores = {}
    model, lang, _, total = SAMPLES[profile]
    spec = readers.resolve(lang, model)
    for n in sorted({1, min(2, limit), min(4, limit), limit}):
        progress("gpu" if adapter is not None else "cpu", n)
        start = time.perf_counter()
        with workers(n, adapter, lang, spec) as pool:
            # Bring every worker through model initialization and first inference.
            ready = set()
            for _ in range(8):
                tasks = [pool.submit(benchmark_batch, 3) for _ in range(n)]
                ready.update(task.result(timeout=45) for task in tasks)
                if len(ready) == n:
                    break
            if len(ready) < n:
                raise RuntimeError("Incomplete benchmark")
            warmed = time.perf_counter()
            # Use the same workload at every concurrency level. Chinese strips
            # vary in width to exercise dynamic input shapes on both devices.
            # Twelve English blocks give six workers two waves of readings.
            timed_samples(pool, profile, n, total, batch)
            elapsed = time.perf_counter() - warmed
        # Avoid processing thousands of samples on every device at first launch.
        startup = warmed - start
        scores[str(n)] = round(1000 / (startup + 1000 * elapsed / total), 2)
    return scores


def benchmark(profile, progress, batch=e.MAX_OCR_BATCH):
    limit = worker_limit()
    progress("cpu", 0)
    scores = {"cpu": measure(None, limit, progress, profile, batch)}
    model, lang, *_ = SAMPLES[profile]
    adapter = gpu_adapter() if readers.resolve(lang, model).gpu else None
    if adapter is not None:
        progress("gpu", 0)
        try:
            scores["gpu"] = measure(adapter, limit, progress, profile, batch)
        except Exception:
            # Incompatible driver, unsupported GPU or failed inference.
            pass
    return scores
