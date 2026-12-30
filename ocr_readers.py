"""Local reader adapters. Worker factories must be importable under Windows spawn."""

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Protocol

import burmese
import chinese
import engine as e


REUSE = object()


class Timeline(Protocol):
    """Optional ordered processing for readers that prepare regions before inference."""

    def prepare(self, ms, frame):
        """Return extra worker arguments, None for blank, or REUSE for the last result."""
        ...

    def finish(self, rows):
        """Convert (ms, frame, reading) rows into (ms, reading) for one checkpoint."""
        ...


@dataclass(frozen=True)
class ReaderSpec:
    model: str
    label: str
    languages: tuple[str, ...]
    # factory(spec, language, adapter) -> read(frame, *args) -> (text, score 0..100, mask)
    factory: Callable
    profile: str | None = None
    gpu: bool = False
    batching: bool = False
    detect_changes: bool = False
    timeline: Callable[..., Timeline] | None = None
    installed: Callable[[str], bool] | None = None
    groups: Callable | None = None

    def available(self):
        return self.installed is None or self.installed(self.model)

    def coordinator(self, lang, fps, *, benchmark=False):
        if self.timeline:
            return self.timeline(self, lang, fps, benchmark=benchmark)
        return None

def _tesseract(lang):
    return e.tesserocr.PyTessBaseAPI(
        path=str(e.MODELS), lang=lang, psm=e.tesserocr.PSM.SINGLE_BLOCK
    )


def _classic(spec, lang, adapter):
    return partial(e.local_read, _tesseract(lang), lang=lang, model=None)


def _paddle(spec, adapter):
    model = e.recognition_model(e.RECOGNIZERS[spec.model], adapter)
    if model is None:
        raise RuntimeError("Missing recognition model")
    return model


def _english(spec, lang, adapter):
    model = _paddle(spec, adapter)
    if spec.model == e.ENGLISH_V4:
        model = replace(model, legacy=True)
    # English uses a second reader only for ambiguous glyphs.
    return partial(e.local_read, _tesseract(lang), lang=lang, model=model)


def _chinese(spec, lang, adapter):
    model = _paddle(spec, adapter)

    def read(frame, mask, boxes):
        text, score = chinese.recognize(model, frame, mask, boxes, spec.model)
        if lang == "chi_sim":
            text = chinese.simplified(text)
        return text, score, mask

    return read


class ChineseTimeline:
    def __init__(self, spec, lang, fps, *, benchmark):
        # Only gap recovery in finish() needs a second, CPU-side reader.
        model = None if benchmark else chinese.model(spec.model)
        self.reader = chinese.Reader(model, lang, fps=fps, reader_id=spec.model)

    def prepare(self, ms, frame):
        mask, boxes = self.reader.prepare(ms, frame)
        if mask is None:
            return None
        if boxes is None:
            return REUSE
        return mask, boxes

    def finish(self, rows):
        return self.reader.finish(rows)


def _english_available(model):
    return e.installed_english_model(model) is not None


def _chinese_available(model):
    return chinese.model(model) is not None


HAN = ("chi_sim", "chi_tra")
DEFAULTS = {"eng": e.ENGLISH_V6, "mya": burmese.KRAKEN, **dict.fromkeys(HAN, e.CHINESE_V6)}
READERS = {
    (lang, spec.model): spec for spec in (
        ReaderSpec(e.ENGLISH_V6, "PP-OCRv6 Small", ("eng",), _english, "english",
                   gpu=True, batching=True, detect_changes=True, installed=_english_available),
        ReaderSpec(e.ENGLISH_V4, "PP-OCRv4 English", ("eng",), _english, "english_v4",
                   gpu=True, batching=True, detect_changes=True, installed=_english_available),
        ReaderSpec(e.CHINESE_V6, "PP-OCRv6 Medium", HAN, _chinese, "chinese",
                   gpu=True, batching=True, timeline=ChineseTimeline, installed=_chinese_available),
        ReaderSpec("ppocr-v5", "PP-OCRv5 Mobile", HAN, _chinese, "chinese",
                   gpu=True, batching=True, timeline=ChineseTimeline, installed=_chinese_available),
        ReaderSpec(burmese.KRAKEN, "Kraken", ("mya",), burmese.Reader,
                   detect_changes=True, groups=burmese.groups, installed=burmese.available),
        ReaderSpec(burmese.BURVISION, "BurVision-Lite", ("mya",), burmese.Reader,
                   detect_changes=True, groups=burmese.groups, installed=burmese.available),
        # Preserve fallback CPU worker choices. Only English uses segment voting.
        ReaderSpec("tesseract", "Tesseract", ("eng",), _classic, "english", detect_changes=True),
        ReaderSpec("tesseract", "Tesseract", HAN, _classic, "chinese"),
        ReaderSpec("tesseract", "Tesseract", ("mya",), _classic, "english"),
    )
    for lang in spec.languages
}


def resolve(lang, model):
    # Some old records predate saving local model IDs.
    if not model:
        model = e.ENGLISH_V6 if lang == "eng" else "tesseract"
    spec = READERS.get((lang, model))
    if spec is None:
        raise ValueError("Unsupported OCR reader")
    return spec


def default_model(lang):
    model = DEFAULTS.get(lang)
    if model and resolve(lang, model).available():
        return model
    return "tesseract"
