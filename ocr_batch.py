"""Group compatible requests within a worker, independent of tensor layout or runtime."""

from typing import Protocol

from greenlet import getcurrent, greenlet

MAX_OCR_BATCH = 8


class BatchModel(Protocol):
    def prepare(self, crop):
        """Return a hashable compatibility key and one input for infer()."""
        ...

    def infer(self, key, inputs):
        """Return one result per input, in order."""
        ...


class _Task(greenlet):
    """Suspend at inference, including any conditional rechecks."""


def _infer(model, key, inputs):
    answers = model.infer(key, inputs)
    if len(answers) != len(inputs):
        raise RuntimeError("Incomplete OCR batch")
    return answers


def read_strip(model: BatchModel, crop):
    key, item = model.prepare(crop)
    task = getcurrent()
    if isinstance(task, _Task):
        return task.parent.switch((model, key, item))
    return _infer(model, key, [item])[0]


def read_block(func, items, limit):
    """Run independent reads together, preserving order across different batch keys."""
    if not 1 <= limit <= MAX_OCR_BATCH:
        raise ValueError("Invalid OCR batch size")
    if limit == 1 or len(items) == 1:
        return [func(*args) for args in items]
    tasks = [_Task(func) for _ in items]
    answers = [None] * len(items)
    waiting = {}

    def advance(i, *args):
        value = tasks[i].switch(*args)
        if tasks[i].dead:
            answers[i] = value
        else:
            model, key, item = value
            waiting.setdefault((id(model), key), []).append((i, model, item))

    for i, args in enumerate(items):
        advance(i, *args)
    while waiting:
        groups, waiting = waiting, {}
        for (_, key), group in groups.items():
            for start in range(0, len(group), limit):
                batch = group[start:start + limit]
                decoded = _infer(batch[0][1], key, [item for _, _, item in batch])
                for (i, _, _), answer in zip(batch, decoded):
                    advance(i, answer)
    return answers
