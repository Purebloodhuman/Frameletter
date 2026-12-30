"""Provider preferences and caption layouts shared by the two CLI reviewers."""
import math
import re

from PIL import Image, ImageDraw, ImageFont

import engine


MODELS = {
    "codex": {"gpt-6.1-terra": "GPT-6.1 Terra", "gpt-6.1-sol": "GPT-6.1 Sol",
              "gpt-6-astra": "GPT-6 Astra", "gpt-6-sol": "GPT-6 Sol",
              "gpt-6-luna": "GPT-6 Luna", "gpt-5.6-luna": "GPT-5.6 Luna"},
    "agy": {"gemini-4-hydrogen": "Gemini Hydrogen", "gemini-4-neon": "Gemini Neon",
            "gemini-4-carbon": "Gemini Carbon", "gemini-helium": "Gemini Helium"},
}
EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")
MAX_BATCH = 40
DEFAULTS = dict(batch_size=30, parallel=4, effort="low", combine=True,
                prefetch=True, crop_workers=4)


def efforts(provider, model):
    if provider == "agy":
        return EFFORTS[:3 if model in ("gemini-4-carbon", "gemini-4-hydrogen") else 4]
    return EFFORTS[:5] if model.endswith("-luna") else EFFORTS


def defaults(provider):
    return dict(DEFAULTS, model=next(iter(MODELS[provider])))


def options(provider, data):
    profile = {field: data.get(f"{provider}_{field}", default)
               for field, default in defaults(provider).items()}
    model = profile["model"]
    if provider == "codex":
        if not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,79}", model):
            raise ValueError("Enter a valid Codex model ID.")
    elif not isinstance(model, str) or model not in MODELS[provider]:
        raise ValueError("Choose a listed AGY model.")
    if profile["effort"] not in efforts(provider, model):
        raise ValueError("Choose a supported reasoning level for this model.")
    for field, limit in (("batch_size", MAX_BATCH), ("parallel", 4), ("crop_workers", 4)):
        value = profile[field]
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"Choose a whole number from 1 to {limit} for {field.replace('_', ' ')}.")
    if any(type(profile[k]) is not bool for k in ("combine", "prefetch")):
        raise ValueError("Check the image layout and prefetch settings.")
    return profile


def prepare(frames, lang, combine):
    """Keep IDs outside the crop. Bound the sheet size for large custom regions."""
    prompt = engine.review_prompt(len(frames), lang) + " Put the array in the lines field."
    if not combine or len(frames) == 1:
        return prompt, [(f"Image {i}", Image.fromarray(x)) for i, x in enumerate(frames, 1)]

    prompt = prompt.replace("numbered images", "numbered horizontal strips in a single image")
    prompt += " The number in the left margin is the ID. Exclude it from dialogue."
    height, width = frames[0].shape[:2]
    cols = 1 if (height + 4) * len(frames) <= 4096 else max(
        1, round(math.sqrt(len(frames) * (height + 4) / (width + 72))))
    rows = math.ceil(len(frames) / cols)
    scale = min(1, (4096 // cols - 72) / width, (4096 // rows - 4) / height)
    w, h = max(1, int(width * scale)), max(40, int(height * scale))
    sheet = Image.new("L", ((w + 72) * cols, (h + 4) * rows), 0)
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arialbd.ttf", 32)
    except OSError:
        font = ImageFont.load_default(size=32)
    for i, frame in enumerate(frames):
        x, y = (i % cols) * (w + 72), (i // cols) * (h + 4)
        crop = Image.fromarray(frame)
        if scale < 1:
            crop.thumbnail((w, h), Image.Resampling.LANCZOS)
        sheet.paste(crop, (x + 72, y + (h - crop.height) // 2))
        draw.rectangle((x, y, x + 67, y + h - 1), fill=230)
        draw.text((x + 34, y + h // 2), str(i + 1), fill=0, font=font, anchor="mm")
        draw.line((x, y + h + 1, x + w + 71, y + h + 1), fill=140, width=2)
    return prompt, [("Numbered strips", sheet)]
