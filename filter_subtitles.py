"""Separate single-line Burmese subtitle crops from multiline PNGs.

Run with Python 3.10+ and numpy + opencv-python-headless. Without arguments
the script uses the paths below. To use other folders, pass three paths:
    python filter_subtitles.py "input folder" "kept folder" "rejected folder"

Video subfolders are preserved. Use fresh or empty destinations for each run.
"""
import argparse
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np


# Folder defaults, relative to the location of this script.
EXPORTS = Path(__file__).resolve().parent / "exports"
INPUT_FOLDER = EXPORTS / "Burmese subtitle images"
OUTPUT_FOLDER = EXPORTS / "Single-line subtitles"
REJECTED_FOLDER = EXPORTS / "Rejected subtitles"

# Pixel intensities range from black (0) to white (255).
BRIGHT = 192           # Lower for dimmer text.
INK = 145              # Include anti-aliased edges when finding letter shapes.
DARK = 55              # Maximum brightness of a nearby black outline.
OUTLINE_RADIUS = 0.06  # Search radius as a fraction of crop height.
MAX_RADIUS = 12        # Cap in pixels so tall crops do not merge background gaps.
MIN_CORE = 0.46        # Fraction of each shape that must be bright and outlined.
MIN_AREA = 25          # Ignore smaller specks, measured in pixels.

# Projection profile. Height fractions let different font sizes share settings.
ROW_STRENGTH = 0.06   # Minimum row strength relative to the busiest row.
MIN_GAP = 0.035       # Bridge smaller gaps between marks in the same line.
MIN_BAND = 0.13       # Minimum number of active rows as a fraction of height.
MIN_PEAK = 0.10       # Ignore faint bands relative to the strongest text.
WIDE_GAP = 0.13       # Allow shorter rows if separated by this much blank space.
TALL_BAND = 0.65      # Check tall bands for two rows joined by background detail.
VALLEY_RATIO = 0.36   # Raise to split shallower valleys between strong peaks.


def classify(gray: np.ndarray) -> str:
    """Return single, multiple, or uncertain. Only positive singles are kept."""
    height, width = gray.shape
    if height < 8 or width < 8:
        return "uncertain"

    # Reject bright scenery. A text component should have a dark outline close
    # to a substantial fraction of its pixels, even on a light background.
    radius = min(MAX_RADIUS, max(3, round(height * OUTLINE_RADIUS)))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    nearby_min = cv2.erode(gray, kernel)
    bright = (gray >= BRIGHT) & (nearby_min <= DARK)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, INK, 255))
    _, top, _, size, area = stats.T
    core = np.bincount(labels[bright], minlength=count)
    valid = (core > MIN_CORE * area) & (area >= MIN_AREA) & (size >= 4)
    valid[0] = False
    # A light area extending to the crop edge is usually the background.
    valid &= (top > 0) & (top + size < height)
    profile = np.count_nonzero(valid[labels] & bright, axis=1)
    peak = profile.max()
    active = np.flatnonzero(profile >= max(4, ROW_STRENGTH * peak))
    if not active.size:
        return "uncertain"

    # Merge detached vowel marks into the same text band.
    gap = max(3, round(height * MIN_GAP))
    breaks = np.flatnonzero(np.diff(active) > gap) + 1
    groups = np.split(active, breaks)
    # Very short words in tall stacks occupy less of the overall height.
    # Require a wide gap to avoid mistaking a detached vowel for another row.
    short_rows = [g for g in groups if g.size >= max(6, height * 0.055)
                  and profile[g].max() >= max(8, 0.18 * peak)]
    if any(b[0] - a[-1] > height * WIDE_GAP for a, b in zip(short_rows, short_rows[1:])):
        return "multiple"

    bands = [rows for rows in groups
             if rows.size >= max(6, height * MIN_BAND)
             and profile[rows].max() >= max(8, MIN_PEAK * peak)]
    if not bands:
        return "uncertain"
    if len(bands) > 1:
        return "multiple"

    # Light scenery can fill the gap between rows. Look for a sustained dip
    # between two well-separated peaks even when the gap is not fully dark.
    rows = bands[0]
    if rows[-1] - rows[0] > height * TALL_BAND:
        window = max(1, round(height * 0.015))
        smooth = np.convolve(profile, np.ones(window) / window, mode="same")
        lower = int(0.60 * height)
        first = int(smooth[:round(0.40 * height)].argmax())
        last = lower + int(smooth[lower:].argmax())
        weaker = min(smooth[first], smooth[last])
        dip = smooth[round(height * 0.44):round(height * 0.56)].min()
        if (last - first >= 0.30 * height and weaker >= 0.19 * smooth.max()
                and dip < VALLEY_RATIO * weaker):
            return "multiple"
    return "single"


def split_folder(source: Path, kept: Path, rejected: Path) -> None:
    source, kept, rejected = (p.expanduser().resolve() for p in (source, kept, rejected))
    if not source.is_dir():
        raise ValueError(f"Input folder does not exist: {source}")
    if any(a.is_relative_to(b) or b.is_relative_to(a)
           for a, b in ((source, kept), (source, rejected), (kept, rejected))):
        raise ValueError("Choose three separate folders that do not contain one another.")
    for folder in (kept, rejected):
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise ValueError(f"Choose a new or empty destination to avoid mixing results: {folder}")

    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".png")
    if not files:
        raise ValueError(f"No PNG files found in {source}")
    for folder in (kept, rejected):
        folder.mkdir(parents=True, exist_ok=True)

    counts = {"single": 0, "multiple": 0, "uncertain": 0}
    for path in files:
        try:
            pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            label = classify(pixels) if pixels is not None else "uncertain"
        except cv2.error:
            label = "uncertain"
        if label == "uncertain":
            print(f"Needs inspection: {path.relative_to(source)}", file=sys.stderr)
        folder = (kept if label == "single" else rejected) / path.parent.relative_to(source)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / path.name.replace(" ", "_")
        # A space and an existing underscore may map to the same filename.
        unique = target
        counter = 2
        while unique.exists():
            unique = target.with_name(f"{target.stem}_{counter}{target.suffix}")
            counter += 1
        shutil.copy2(path, unique)
        counts[label] += 1

    print(f"Total PNGs scanned: {len(files)}")
    print(f"Single-line kept: {counts['single']}")
    print(f"2+ lines rejected: {counts['multiple']}")
    print(f"Uncertain or unreadable (also rejected): {counts['uncertain']}")
    print(f"Kept folder: {kept}")
    print(f"Rejected folder: {rejected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_folder", type=Path, nargs="?", default=INPUT_FOLDER)
    parser.add_argument("output_folder", type=Path, nargs="?", default=OUTPUT_FOLDER)
    parser.add_argument("rejected_folder", type=Path, nargs="?", default=REJECTED_FOLDER)
    args = parser.parse_args()
    try:
        split_folder(args.input_folder, args.output_folder, args.rejected_folder)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
