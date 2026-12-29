#!/usr/bin/env python3
"""Paste each headless render beside the reference photo it should resemble.

    python3 tools/compare.py --shots DIR [--out DIR]

For every known shot name with a PNG in --shots, writes compare-<name>.jpg:
reference photo on the left, render on the right, same height. The outputs
contain source-photo pixels, so they go to tools/build/compare by default and
must never be placed in card1/.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.paths import (  # noqa: E402
    BUILD, PHOTO_CLOSEUP, PHOTO_COVER, PHOTO_HALF_CLOSED, PHOTO_INSIDE_ANGLED, PHOTO_INSIDE_TOP,
)

Image.MAX_IMAGE_PIXELS = None

# shot name -> (reference photo, optional crop box in photo pixels: left, top, right, bottom)
PAIRS = {
    "cover": (PHOTO_COVER, None),
    "open": (PHOTO_INSIDE_ANGLED, None),
    "top": (PHOTO_INSIDE_TOP, None),
    "closeup": (PHOTO_CLOSEUP, None),
    "half": (PHOTO_HALF_CLOSED, None),
}

PANEL_HEIGHT = 1000


def fit_height(img: Image.Image, height: int) -> Image.Image:
    width = max(1, round(img.width * height / img.height))
    return img.resize((width, height), Image.Resampling.LANCZOS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", required=True, type=Path, help="directory of PNGs written by tools/shoot.mjs")
    ap.add_argument("--out", type=Path, default=BUILD / "compare")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    made = 0
    for name, (photo, box) in PAIRS.items():
        shot = args.shots / f"{name}.png"
        if not shot.exists():
            print(f"[skip] no render for '{name}' in {args.shots}")
            continue
        ref = Image.open(photo).convert("RGB")
        if box:
            ref = ref.crop(box)
        left = fit_height(ref, PANEL_HEIGHT)
        right = fit_height(Image.open(shot).convert("RGB"), PANEL_HEIGHT)
        gap = 12
        sheet = Image.new("RGB", (left.width + gap + right.width, PANEL_HEIGHT), (20, 20, 20))
        sheet.paste(left, (0, 0))
        sheet.paste(right, (left.width + gap, 0))
        path = args.out / f"compare-{name}.jpg"
        sheet.save(path, quality=88)
        print(f"[compare] {path}")
        made += 1
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
