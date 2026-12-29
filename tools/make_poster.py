#!/usr/bin/env python3
"""Make the two still images the page uses, from headless renders of the card.

    node tools/shoot.mjs --only cover,open [--card card2]
    python3 tools/make_poster.py [--card card2] [--shots DIR]

  <card>/assets/poster.jpg  the open card, shown with the typed message when
                            a browser cannot draw the card in 3D
  <card>/assets/preview.jpg the closed cover, 1200 x 630, for link previews
                            (the cover, so a preview does not give the inside away)

Both are renders of the virtual card, so they contain no photograph pixels
and carry no metadata.
"""
import argparse
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The card must be chosen before lib.paths is imported.
if "--card" in sys.argv:
    _i = sys.argv.index("--card")
    os.environ["CARD"] = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]

from lib.paths import ASSETS, BUILD  # noqa: E402

POSTER_WIDTH = 1600
PREVIEW_SIZE = (1200, 630)
JPEG_QUALITY = 84


def centre_crop(img: Image.Image, aspect: float) -> Image.Image:
    w, h = img.size
    if w / h > aspect:
        new_w = round(h * aspect)
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    new_h = round(w / aspect)
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=Path, default=BUILD / "shots")
    args = ap.parse_args()

    missing = [n for n in ("open.png", "cover.png") if not (args.shots / n).exists()]
    if missing:
        print(f"missing {', '.join(missing)} in {args.shots}; run tools/shoot.mjs first", file=sys.stderr)
        return 1

    poster = Image.open(args.shots / "open.png").convert("RGB")
    poster = poster.resize((POSTER_WIDTH, round(poster.height * POSTER_WIDTH / poster.width)), Image.Resampling.LANCZOS)
    poster.save(ASSETS / "poster.jpg", quality=JPEG_QUALITY, optimize=True, progressive=True)

    cover = Image.open(args.shots / "cover.png").convert("RGB")
    preview = centre_crop(cover, PREVIEW_SIZE[0] / PREVIEW_SIZE[1]).resize(PREVIEW_SIZE, Image.Resampling.LANCZOS)
    preview.save(ASSETS / "preview.jpg", quality=JPEG_QUALITY, optimize=True, progressive=True)

    for name in ("poster.jpg", "preview.jpg"):
        path = ASSETS / name
        print(f"[poster] {path} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
