"""Project paths and the shared geometry contract."""
import json
from pathlib import Path

import os

ROOT = Path(__file__).resolve().parents[2]
# Which card the tools work on: the CARD environment variable, set by
# `build_assets.py --card NAME` (and understood by the other tools).
CARD_NAME = os.environ.get("CARD", "card1")
CARD = ROOT / CARD_NAME
ASSETS = CARD / "assets"
SLICES = ASSETS / "slices"
# Intermediates, never deployed. card1 keeps its original location.
BUILD = ROOT / "tools" / "build" if CARD_NAME == "card1" else ROOT / "tools" / "build" / CARD_NAME
MANIFEST_D = BUILD / "manifest.d"         # one JSON fragment per texture
GEOMETRY = CARD / "js" / "cards" / f"{CARD_NAME}.json"

# Source photographs. Read-only inputs: never copy these into a card folder.
PHOTO_COVER = ROOT / "card1_cover.jpg"
PHOTO_INSIDE_TOP = ROOT / "card1_inside_straight_on.jpg"
PHOTO_INSIDE_ANGLED = ROOT / "card1_inside_open.jpg"
PHOTO_CLOSEUP = ROOT / "IMG_20261223_160840680.jpg"
PHOTO_HALF_CLOSED = ROOT / "IMG_20261223_160858348.jpg"

# Card 2 (the portrait card with the picket fence).
PHOTO2_OPEN_FRONT = ROOT / "IMG_20261223_160716910.jpg"   # open, seen from the bottom edge
PHOTO2_OPEN_BACK = ROOT / "IMG_20261223_160733326.jpg"    # open, seen from the top edge (upside down)
PHOTO2_HALF_CLOSED = ROOT / "IMG_20261223_160745611.jpg"  # half closed, seen from the top edge
PHOTO2_COVER = ROOT / "IMG_20261223_160754938.jpg"        # cover, turned a quarter turn


def geometry() -> dict:
    """The hand-written geometry contract shared with the JS engine."""
    return json.loads(GEOMETRY.read_text())


def ensure_dirs() -> None:
    for d in (ASSETS, SLICES, BUILD, MANIFEST_D):
        d.mkdir(parents=True, exist_ok=True)
