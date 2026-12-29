#!/usr/bin/env python3
"""Build every texture for a card and write <card>/assets/manifest.json.

Usage (from anywhere):
    python3 tools/build_assets.py              # card1: run all art scripts, then merge
    python3 tools/build_assets.py tree fence   # run only these, then merge
    python3 tools/build_assets.py --merge-only
    python3 tools/build_assets.py --card card2 [names...]

Each art script lives in tools/art/<card>/<name>.py, exposes main(), and writes
its own texture(s) plus a manifest fragment via lib.alpha.save_slice/save_flat.
"""
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The card must be chosen before lib.paths is imported.
if "--card" in sys.argv:
    _i = sys.argv.index("--card")
    os.environ["CARD"] = sys.argv[_i + 1]
    del sys.argv[_i:_i + 2]

from lib.paths import ASSETS, CARD_NAME, MANIFEST_D, ensure_dirs  # noqa: E402

# Order matters only where one script consumes another's intermediate
# (card1's pages composites the knit disc).
ORDERS = {
    "card1": ["knit", "pages", "cover", "tree", "present", "fence", "cardinal"],
    "card2": ["pages", "cover", "fence", "tree", "santa", "deer", "penguin", "gingerbread"],
}
ORDER = ORDERS[CARD_NAME]


def merge_manifest() -> dict:
    textures = {}
    for frag in sorted(MANIFEST_D.glob("*.json")):
        data = json.loads(frag.read_text())
        if (ASSETS / data["file"]).exists():
            textures[frag.stem] = data
    manifest = {"textures": textures}
    # Write-then-rename so a page loading mid-build never sees half a file.
    tmp = ASSETS / f".manifest.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, ASSETS / "manifest.json")
    return manifest


def main(argv) -> int:
    ensure_dirs()
    args = [a for a in argv if not a.startswith("--")]
    failed = []
    if "--merge-only" not in argv:
        for name in args or ORDER:
            try:
                module = importlib.import_module(f"art.{CARD_NAME}.{name}")
            except ModuleNotFoundError as exc:
                if exc.name == f"art.{CARD_NAME}.{name}":
                    print(f"[skip] art/{CARD_NAME}/{name}.py does not exist yet")
                    continue
                raise
            print(f"[build] {name}")
            try:
                module.main()
            except Exception:  # keep going so one broken script does not hide the rest
                traceback.print_exc()
                failed.append(name)
    manifest = merge_manifest()
    print(f"[manifest] {len(manifest['textures'])} texture(s): {', '.join(sorted(manifest['textures']))}")
    if failed:
        print(f"[error] failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
