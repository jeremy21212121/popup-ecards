"""One wall of the present ("present_wall") for card1; the engine uses it four times.

Plain red card, s in [-11.5, 11.5], with softened corners and a narrow band of
ribbon green down the middle. The box does not stand on the page: as on the
real card it hangs in the tree's arch, on the ribbon panel, with its foot at
BASE_H. The perpendicular walls cross it at s = +9 and s = -9, so 2.5 mm tabs
stand out past each corner as on a real slotted box; the tree's ribbon panel
crosses it at s = 0, inside the band. The ribbon on top and the bow belong to
the tree slices (see tree.py).

Those are drawing millimetres: like the tree, the wall is printed PRINT_SCALE
larger, so on the card the walls cross at +-9 * PRINT_SCALE.

Run with:  python3 tools/build_assets.py present
"""
from lib.alpha import lint_thin_features, save_slice
from lib.svgraster import SliceCanvas

from .tree import PRINT_SCALE, RIBBON_GREEN, component_count, compose, coverage, draw_mask, hires

WALL_RED = (0xC4, 0x28, 0x2C)
HALF_W = 11.5             # mm; the box edges (crossing walls) are at +-9
BASE_H = 17.2             # foot of the box; on the card it hangs from about 21 to 46 mm
HEIGHT = 20.5
CORNER_R = 0.8            # softened corners
BAND_HALF_W = 1.0         # ribbon band down the middle of each face


def build_present_wall():
    """Returns (rgba, canvas) for one wall of the box."""
    canvas = SliceCanvas.for_texture("present_wall")
    hi = hires(canvas)
    wall = draw_mask(hi, f'<rect x="{-HALF_W}" y="{BASE_H}" width="{2 * HALF_W}" height="{HEIGHT}" '
                         f'rx="{CORNER_R}" fill="#fff"/>')
    band = wall & draw_mask(hi, f'<rect x="{-BAND_HALF_W}" y="{BASE_H - 1}" width="{2 * BAND_HALF_W}" '
                                f'height="{HEIGHT + 2}" fill="#fff"/>')
    rgba = compose([(coverage(wall & ~band), WALL_RED), (coverage(band), RIBBON_GREEN)], seed=21)
    return rgba, canvas


def main() -> None:
    rgba, canvas = build_present_wall()
    if component_count(rgba) != 1:
        raise ValueError("present_wall: the wall must be a single piece of paper")
    save_slice("present_wall", rgba, canvas.px_per_mm / PRINT_SCALE, canvas.anchor_px)
    print(f"  present_wall: {rgba.shape[1]}x{rgba.shape[0]} px, lint {lint_thin_features(rgba, canvas.px_per_mm)}")
