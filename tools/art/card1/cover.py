"""Cover artwork for card 1: cover_front.webp and cover_back.webp.

The real cover is dark green, finely ribbed stock with a collage of small
shapes (stars, bells, snowflakes, a Santa hat, trees, holly, swirls, dots)
die-cut through it in the outline of a Christmas tree; cream paper shows
through the cuts from behind.

Only the *shape* of the cuts is taken from the photograph. card1_cover.jpg is
rectified to a square, the cream areas are turned into a soft-edged mask, and
that mask composites procedural cream paper onto procedural ribbed green, so
none of the photo's lighting, vignetting, ribbing or dust reaches the texture.

Image top = card top; the image's LEFT edge is the spine.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from lib import paper, rectify
from lib.alpha import save_flat
from lib.paths import PHOTO_COVER

PAGE_MM = 150
FRONT_PX = 2048
BACK_PX = 1024
WARP_PX = 2 * FRONT_PX            # rectify at twice the final size, then downscale

# --- finding the card in the photo -------------------------------------------
EDGE_BAND_PX = 500                # each card edge lies this close to a photo border
EDGE_STEP_PX = 40                 # spacing of the scan lines across an edge
EDGE_SKIP_PX = 300                # keep scan lines away from the card corners
EDGE_BLUR_PX = 2.0

# --- cream / green separation (all in WARP_PX pixels) -------------------------
CREAM_LEVEL = 250.0               # the cream is blown out to white in the photo
GREEN_REDUCE = 16                 # local green level is estimated at 1/16 scale ...
GREEN_OPEN_PX = 45                # ... with an opening wider than the largest shape (the bell)
SOLID_AT = 0.5                    # cream fraction that counts as "cut out"
EDGE_LO, EDGE_HI = 0.34, 0.66     # ramp around SOLID_AT that becomes the antialiased edge
EDGE_BLUR = 1.0                   # tames sensor speckle along the cut edges
# Hairline bridges of green (bow knots, bell ribbons, holly veins) are thinner
# than the photo resolves and come out mid-grey; anything dark and narrower
# than HAIRLINE_PX is deepened so that it survives as green.
HAIRLINE_PX = 9
HAIRLINE_FLOOR = 0.1              # ignore dips shallower than this (speckle, edge ripple)
HAIRLINE_GAIN = 1.5

# Looked at every small bright blob in the rectified photo (contact sheet):
# the design's smallest round dot covers 0.77 mm2; every blemish is 0.35 mm2
# or less - paper flecks, a scuff left of the lower heart, and the pale mark
# near the lower-left corner, which is an irregular crumb 45 mm from the
# collage, not a punched dot.
MIN_SHAPE_MM2 = 0.5
# The table shows as pale slivers along slightly bowed card edges; no shape
# comes anywhere near this close to an edge.
EDGE_MARGIN_MM = 10.0
MIN_HOLE_MM2 = 0.05               # dark pinholes inside a cream shape smaller than this are noise
BLEMISH_REACH_PX = 10             # how far a blemish's glow can distort a neighbouring outline
BULGE_PX = 5                      # radius of the opening that removes such a distortion

# --- look ----------------------------------------------------------------------
RIB_PERIOD_MM = 0.83              # measured: FFT across bare green in the rectified photo
# lib.paper.ribbed_green adds cloudy mottling sized in pixels. At cover scale it
# reads as blotches the real stock does not have, so most of it is divided out
# here, and both covers are generated at FRONT_PX so they are the same stock.
MOTTLE_SCALE_PX = 14.0            # variation coarser than this counts as mottling
MOTTLE_KEEP = 0.35                # fraction of the generator's mottling left in
CREAM_TEXTURE = 0.4               # share of lib.paper's cream texture kept, as on the inside liner
SHADOW_OFFSET_PX = 1.4            # the green sheet sits above the cream: shadow falls down-right
SHADOW_BLUR_PX = 0.8
SHADOW_STRENGTH = 0.30
SEED_FRONT_GREEN, SEED_FRONT_CREAM, SEED_BACK_GREEN = 11, 23, 37


def card_quad(lum: np.ndarray) -> list:
    """Corners (TL, TR, BR, BL) of the card: a line fitted to each edge, then intersected.

    Along scan lines that cross an edge, the edge is the steepest step from the
    pale table to the dark card.
    """
    smooth = ndi.gaussian_filter(lum, EDGE_BLUR_PX)
    h, w = smooth.shape
    band = EDGE_BAND_PX

    def steepest(profile, falling):
        step = np.diff(profile)
        return (np.argmin(step) if falling else np.argmax(step)) + 0.5

    rows = range(EDGE_SKIP_PX, h - EDGE_SKIP_PX, EDGE_STEP_PX)
    cols = range(EDGE_SKIP_PX, w - EDGE_SKIP_PX, EDGE_STEP_PX)
    left = [(steepest(smooth[y, :band], True), y) for y in rows]
    right = [(w - band + steepest(smooth[y, w - band:], False), y) for y in rows]
    top = [(x, steepest(smooth[:band, x], True)) for x in cols]
    bottom = [(x, h - band + steepest(smooth[h - band:, x], False)) for x in cols]
    l, r, t, b = (rectify.fit_line(points) for points in (left, right, top, bottom))
    return [rectify.intersect(t, l), rectify.intersect(t, r), rectify.intersect(b, r), rectify.intersect(b, l)]


def rectified_luminance() -> np.ndarray:
    """The cover as a WARP_PX square of luminance, card edges on the image edges."""
    photo = Image.open(PHOTO_COVER).convert("L")
    quad = card_quad(np.asarray(photo, dtype=np.float32))
    return np.asarray(rectify.warp_quad(photo, quad, (WARP_PX, WARP_PX)), dtype=np.float32)


def cream_fraction(lum: np.ndarray) -> np.ndarray:
    """0 where the photo shows green stock, 1 where it shows cream, whatever the lighting."""
    n = lum.shape[0]
    small_size = (n // GREEN_REDUCE, n // GREEN_REDUCE)
    small = np.asarray(Image.fromarray(lum, mode="F").resize(small_size, Image.Resampling.BOX))
    green = ndi.gaussian_filter(ndi.grey_opening(small, size=(GREEN_OPEN_PX, GREEN_OPEN_PX)), 6.0)
    green = np.asarray(Image.fromarray(green, mode="F").resize((n, n), Image.Resampling.BICUBIC))
    frac = (lum - green) / (CREAM_LEVEL - green)
    dip = ndi.grey_closing(frac, size=(HAIRLINE_PX, HAIRLINE_PX)) - frac
    return frac - HAIRLINE_GAIN * np.maximum(dip - HAIRLINE_FLOOR, 0.0)


def _drop_small(binary: np.ndarray, min_area_px: float) -> np.ndarray:
    labels, count = ndi.label(binary)
    if count == 0:
        return binary
    areas = ndi.sum(binary, labels, index=np.arange(1, count + 1))
    keep = np.concatenate([[False], areas >= min_area_px])
    return keep[labels]


def _disk(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return xx * xx + yy * yy <= radius * radius


def shape_mask(frac: np.ndarray) -> np.ndarray:
    """Soft-edged mask of the die-cut shapes at WARP_PX, blemishes removed."""
    n = frac.shape[0]
    px_per_mm = n / PAGE_MM
    solid = frac > SOLID_AT
    margin = int(round(EDGE_MARGIN_MM * px_per_mm))
    solid[:margin], solid[-margin:], solid[:, :margin], solid[:, -margin:] = False, False, False, False
    shapes = _drop_small(solid, MIN_SHAPE_MM2 * px_per_mm**2)
    # Fill dark pinholes, but keep the thin green bridges that draw the hat brim,
    # the bows' knots and the holly veins (those are far larger than a pinhole).
    holes = ~shapes & ndi.binary_fill_holes(shapes)
    pinholes = holes & ~_drop_small(holes, MIN_HOLE_MM2 * px_per_mm**2)

    # Paint blemishes out as green before the edge ramp. One of them, the scuff
    # beside the lower heart, touches a shape and bulges its outline: around the
    # sizeable blemishes, a shape keeps only what survives a small opening.
    blemish = solid & ~shapes
    sizeable = _drop_small(blemish, MIN_HOLE_MM2 * px_per_mm**2)
    bulge = ndi.binary_dilation(sizeable, iterations=BLEMISH_REACH_PX) & ~ndi.binary_opening(shapes, _disk(BULGE_PX))
    frac = np.where(bulge | (ndi.binary_dilation(blemish, iterations=3) & ~shapes), 0.0, frac)
    frac[pinholes] = 1.0
    soft = np.clip((ndi.gaussian_filter(frac, EDGE_BLUR) - EDGE_LO) / (EDGE_HI - EDGE_LO), 0.0, 1.0)
    # Keep the ramp only next to real shapes: speckle on the green must not print.
    return soft * ndi.binary_dilation(shapes, iterations=4)


def downscale(mask: np.ndarray, size: int) -> np.ndarray:
    small = Image.fromarray(mask.astype(np.float32), mode="F").resize((size, size), Image.Resampling.LANCZOS)
    return np.clip(np.asarray(small), 0.0, 1.0)


def collage_bounds_mm(mask: np.ndarray) -> tuple:
    """(left, top, right, bottom) of the collage on the cover, in mm from the top-left corner."""
    ys, xs = np.nonzero(mask > 0.5)
    k = PAGE_MM / mask.shape[0]
    return tuple(round(float(v) * k, 1) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def green_stock(seed: int) -> np.ndarray:
    """The cover stock at FRONT_PX: lib.paper's ribbed green with its mottling toned down."""
    n = FRONT_PX
    green = paper.ribbed_green(n, n, seed=seed, rib_period_px=RIB_PERIOD_MM * n / PAGE_MM)
    coarse = ndi.gaussian_filter(green.mean(axis=2), MOTTLE_SCALE_PX)
    return green * ((coarse.mean() / coarse) ** (1.0 - MOTTLE_KEEP))[..., None]


def render_front(mask: np.ndarray) -> np.ndarray:
    """Cream paper seen through the cuts in ribbed green stock. mask: FRONT_PX square in [0, 1]."""
    n = mask.shape[0]
    green = green_stock(SEED_FRONT_GREEN)
    flat = np.array(paper.CREAM, np.float32)
    cream = flat + CREAM_TEXTURE * (paper.cream_paper(n, n, seed=SEED_FRONT_CREAM) - flat)
    # The cream lies one sheet below the green, so the cut edge shades a thin
    # strip of cream along each shape's upper-left side.
    sheet = 1.0 - mask
    cast = ndi.shift(sheet, (SHADOW_OFFSET_PX, SHADOW_OFFSET_PX), order=1, mode="nearest")
    cast = ndi.gaussian_filter(cast, SHADOW_BLUR_PX)
    cream = cream * (1.0 - SHADOW_STRENGTH * cast)[..., None]
    a = mask[..., None]
    return np.clip(green * (1.0 - a) + cream * a, 0, 255).round().astype(np.uint8)


def render_back() -> np.ndarray:
    """Plain stock for the back cover: same paper as the front, another seed, half the resolution."""
    full = Image.fromarray(np.clip(green_stock(SEED_BACK_GREEN), 0, 255).round().astype(np.uint8), mode="RGB")
    return np.asarray(full.resize((BACK_PX, BACK_PX), Image.Resampling.LANCZOS))


def build_mask() -> np.ndarray:
    """The collage mask at FRONT_PX (also handy for previews)."""
    return downscale(shape_mask(cream_fraction(rectified_luminance())), FRONT_PX)


def main() -> None:
    mask = build_mask()
    l, t, r, b = collage_bounds_mm(mask)
    print(f"  collage spans x {l}-{r} mm, y {t}-{b} mm on the {PAGE_MM:g} mm cover")
    save_flat("cover_front", render_front(mask), (PAGE_MM, PAGE_MM))
    save_flat("cover_back", render_back(), (PAGE_MM, PAGE_MM))


if __name__ == "__main__":
    main()
