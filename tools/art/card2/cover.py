"""Cover artwork for card 2: cover_front.webp and cover_back.webp.

The real cover is matt white, lightly grained stock printed with a collage of
small flat icons in the outline of a Christmas tree, and "MERRY CHRISTMAS"
hand-lettered underneath. The print is spot colour: dark teal, red, golden
yellow and a brown twig, plus glittery icons (pink, silver and gold) in the
middle of the tree.

The photograph supplies the *shapes* and says which ink each one is. It is
rectified, the lighting is divided out (so bare paper is exactly 1 and ink is
a fraction of it), every printed shape is assigned one flat ink colour, and
the result is laid over clean procedural paper. None of the photo's lighting,
grain, glare or lens fringing reaches the texture.

Image top = card top; the image's LEFT edge is the spine.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from lib import paper, rectify
from lib.alpha import save_flat
from lib.paths import PHOTO2_COVER

PAGE_MM = (127, 178)
FRONT_PX = (1536, 2152)
BACK_PX = (768, 1076)
WARP_PX = (2 * FRONT_PX[0], 2 * FRONT_PX[1])   # rectify at twice the final size, then downscale
PX_PER_MM = WARP_PX[0] / PAGE_MM[0]            # at WARP_PX; every *_PX below is in these pixels

# --- finding the card in the photo -------------------------------------------
# The card lies a quarter turn anticlockwise: its top is at the photo's left.
# Only this box of the 36 MP photo is decoded into arrays; it is turned upright
# straight away, so the edge search works in "upright crop" pixels.
PHOTO_BOX = (850, 380, 6560, 4500)
# Card corners read off the photo by eye (photo px), in upright order TL, TR, BR, BL.
# They only seed the search: each edge is then traced and fitted with a line.
SEED_CORNERS = ((1096, 4480), (965, 728), (6159, 503), (6427, 4155))
EDGE_BAND_PX = 120                # search this far either side of the seeded edge
EDGE_SAMPLES = 120
EDGE_SKIP = 0.06                  # stay clear of the corners, which curl up a little
EDGE_BLUR_PX = 2.0

# --- flat-fielding -------------------------------------------------------------
FIELD_REDUCE = 4                  # the lighting is estimated at 1/4 scale
FIELD_DEGREE = 5                  # polynomial surface through the bare paper ...
FIELD_CLIP_SIGMA = 2.5            # ... fitted with sigma clipping
PAPER_HUE_TOL = 0.06              # log R/G and log B/G of paper lie this close to their median
FIELD_LOCAL_TOL = (0.07, 0.05, 0.05)   # paper = within this of the fit, pass by pass
FIELD_LOCAL_SIGMA = (48.0, 12.0)  # the local correction is smoothed this much (reduced px)
FIELD_BORDER_MM = 4.0             # never trust the outermost strip: table shows past curled edges

# --- which pixels are printed ---------------------------------------------------
INK_DEV = 0.14                    # a pixel is printed if it differs from paper by this much
INK_DEV_BLUR = 1.0
# Looked at every component of the ink mask: the smallest printed shape is the
# star on the top fir (4.9 mm2); every blemish (flecks, a hair by the "T") is
# 0.2 mm2 or less.
MIN_SHAPE_MM2 = 1.0
# Plain ink is dark in at least one channel. The hair is a faint grey line and
# its end runs into the halo of the "M": outside the glitter box, anything not
# right beside properly inked pixels is dropped.
INKED_DEPTH = 0.5
INKED_REACH_PX = 4
# The design stays 14.8 mm or more from every card edge; the table shows as
# slivers along slightly bowed edges.
EDGE_MARGIN_MM = 8.0

# --- which ink ------------------------------------------------------------------
# Per pixel, a hue family: red/pink, yellow/brown or teal/silver. Sparkle and
# lens fringes make single pixels unreliable, so families are voted over a
# small neighbourhood, and the final ink is decided once per connected shape.
DARK_LEVEL = 0.05                 # darker than this in every channel: teal (the only ink that dark)
MIN_CHROMA = 0.12                 # relative chroma below which a pixel has no vote
HUE_RED = (320.0, 45.0)           # hue angle ranges, degrees (wraps)
HUE_YELLOW = (45.0, 120.0)
VOTE_SIGMA = 2.5
VOTE_MIN = 0.02
VOTE_REACH_PX = 60                # glare-white print with no hue of its own joins the nearest family this close
FRINGE_PX = 2                     # a shape that vanishes under this erosion is a colour fringe
FRINGE_REACH_PX = 4
# Silver glitter throws rainbow glints: inside the glitter box a small red or
# yellow patch bordered by teal/silver is one of those. (The smallest real red
# or yellow shape there that touches teal is a 4.8 mm2 berry on a teal stalk.)
GLINT_MAX_MM2 = 2.0
GLINT_BORDER = 0.2                # share of the patch's outline that is teal/silver
GLINT_PASSES = 3                  # glints come in clusters: absorbing one exposes the next
# Any other patch in the box this small and at least half bordered by one other
# family is a glint too (the smallest real one is a 1.3 mm2 silver triangle on
# the stocking's cuff).
SLIVER_MAX_MM2 = 0.5
SLIVER_BORDER = 0.5
CORE_PX = 4                       # "well inside a shape": this far from its outline
CORE_MIN_PIXELS = 40
BROWN_LEVEL = 0.60                # lower-quartile red level below which yellow/brown is brown
# The glittery icons (stocking, silver frond and leaf, bauble, present,
# poinsettia, snowman) all sit together in the middle of the tree. Elsewhere a
# pale reading well inside a shape only means fine strokes with paper between
# them (the red frond, the small snowflake), so glitter is looked for only in
# shapes centred in this box: x0, y0, x1, y1 in mm from the cover's top-left.
GLITTER_BOX_MM = (32.0, 78.0, 79.0, 123.5)
SILVER_LEVEL = 0.18               # median red level well inside above which teal/silver is silver
# Red and pink are one ink family in the photo: the glittery pink icons run from
# deep rose where they catch no light to near white where they glare. A shape's
# median green level well inside decides how pink it is drawn.
PINK_FROM, PINK_FULL = 0.12, 0.30
PINK_STEPS = 8
PINK_MIN_STEP = 2                 # a bare hint of pink is sheen on red, not pink
YELLOW_GLITTER = 0.10             # median blue level well inside above which yellow is glittery

# --- drawing ----------------------------------------------------------------------
Q_LO, Q_HI = 0.15, 0.80           # ink depth (1 - darkest channel) mapped to opacity 0..1
SOLID_OPACITY = 0.90              # plain ink at least this opaque counts as solid when looking for pinholes
PINHOLE_MAX_MM2 = 0.08            # lighter flecks enclosed by solid plain ink, smaller than this, are sheen
SHEEN_CLOSE_PX = 15               # in the glitter box the sheen is much stronger: flecks shorter than this
                                  # in every direction are closed first ...
BOX_PINHOLE_MAX_MM2 = 0.6         # ... then enclosed flecks up to this size ...
BOX_FIRM_BLUR = 1.5               # ... and what is left is firmed up: blur, then a steep ramp about one half
BOX_FIRM_LO, BOX_FIRM_HI = 0.35, 0.65
HOLE_MAX_MM2 = 0.25               # paper-bright pinholes in glitter smaller than this are glare
SILHOUETTE_SHRINK_PX = 2          # the ink mask runs about this wide of a pale shape's outline
SILHOUETTE_BLUR = 1.2
SILHOUETTE_LO, SILHOUETTE_HI = 0.3, 0.7
LABEL_REACH_PX = 4                # how far past the mask a shape's soft edge may extend

# Albedo, sRGB: what the print looks like in neutral light.
PAPER = (247, 245, 240)
TEAL = (22, 80, 82)
RED = (200, 44, 48)
YELLOW = (240, 188, 44)
BROWN = (150, 126, 96)
PINK = (236, 166, 176)
SILVER = (192, 207, 217)
# lib.paper's mottling is sized for an inside liner; on this smooth white stock
# only a trace of it is kept.
PAPER_TEXTURE = 0.4
PAPER_MOTTLE_PX = 6.0             # variation coarser than this counts as mottling ...
PAPER_MOTTLE_KEEP = 0.15          # ... and little of it is kept: the real stock is even
SEED_FRONT, SEED_BACK = 41, 59

# Ink ids in the label map (0 = paper). _RED + k is red drawn k/PINK_STEPS of the way to pink.
_TEAL, _YELLOW, _BROWN, _SILVER, _RED = 1, 2, 3, 4, 5


def _to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB 0..255 -> linear light 0..1."""
    v = np.asarray(srgb, np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light 0..1 -> sRGB 0..255 (float)."""
    v = np.clip(linear, 0.0, 1.0)
    return 255.0 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1.0 / 2.4) - 0.055)


def _resize(channel: np.ndarray, size, how) -> np.ndarray:
    return np.asarray(Image.fromarray(np.ascontiguousarray(channel, dtype=np.float32), mode="F").resize(size, how))


# ----------------------------------------------------------------------------------
# Rectification
# ----------------------------------------------------------------------------------

def upright_crop(mode: str) -> Image.Image:
    """The card's part of the photo, turned so that the card's top is up."""
    with Image.open(PHOTO2_COVER) as photo:
        return photo.convert(mode).crop(PHOTO_BOX).transpose(Image.Transpose.ROTATE_270)


def _to_upright(point) -> np.ndarray:
    """Photo px -> upright-crop px (a quarter turn clockwise)."""
    x, y = point
    return np.array([PHOTO_BOX[3] - 1 - y, x - PHOTO_BOX[0]], float)


def card_quad(lum: np.ndarray) -> list:
    """Corners (TL, TR, BR, BL) of the card in upright-crop px.

    Along scan lines that cross an edge, the edge is the steepest step from the
    darker surroundings (green mat, black table) up to the white card. A line
    is fitted to each edge and the lines are intersected.
    """
    smooth = ndi.gaussian_filter(lum, EDGE_BLUR_PX)
    tl, tr, br, bl = (_to_upright(p) for p in SEED_CORNERS)

    def trace(a, b, across_x: bool, card_after: bool) -> list:
        points = []
        for t in np.linspace(EDGE_SKIP, 1.0 - EDGE_SKIP, EDGE_SAMPLES):
            x, y = np.round(a + t * (b - a)).astype(int)
            if across_x:
                start = max(0, x - EDGE_BAND_PX)
                step = np.diff(smooth[y, start : x + EDGE_BAND_PX])
            else:
                start = max(0, y - EDGE_BAND_PX)
                step = np.diff(smooth[start : y + EDGE_BAND_PX, x])
            at = start + (np.argmax(step) if card_after else np.argmin(step)) + 0.5
            points.append((at, y) if across_x else (x, at))
        return points

    left = rectify.fit_line(trace(tl, bl, True, True))
    right = rectify.fit_line(trace(tr, br, True, False))
    top = rectify.fit_line(trace(tl, tr, False, True))
    bottom = rectify.fit_line(trace(bl, br, False, False))
    return [
        rectify.intersect(top, left),
        rectify.intersect(top, right),
        rectify.intersect(bottom, right),
        rectify.intersect(bottom, left),
    ]


def rectified() -> np.ndarray:
    """The cover as float32 sRGB (0..255) at WARP_PX, card edges on the image edges."""
    quad = card_quad(np.asarray(upright_crop("L"), dtype=np.float32))
    warped = rectify.warp_quad(upright_crop("RGB"), quad, WARP_PX)
    return np.asarray(warped, dtype=np.float32)


# ----------------------------------------------------------------------------------
# Flat-fielding
# ----------------------------------------------------------------------------------

def _paper_field(small: np.ndarray) -> np.ndarray:
    """Linear-light colour the bare paper has under every pixel of a reduced photo.

    The tree is too densely printed for a closing to see the paper between the
    icons, so the lighting is modelled instead: a polynomial surface fitted to
    paper-coloured pixels with sigma clipping, then corrected locally with a
    smoothed average of whatever lies close to that surface.
    """
    h, w = small.shape[:2]
    border = max(1, int(round(FIELD_BORDER_MM * PX_PER_MM / FIELD_REDUCE)))
    inside = np.zeros((h, w), bool)
    inside[border:-border, border:-border] = True

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / w * 2.0 - 1.0, yy / h * 2.0 - 1.0
    terms = [(i, j) for i in range(FIELD_DEGREE + 1) for j in range(FIELD_DEGREE + 1 - i)]
    sub = (slice(None, None, 4), slice(None, None, 4))
    design = np.stack([(xn[sub] ** i * yn[sub] ** j).ravel() for i, j in terms], axis=1)
    logv = np.log(np.maximum(small[sub], 1e-4)).reshape(-1, 3)
    green = small[sub][..., 1].ravel()
    ok = inside[sub].ravel()
    hue = np.stack([logv[:, 0] - logv[:, 1], logv[:, 2] - logv[:, 1]], axis=1)
    bright = green > 0.5 * np.percentile(green, 95)
    paper_hue = np.abs(hue - np.median(hue[bright & ok], axis=0)).max(axis=1) < PAPER_HUE_TOL
    keep = ok & bright & paper_hue
    coef = None
    for _ in range(8):
        coef = np.linalg.lstsq(design[keep], logv[keep], rcond=None)[0]
        resid = logv - design @ coef
        keep = ok & paper_hue & (np.abs(resid) < FIELD_CLIP_SIGMA * resid[keep].std(axis=0)).all(axis=1)
    field = np.empty_like(small)
    for c in range(3):
        acc = np.zeros((h, w), np.float32)
        for (i, j), k in zip(terms, coef[:, c]):
            acc += np.float32(k) * xn**i * yn**j
        field[..., c] = np.exp(acc)

    ratio = small / field
    out = field
    for tol in FIELD_LOCAL_TOL:
        clean = inside & ndi.binary_erosion(np.abs(small / out - 1.0).max(axis=-1) < tol, iterations=2)
        gain = np.ones_like(field)
        for sigma in FIELD_LOCAL_SIGMA:      # wide first; the narrow one wins wherever paper is nearby
            weight = ndi.gaussian_filter(clean.astype(np.float32), sigma)
            trust = np.clip((weight - 0.05) / 0.2, 0.0, 1.0)
            for c in range(3):
                local = ndi.gaussian_filter(ratio[..., c] * clean, sigma) / np.maximum(weight, 1e-4)
                gain[..., c] += trust * (local - gain[..., c])
        out = field * gain
    return out


def flat_field(rgb: np.ndarray) -> np.ndarray:
    """Turn the rectified photo into reflectance relative to bare paper, in place.

    rgb: float32 sRGB 0..255. Returns the same array holding linear-light
    ratios: 1.0 on bare paper whatever the lighting was, below 1 on ink.
    """
    h, w = rgb.shape[:2]
    for c in range(3):
        rgb[..., c] = _to_linear(rgb[..., c])
    small_size = (w // FIELD_REDUCE, h // FIELD_REDUCE)
    small = np.stack([_resize(rgb[..., c], small_size, Image.Resampling.BOX) for c in range(3)], axis=-1)
    field = _paper_field(small)
    for c in range(3):
        rgb[..., c] /= np.maximum(_resize(field[..., c], (w, h), Image.Resampling.BICUBIC), 1e-4)
    return rgb


# ----------------------------------------------------------------------------------
# Shapes and inks
# ----------------------------------------------------------------------------------

def _glitter_box(origin) -> tuple:
    """GLITTER_BOX_MM as array slices, for arrays whose top-left pixel is at `origin` (WARP_PX)."""
    x0, y0, x1, y1 = (int(round(v * PX_PER_MM)) for v in GLITTER_BOX_MM)
    return slice(max(0, y0 - origin[1]), max(0, y1 - origin[1])), slice(max(0, x0 - origin[0]), max(0, x1 - origin[0]))


def ink_support(ratio: np.ndarray) -> np.ndarray:
    """Boolean mask of the printed shapes (full WARP_PX frame), blemishes and table slivers removed."""
    dev = ndi.gaussian_filter(np.abs(ratio - 1.0).max(axis=-1), INK_DEV_BLUR)
    support = dev > INK_DEV
    del dev
    margin = int(round(EDGE_MARGIN_MM * PX_PER_MM))
    support[:margin], support[-margin:], support[:, :margin], support[:, -margin:] = False, False, False, False
    in_box = np.zeros(support.shape, bool)
    in_box[_glitter_box((0, 0))] = True
    depth = ndi.gaussian_filter(1.0 - np.clip(ratio.min(axis=-1), 0.0, 1.0), INK_DEV_BLUR)
    support &= in_box | ndi.binary_dilation(depth > INKED_DEPTH, iterations=INKED_REACH_PX)
    del depth
    groups, count = ndi.label(support)
    if count == 0:
        raise ValueError("no print found on the cover")
    areas = ndi.sum(support, groups, index=np.arange(1, count + 1))
    keep = np.concatenate([[False], areas >= MIN_SHAPE_MM2 * PX_PER_MM**2])
    return support & keep[groups]


def _group_quantile(values: np.ndarray, labels: np.ndarray, count: int, q: float):
    """Per-label quantile of values (labels 1..count). Returns (quantiles, sizes); NaN for empty labels."""
    order = np.lexsort((values, labels))
    lab, val = labels[order], values[order]
    index = np.arange(1, count + 1)
    start, end = np.searchsorted(lab, index, "left"), np.searchsorted(lab, index, "right")
    size = end - start
    if len(val) == 0:
        return np.full(count, np.nan, np.float32), size
    pick = np.clip(start + (q * np.maximum(size - 1, 0)).astype(int), 0, len(val) - 1)
    out = val[pick].astype(np.float32)
    out[size == 0] = np.nan
    return out, size


def hue_families(ratio: np.ndarray, support: np.ndarray, box) -> np.ndarray:
    """Label map on the support: 1 red/pink, 2 yellow/brown, 3 teal/silver. box: the glitter box, as slices."""
    r, g, b = ratio[..., 0], ratio[..., 1], ratio[..., 2]
    top = ratio.max(axis=-1)
    opp_rg, opp_yb = r - g, 0.5 * (r + g) - b
    hue = np.degrees(np.arctan2(opp_yb, opp_rg)) % 360.0
    dark = top < DARK_LEVEL
    coloured = (np.hypot(opp_rg, opp_yb) > MIN_CHROMA * top) & ~dark
    red = coloured & ((hue >= HUE_RED[0]) | (hue < HUE_RED[1]))
    yellow = coloured & (hue >= HUE_YELLOW[0]) & (hue < HUE_YELLOW[1])
    teal = dark | (coloured & ~red & ~yellow)
    del hue, opp_rg, opp_yb, coloured
    best = np.full(support.shape, VOTE_MIN, np.float32)
    family = np.zeros(support.shape, np.uint8)
    for k, member in enumerate((red, yellow, teal), start=1):
        votes = ndi.gaussian_filter((member & support).astype(np.float32), VOTE_SIGMA)
        family[votes > best] = k
        np.maximum(best, votes, out=best)
    family[~support] = 0
    # Blown-out glitter is printed but colourless: it belongs to whatever surrounds it.
    blank = support & (family == 0)
    if blank.any():
        dist, (iy, ix) = ndi.distance_transform_edt(family == 0, return_indices=True)
        family = np.where(blank & (dist <= VOTE_REACH_PX), family[iy, ix], family)
        del dist, iy, ix

    # Thin slivers of one family along the edge of another are lens fringes:
    # hand them to the shape they border.
    fringe = np.zeros(support.shape, bool)
    for k in (1, 2, 3):
        member = family == k
        labels, count = ndi.label(member)
        if count == 0:
            continue
        solid = ndi.sum(ndi.binary_erosion(member, iterations=FRINGE_PX), labels, index=np.arange(1, count + 1))
        fringe |= np.concatenate([[False], solid == 0])[labels]
    if fringe.any():
        dist, (iy, ix) = ndi.distance_transform_edt((family == 0) | fringe, return_indices=True)
        family = np.where(fringe & (dist <= FRINGE_REACH_PX), family[iy, ix], np.where(fringe, 0, family))
    family = np.ascontiguousarray(family, dtype=np.uint8)
    zone = family[box]                                        # a view: edits land in `family`

    def absorb(k, into, max_mm2, min_border) -> None:
        member = zone == k
        labels, count = ndi.label(member)
        if count == 0:
            return
        index = np.arange(1, count + 1)
        ring = ndi.binary_dilation(member, iterations=2) & ~member
        around = ndi.grey_dilation(labels, size=(5, 5))       # each ring pixel's nearest patch
        total = ndi.sum(ring, around, index=index)
        share = ndi.sum(ring & (zone == into), around, index=index) / np.maximum(total, 1)
        glint = (ndi.sum(member, labels, index=index) < max_mm2 * PX_PER_MM**2) & (share >= min_border)
        zone[np.concatenate([[False], glint])[labels]] = into

    for k in [1, 2] * GLINT_PASSES:
        absorb(k, 3, GLINT_MAX_MM2, GLINT_BORDER)
    for k in (1, 2, 3):
        for into in (1, 2, 3):
            if into != k:
                absorb(k, into, SLIVER_MAX_MM2, SLIVER_BORDER)
    return family


def classify(ratio: np.ndarray, support: np.ndarray, origin=(0, 0)):
    """Decide the ink of every printed shape.

    origin: WARP_PX position of the arrays' top-left pixel. Returns (ink,
    glitter, report): `ink` is a uint8 label map (0 = paper), `glitter` marks
    the shapes to draw as filled silhouettes, and `report` lists what was
    decided for each shape, for checking against the photo.
    """
    box = _glitter_box(origin)
    family = hue_families(ratio, support, box)
    ink = np.zeros(support.shape, np.uint8)
    glitter = np.zeros(support.shape, bool)
    report = []

    def decide(k, channel, rule):
        """Apply rule(median, has_core, in_zone, low_red) -> (ink ids, filled, names) to family k."""
        member = family == k
        labels, count = ndi.label(member)
        if count == 0:
            return
        core = ndi.binary_erosion(member, iterations=CORE_PX)
        median, size = _group_quantile(ratio[..., channel][core], labels[core], count, 0.5)
        low_red, _ = _group_quantile(ratio[..., 0][member], labels[member], count, 0.25)
        boxes = ndi.find_objects(labels)
        cx = np.array([0.5 * (b[1].start + b[1].stop) for b in boxes])
        cy = np.array([0.5 * (b[0].start + b[0].stop) for b in boxes])
        in_zone = (cx > box[1].start) & (cx < box[1].stop) & (cy > box[0].start) & (cy < box[0].stop)
        has_core = size >= CORE_MIN_PIXELS
        ids, filled, names = rule(np.nan_to_num(median), has_core, in_zone, low_red)
        filled = filled & has_core & in_zone
        ink[member] = ids.astype(np.uint8)[labels[member] - 1]
        glitter[member] = filled[labels[member] - 1]
        areas = ndi.sum(member, labels, index=np.arange(1, count + 1))
        for i, b in enumerate(boxes):
            report.append((names[i] + (" filled" if filled[i] else ""), b[1].start + origin[0], b[0].start + origin[1],
                           b[1].stop + origin[0], b[0].stop + origin[1], int(areas[i]), float(median[i])))

    def red_rule(green, has_core, in_zone, low_red):
        t = np.clip((green - PINK_FROM) / (PINK_FULL - PINK_FROM), 0.0, 1.0)
        step = np.where(has_core & in_zone, np.round(t * t * (3.0 - 2.0 * t) * PINK_STEPS), 0).astype(int)
        step[step < PINK_MIN_STEP] = 0
        return _RED + step, step > 0, [f"red, pink {v}/{PINK_STEPS}" for v in step]

    def yellow_rule(blue, has_core, in_zone, low_red):
        brown = low_red < BROWN_LEVEL
        return np.where(brown, _BROWN, _YELLOW), ~brown & (blue > YELLOW_GLITTER), ["brown" if b else "yellow" for b in brown]

    def teal_rule(red, has_core, in_zone, low_red):
        silver = has_core & in_zone & (red > SILVER_LEVEL)
        return np.where(silver, _SILVER, _TEAL), silver, ["silver" if v else "teal" for v in silver]

    decide(1, 1, red_rule)
    decide(2, 2, yellow_rule)
    decide(3, 0, teal_rule)
    return ink, glitter, report


def palette() -> np.ndarray:
    """Linear-light colour of every ink id."""
    red, pink = _to_linear(RED), _to_linear(PINK)
    table = np.zeros((_RED + PINK_STEPS + 1, 3), np.float32)
    table[_TEAL], table[_YELLOW], table[_BROWN], table[_SILVER] = (_to_linear(c) for c in (TEAL, YELLOW, BROWN, SILVER))
    for k in range(PINK_STEPS + 1):
        table[_RED + k] = red + (pink - red) * (k / PINK_STEPS)
    return table


# ----------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------

def _line_footprints(length: int) -> list:
    """Straight-line structuring elements of the given length, every 22.5 degrees or so."""
    half = length // 2
    steps = np.arange(-half, half + 1)
    out = []
    for dx, dy in ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1)):
        scale = max(abs(dx), abs(dy))
        xs, ys = np.round(steps * dx / scale).astype(int), np.round(steps * dy / scale).astype(int)
        line = np.zeros((2 * half + 1, 2 * half + 1), bool)
        line[ys + half, xs + half] = True
        rows, cols = np.nonzero(line.any(axis=1))[0], np.nonzero(line.any(axis=0))[0]
        out.append(line[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    return out


def ink_layer(ratio: np.ndarray, support: np.ndarray, ink: np.ndarray, glitter: np.ndarray, origin=(0, 0)):
    """The print as (premultiplied linear RGB, opacity) at the resolution of `ratio`."""
    # Paper-bright pinholes enclosed by print and touching a glittery shape are glare.
    holes = ndi.binary_fill_holes(support) & ~support
    labels, count = ndi.label(holes)
    if count:
        index = np.arange(1, count + 1)
        small = ndi.sum(holes, labels, index=index) < HOLE_MAX_MM2 * PX_PER_MM**2
        touches = ndi.maximum(ndi.binary_dilation(glitter, iterations=2), labels, index=index) > 0
        holes = np.concatenate([[False], small & touches])[labels]
    filled = support | holes
    del labels

    # Every pixel near the print takes the ink (and the drawing mode) of the nearest printed pixel.
    dist, (iy, ix) = ndi.distance_transform_edt(~support, return_indices=True)
    near = dist <= LABEL_REACH_PX
    del dist
    ink_near = np.where(near, ink[iy, ix], 0).astype(np.uint8)
    glitter_near = near & glitter[iy, ix]
    del iy, ix

    # Plain ink: opacity follows the photo's own ink depth, so edges, hairlines
    # and the unprinted veins keep their real profile.
    depth = 1.0 - np.clip(ratio.min(axis=-1), 0.0, 1.0)
    opacity = np.clip((depth - Q_LO) / (Q_HI - Q_LO), 0.0, 1.0)
    opacity[~ndi.binary_dilation(support, iterations=1)] = 0.0
    del depth

    # Ink has a slight sheen where the light catches the paper's grain: lighter
    # flecks fully enclosed by solid ink are closed. Veins and counters are far larger.
    def close_flecks(area: np.ndarray, max_mm2: float) -> None:
        solid = area >= SOLID_OPACITY
        flecks = ndi.binary_fill_holes(solid) & ~solid
        labels, count = ndi.label(flecks)
        if count:
            small = ndi.sum(flecks, labels, index=np.arange(1, count + 1)) < max_mm2 * PX_PER_MM**2
            area[np.concatenate([[False], small])[labels]] = 1.0

    close_flecks(opacity, PINHOLE_MAX_MM2)
    # Around the glittery icons the plain inks catch the light as well. A fleck
    # is short in every direction, a vein is long in one: closing along lines in
    # eight directions and keeping the lightest result spares the veins.
    box = _glitter_box(origin)
    closed = [ndi.grey_closing(opacity[box], footprint=line) for line in _line_footprints(SHEEN_CLOSE_PX)]
    opacity[box] = np.minimum.reduce(closed)
    del closed
    close_flecks(opacity[box], BOX_PINHOLE_MAX_MM2)
    firm = ndi.gaussian_filter(opacity[box], BOX_FIRM_BLUR)
    opacity[box] = np.clip((firm - BOX_FIRM_LO) / (BOX_FIRM_HI - BOX_FIRM_LO), 0.0, 1.0)

    # Glitter: a filled silhouette with a soft edge.
    paper_side = ndi.binary_dilation(~filled, iterations=SILHOUETTE_SHRINK_PX)
    silhouette = ndi.gaussian_filter((filled & ~paper_side).astype(np.float32), SILHOUETTE_BLUR)
    silhouette = np.clip((silhouette - SILHOUETTE_LO) / (SILHOUETTE_HI - SILHOUETTE_LO), 0.0, 1.0)
    opacity = np.where(glitter_near, silhouette, opacity).astype(np.float32)
    opacity[ink_near == 0] = 0.0
    del silhouette, paper_side

    colour = palette()[ink_near] * opacity[..., None]
    return colour, opacity


def paper_stock(size, seed: int) -> np.ndarray:
    """Clean white card stock, float sRGB (H, W, 3)."""
    flat = np.array(PAPER, np.float32)
    stock = paper.cream_paper(size[0], size[1], seed=seed, base=PAPER)
    coarse = ndi.gaussian_filter(stock.mean(axis=2), PAPER_MOTTLE_PX)
    stock *= ((coarse.mean() / coarse) ** (1.0 - PAPER_MOTTLE_KEEP))[..., None]
    return flat + PAPER_TEXTURE * (stock - flat)


def render_front(colour: np.ndarray, opacity: np.ndarray) -> np.ndarray:
    """Composite the print (at WARP_PX) over clean paper, at FRONT_PX."""
    lanczos = Image.Resampling.LANCZOS
    a = np.clip(_resize(opacity, FRONT_PX, lanczos), 0.0, 1.0)[..., None]
    c = np.stack([_resize(colour[..., k], FRONT_PX, lanczos) for k in range(3)], axis=-1)
    stock = _to_linear(paper_stock(FRONT_PX, SEED_FRONT))
    out = stock * (1.0 - a) + np.clip(c, 0.0, 1.0)
    return np.clip(_to_srgb(out), 0, 255).round().astype(np.uint8)


def render_back() -> np.ndarray:
    """Plain stock for the back cover: the same paper, another seed, half the resolution."""
    full = Image.fromarray(np.clip(paper_stock(FRONT_PX, SEED_BACK), 0, 255).round().astype(np.uint8), mode="RGB")
    return np.asarray(full.resize(BACK_PX, Image.Resampling.LANCZOS))


def design_margins_mm(opacity: np.ndarray) -> tuple:
    """Clear paper (left, top, right, bottom) between the card edges and the print, in mm."""
    ys, xs = np.nonzero(opacity > 0.5)
    h, w = opacity.shape
    kx, ky = PAGE_MM[0] / w, PAGE_MM[1] / h
    return tuple(round(float(v), 1) for v in (xs.min() * kx, ys.min() * ky, (w - 1 - xs.max()) * kx, (h - 1 - ys.max()) * ky))


def build_layer():
    """(premultiplied linear RGB, opacity) of the print at WARP_PX, plus the shape report."""
    ratio = flat_field(rectified())
    support = ink_support(ratio)
    # Everything after this only needs the neighbourhood of the design.
    ys, xs = np.nonzero(support)
    pad = 4 * LABEL_REACH_PX
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1
    del ys, xs
    ratio = np.ascontiguousarray(ratio[y0:y1, x0:x1])
    support = np.ascontiguousarray(support[y0:y1, x0:x1])
    ink, glitter, report = classify(ratio, support, origin=(x0, y0))
    part_colour, part_opacity = ink_layer(ratio, support, ink, glitter, origin=(x0, y0))
    del ratio, support, ink, glitter
    colour = np.zeros((WARP_PX[1], WARP_PX[0], 3), np.float32)
    opacity = np.zeros((WARP_PX[1], WARP_PX[0]), np.float32)
    colour[y0:y1, x0:x1], opacity[y0:y1, x0:x1] = part_colour, part_opacity
    return colour, opacity, report


def main() -> None:
    colour, opacity, report = build_layer()
    drawn = [name for name, *_ in report]
    print(f"  {len(drawn)} shapes: " + ", ".join(
        f"{sum(name.startswith(ink) for name in drawn)} {ink}" for ink in ("teal", "red", "yellow", "brown", "silver")
    ) + f"; {sum('filled' in name for name in drawn)} drawn as glitter silhouettes")
    left, top, right, bottom = design_margins_mm(opacity)
    print(f"  print clears the card edges by {left} (spine), {top} (top), {right} (fore edge), {bottom} (bottom) mm")
    save_flat("cover_front", render_front(colour, opacity), PAGE_MM)
    save_flat("cover_back", render_back(), PAGE_MM)


if __name__ == "__main__":
    main()
