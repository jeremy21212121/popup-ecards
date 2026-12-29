"""Inside pages: card1/assets/page_left.webp and page_right.webp.

Each texture is one full 150 x 150 mm page (image top = card top; the fold is
the right edge of page_left and the left edge of page_right), rebuilt from
clean parts so that it looks freshly made and evenly lit:

  1. Rectify each page from the top-down photo. The two pages are different
     planes, so each gets its own homography, taken from straight lines fitted
     to the four edges of its cream liner.
  2. Flat-field the liner (photo / local paper colour) to lift everything that
     is darker than bare paper.
  3. Keep only what belongs to the card: the handwriting (kept as an ink
     ratio, so pen pressure and ink colour survive) and the dark-green
     decorations. Those are not print: the holly and the lettering are stencil
     cut-outs in the liner with the green cover stock showing through, so they
     are rebuilt as holes in the liner.
  4. Compose: ribbed green stock, cream liner with its one rounded corner and
     its cut-outs, the pen, the knit disc, soft gutter shading.

Nothing inside the knit disc is taken from the photo (the pop-up, its shadows
and the glare all live there). The disc is tools/build/knit_disc.png when the
knit script has produced it, otherwise a flat red placeholder. The photo is
still used to place that art: its size and height are fitted to the rows and
columns of the pattern that show between the pop-up's parts, so the rebuilt
pattern lands on the photographed one whatever the art's own framing is.

All positions are in page millimetres: x from the image's left edge, y from
the top. The only input is card1_inside_straight_on.jpg.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import signal

from lib import flatfield, paper, rectify
from lib.alpha import save_flat
from lib.paths import BUILD, PHOTO_INSIDE_TOP

PAGE_MM = 150.0
OUT_PX = 2048
WORK_PX = 4096                      # rectify and clean at 2x, downscale at the end
SIDES = ("left", "right")
KNIT_DISC = BUILD / "knit_disc.png"

# --- measured from the photo -------------------------------------------------------------
# Green border between the card edge and the liner (mm). "fold" is half of the green strip
# between the two liners. The right liner really does sit a little lower than the left one.
INSET = {
    "left": {"outer": 2.7, "top": 2.4, "bottom": 2.5, "fold": 1.1},
    "right": {"outer": 2.4, "top": 2.8, "bottom": 2.5, "fold": 1.1},
}
CORNER_RADIUS_MM = 23.7             # the one rounded liner corner, same on both pages
ROUNDED_CORNER = {"left": "bottom", "right": "top"}     # always on the outer side

# Hand-located liner corners in photo pixels (TL, TR, BR, BL), good to about 15 px; they
# only seed the edge search. The left page's bottom-left corner lies outside the frame.
COARSE_QUAD = {
    "left": [(201, 581), (3828, 993), (3814, 4195), (-8, 4520)],
    "right": [(3877, 1007), (6994, 1001), (7129, 4215), (3856, 4191)],
}
# Stretches of each liner edge (fractions from its left / top end) that are straight and
# unobstructed: they skip the rounded corner and, on the fold edge, the disc and pop-up.
EDGE_SPANS = {
    "left": {"top": [(0.03, 0.97)], "bottom": [(0.25, 0.97)],
             "left": [(0.03, 0.78)], "right": [(0.02, 0.12), (0.90, 0.98)]},
    "right": {"top": [(0.03, 0.80)], "bottom": [(0.03, 0.97)],
              "left": [(0.02, 0.12), (0.90, 0.98)], "right": [(0.25, 0.97)]},
}
DISC_GUESS_MM = (75.5, 53.0)        # centre y and radius; only seeds the circle fit

# --- placing the knit art ----------------------------------------------------------------
KNIT_FIT_PX = 1024                  # page size at which the art is matched to the photo
KNIT_SEARCH_MM = 2.5                # how far the art's centre may sit from the fitted disc centre
KNIT_SCALES = np.arange(0.98, 1.0301, 0.0025)   # art width / fitted disc diameter that are tried
KNIT_CLEAR_MM = 1.5                 # the match stays this far inside the disc outline and off the fold
KNIT_MIN_MATCH = 0.5                # a fit is trusted from this score up. Measured: left page 0.88, right
                                    # page (mostly pop-up and glare) 0.63, wrong art (flipped, turned,
                                    # random cells) 0.22 at most

# --- clean-up tuning ---------------------------------------------------------------------
EDGE_MARGIN_MM = 1.0                # the photo is not trusted this close to the liner edge
DISC_MARGIN_MM = 1.0                # ... nor this far outside the fitted disc
RING_MM = 0.5                       # how far into those zones a mark is followed
BG_SCALE = 8                        # paper colour is estimated at 1/8 resolution
BG_SIGMAS_MM = (6.0, 1.5)           # wide fill-in first, then fine where paper is plentiful
KNEE = 0.95                         # ratios above this are bare paper
GREEN_MIN = 4.0                     # photo G - R in a mark's core: cut-outs +9..+13, pen -12..-3
STROKE_MASS = 100.0                 # summed darkness (in WORK_PX pixels) of certain writing
DOT_MASS = 15.0                     # i-dots and periods measure 25..90 and sit within
DOT_REACH_MM = 3.0                  # ... this distance of a stroke; lone specks reach 26
CUT_SMOOTH_PX = 2.0                 # cut-out outline: denoise, unsharp-mask (radius, amount),
CUT_SHARPEN_PX = 8.0                # then take the contour at half the cut-out's depth
CUT_SHARPEN = 2.0
CUT_HALF = 0.42
CUT_SOFT = 0.10

# --- look --------------------------------------------------------------------------------
RIB_MM = 0.83                       # rib spacing of the green stock: 0.84 to 0.87 mm by FFT along both
                                    # pages' borders here, 0.83 mm on the cover (same sheet, same value)
PAPER_TEXTURE = 0.4                 # share of lib.paper's cream mottling kept (see compose)
GUTTER_DARKEN = 0.05                # liner darkening at the fold ...
GUTTER_WIDTH_MM = 4.0               # ... fading out over about this distance
SEEDS = {"left": 21, "right": 43}


# --- geometry ----------------------------------------------------------------------------

def liner_rect(side: str) -> tuple:
    """Liner rectangle (x0, y0, x1, y1) in page mm."""
    i = INSET[side]
    left, right = (i["outer"], i["fold"]) if side == "left" else (i["fold"], i["outer"])
    return left, i["top"], PAGE_MM - right, PAGE_MM - i["bottom"]


def fold_x(side: str) -> float:
    return PAGE_MM if side == "left" else 0.0


def mm_grid(n: int) -> tuple:
    """Page-mm coordinates (x row, y column) of the pixel centres of an n x n page."""
    c = (np.arange(n, dtype=np.float32) + 0.5) * (PAGE_MM / n)
    return c[None, :], c[:, None]


def liner_distance(side: str, x, y) -> np.ndarray:
    """Signed distance (mm) to the liner outline: negative inside, positive outside."""
    x0, y0, x1, y1 = liner_rect(side)
    d = np.maximum(np.maximum(x0 - x, x - x1), np.maximum(y0 - y, y - y1))
    r = CORNER_RADIUS_MM
    at_bottom = ROUNDED_CORNER[side] == "bottom"
    cx = x0 + r if side == "left" else x1 - r
    cy = y1 - r if at_bottom else y0 + r
    in_corner = ((x < cx) if side == "left" else (x > cx)) & ((y > cy) if at_bottom else (y < cy))
    return np.where(in_corner, np.hypot(x - cx, y - cy) - r, d)


# --- 1. rectify --------------------------------------------------------------------------

def edge_points(red: np.ndarray, p0, p1, spans, per_edge: int = 80, reach: int = 45, width: int = 9):
    """Points of steepest brightness change on scanlines across the edge p0 -> p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    along = (p1 - p0) / np.hypot(*(p1 - p0))
    across = np.array([-along[1], along[0]])
    offsets = np.arange(-reach, reach + 1)
    sideways = np.arange(width) - width // 2                # average a few neighbouring scanlines
    points = []
    for lo, hi in spans:
        for t in np.linspace(lo, hi, max(2, int(per_edge * (hi - lo)))):
            centre = p0 + t * (p1 - p0)
            xy = centre + offsets[:, None, None] * across + sideways[None, :, None] * along
            profile = ndi.map_coordinates(red, [xy[..., 1], xy[..., 0]], order=1, mode="nearest").mean(axis=1)
            grad = np.abs(np.gradient(ndi.gaussian_filter1d(profile, 1.5)))
            i = int(np.argmax(grad))
            if grad[i] < 8 or not 2 < i < len(offsets) - 3:
                continue                                    # no clear liner edge on this scanline
            curve = grad[i - 1] - 2 * grad[i] + grad[i + 1]
            sub = 0.5 * (grad[i - 1] - grad[i + 1]) / curve if curve else 0.0
            points.append(centre + (offsets[i] + sub) * across)
    return np.array(points)


def fit_liner_quad(red: np.ndarray, side: str) -> list:
    """Liner corners (TL, TR, BR, BL) in photo pixels, from four fitted edge lines.

    Straight edges are extended through the rounded corner, so these are the
    corners of the liner's bounding rectangle. `red` is the photo's red channel:
    cream, white and knit red are all bright in it and the green stock is dark.
    """
    tl, tr, br, bl = COARSE_QUAD[side]
    ends = {"top": (tl, tr), "bottom": (bl, br), "left": (tl, bl), "right": (tr, br)}
    line = {name: rectify.fit_line(edge_points(red, *ends[name], EDGE_SPANS[side][name])) for name in ends}
    return [rectify.intersect(line[a], line[b])
            for a, b in (("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left"))]


def rectify_page(photo: Image.Image, liner_quad, side: str) -> np.ndarray:
    """Warp the photo so the whole page fills a WORK_PX square (uint8 RGB)."""
    n, k = WORK_PX, WORK_PX / PAGE_MM
    x0, y0, x1, y1 = (v * k for v in liner_rect(side))
    liner_px = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    # Fitted points count pixel centres as integers; PIL puts them at +0.5.
    liner_photo = [(x + 0.5, y + 0.5) for x, y in liner_quad]
    to_photo = rectify.perspective_coeffs(liner_px, liner_photo)
    page_photo = rectify.apply_homography(to_photo, [(0, 0), (n, 0), (n, n), (0, n)])
    return np.asarray(rectify.warp_quad(photo, [tuple(p) for p in page_photo], (n, n)))


# --- knit disc ---------------------------------------------------------------------------

def fit_disc(rect: np.ndarray, side: str) -> tuple:
    """Fit a circle to the knit disc's outline on a rectified page: (cx, cy, r) in mm.

    Along rays from the expected centre, the disc edge is the outermost place where
    the colour stops being liner cream for at least a millimetre (pen strokes are
    thinner than that). A least-squares circle with outlier rejection does the rest.
    """
    k = WORK_PX / PAGE_MM
    cx0, (cy0, r0) = fold_x(side), DISC_GUESS_MM
    sample = rect[::16, ::16].reshape(-1, 3).astype(np.float32)
    cream = np.median(sample[sample[:, 0] > 120], axis=0)   # most bright pixels are bare liner
    step = 0.02
    radii = np.arange(r0 - 8.0, r0 + 8.0, step)
    run = int(1.0 / step)
    # Angles that sweep this page's half of the disc, staying clear of the fold strip.
    angles = np.pi / 2 + np.radians(np.arange(25.0, 155.5, 1.0)) * (1 if side == "left" else -1)
    points = []
    for a in angles:
        x = (cx0 + radii * np.cos(a)) * k - 0.5
        y = (cy0 + radii * np.sin(a)) * k - 0.5
        rgb = np.stack([ndi.map_coordinates(rect[..., c], [y, x], order=1, mode="nearest") for c in range(3)], -1)
        off_cream = np.abs(rgb / cream - 1.0).max(axis=1) > 0.12
        solid = ndi.minimum_filter1d(off_cream.astype(np.uint8), run, origin=-(run // 2)) > 0
        hits = np.nonzero(solid)[0]                         # starts of 1 mm runs that are all off-cream
        if len(hits):
            edge = radii[min(hits[-1] + run - 1, len(radii) - 1)]
            points.append((cx0 + edge * np.cos(a), cy0 + edge * np.sin(a)))
    pts = np.array(points)
    keep = np.ones(len(pts), bool)
    for _ in range(4):                                      # algebraic circle fit, then drop outliers
        system = np.c_[2 * pts[keep], np.ones(keep.sum())]
        (cx, cy, c), *_ = np.linalg.lstsq(system, (pts[keep] ** 2).sum(axis=1), rcond=None)
        r = float(np.sqrt(c + cx * cx + cy * cy))
        resid = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r
        keep = np.abs(resid) < max(0.15, 2.5 * float(np.std(resid[keep])))
    return float(cx), float(cy), r


def load_knit():
    """The knit art as uint8 RGB (H, W, 3) if the knit script has built it, else None."""
    if not KNIT_DISC.exists():
        return None
    rgba = np.asarray(Image.open(KNIT_DISC).convert("RGBA")).astype(np.float32)
    alpha = rgba[..., 3:4] / 255.0
    flat = rgba[..., :3] * alpha + np.array(paper.KNIT_WHITE, np.float32) * (1.0 - alpha)
    return flat.round().astype(np.uint8)


def knit_signal(rgb: np.ndarray) -> np.ndarray:
    """+1 on white knit, -1 on red knit, 0 on everything else (pop-up, deep shadow, liner)."""
    r, g, b = (rgb[..., c].astype(np.float32) for c in range(3))
    white = (g > 0.8 * r) & (g < 1.15 * r) & (b > 0.8 * r) & (r > 110)
    red = (g < 0.6 * r) & (b < 0.75 * r) & (r > 90)
    return white.astype(np.float32) - red.astype(np.float32)


def fit_knit(rect: np.ndarray, side: str, disc, art: np.ndarray) -> tuple:
    """Fit the knit art to the pattern photographed on one page: (match, width mm, centre y mm).

    The art is tried at a range of sizes and slid over the page's half of the disc;
    the placement whose red and white cells agree best with the photo wins. Pixels
    that are neither knit red nor knit white (the pop-up, its shadows) carry no
    weight, so the visible stretches of pattern decide. `match` is the score of
    that placement: the photo's knit pixels the art agrees with minus those it
    contradicts, as a share of all of them (1 = every one agrees).

    Only the size and the height are taken from the fit. Sideways the art stays
    centred on the fold, where its design is symmetric; the photographed halves
    sit about 0.3 mm further from the fold than that, each on its own side.
    """
    n, step = KNIT_FIT_PX, WORK_PX // KNIT_FIT_PX
    k = n / PAGE_MM
    cx, cy, r = disc
    inner = r - KNIT_SEARCH_MM - KNIT_CLEAR_MM              # leaves the art room to slide
    reach = int(round(KNIT_SEARCH_MM * k))
    y0, y1 = int((cy - inner) * k), int((cy + inner) * k)
    away = -1 if side == "left" else 1                      # direction from the fold into the page
    x0, x1 = sorted(int((fold_x(side) + away * d) * k) for d in (KNIT_CLEAR_MM, inner))
    crop = rect[y0 * step:y1 * step, x0 * step:x1 * step]
    photo = knit_signal(crop.reshape(y1 - y0, step, x1 - x0, step, 3).mean(axis=(1, 3)))
    x, y = mm_grid(n)
    photo[np.hypot(x[:, x0:x1] - cx, y[y0:y1] - cy) > inner] = 0.0
    cells = Image.fromarray(np.where(art[..., 1] > 128, 1.0, -1.0).astype(np.float32), mode="F")
    best = (0.0, 2 * r, cy)
    for scale in KNIT_SCALES:
        w = int(round(scale * 2 * r * k))
        resized = np.asarray(cells.resize((w, w), Image.Resampling.BILINEAR))
        top, left = cy * k - w / 2, fold_x(side) * k - w / 2        # art centred on the fitted disc
        row, col = int(round(y0 - top)) - reach, int(round(x0 - left)) - reach
        window = resized[row:row + (y1 - y0) + 2 * reach, col:col + (x1 - x0) + 2 * reach]
        score = signal.correlate(window, photo, mode="valid", method="fft")
        i, j = np.unravel_index(np.argmax(score), score.shape)
        match = float(score[i, j] / max(1.0, np.abs(photo).sum()))
        if match > best[0]:
            # Art row `row + i` lies under page row y0; unmoved it would be row `y0 - top`.
            best = (match, w / k, cy + (y0 - top - row - i) / k)
    return best


def knit_patch(art, width_mm: float, centre_y_mm: float, side: str, rows: tuple, cols: tuple) -> np.ndarray:
    """The knit pattern under a block of page pixels, as float RGB.

    rows and cols are (first, last + 1) in OUT_PX pixels. The art is a square
    width_mm wide whose centre sits on the fold at centre_y_mm; without art the
    block is flat red.
    """
    shape = (rows[1] - rows[0], cols[1] - cols[0])
    if art is None:
        return np.full(shape + (3,), paper.KNIT_RED, np.float32)
    # A rim of repeated edge pixels, so that a disc reaching past the art still gets pattern.
    pad = art.shape[0] // 16
    padded = Image.fromarray(np.pad(art, ((pad, pad), (pad, pad), (0, 0)), mode="edge"))
    per_px = art.shape[1] / (width_mm * OUT_PX / PAGE_MM)   # art pixels per page pixel

    def to_art(page_px: float, centre_mm: float) -> float:
        at = pad + art.shape[1] / 2 + (page_px - centre_mm * OUT_PX / PAGE_MM) * per_px
        return float(np.clip(at, 0, padded.width))

    box = (to_art(cols[0], fold_x(side)), to_art(rows[0], centre_y_mm),
           to_art(cols[1], fold_x(side)), to_art(rows[1], centre_y_mm))
    return np.asarray(padded.resize(shape[::-1], Image.Resampling.LANCZOS, box=box)).astype(np.float32)


# --- 2. and 3. lift the ink --------------------------------------------------------------

def paper_colour(rgb: np.ndarray, is_paper: np.ndarray) -> np.ndarray:
    """Bare-paper colour under every pixel: a blur of only the pixels known to be paper.

    Unlike a grey closing this bridges marks of any size (holly leaves, brush
    strokes), because marked pixels carry no weight. A fine blur follows the
    lighting closely; where it has too little paper to go on, a wide one fills in.
    """
    n, s = rgb.shape[0], BG_SCALE

    def shrink(a):
        return a.reshape(n // s, s, n // s, s).mean(axis=(1, 3), dtype=np.float32)

    weight = shrink(is_paper)
    out = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        value = shrink(np.where(is_paper, rgb[..., c], 0.0))
        small = np.zeros_like(weight)
        for sigma_mm in BG_SIGMAS_MM:
            sigma = sigma_mm * WORK_PX / PAGE_MM / s
            support = ndi.gaussian_filter(weight, sigma)
            estimate = ndi.gaussian_filter(value, sigma) / np.maximum(support, 1e-4)
            small += (estimate - small) * np.clip((support - 0.1) / 0.3, 0.0, 1.0)
        out[..., c] = np.asarray(Image.fromarray(small, mode="F").resize((n, n), Image.Resampling.BICUBIC))
    return np.maximum(out, 1.0)


def flat_field(rect: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Photo / paper colour per channel, before any knee: float32 (H, W, 3)."""
    rgb = rect.astype(np.float32)
    # First guess from the shared grey closing. It follows the lighting and removes pen
    # strokes, but it rides up on the bright halo the camera put around every stroke and
    # cannot bridge the large cut-outs, so it is only used to find bare paper, loosely.
    typical = np.median(rgb[::8, ::8][usable[::8, ::8]], axis=0)
    bare = usable & ((rgb / flatfield.paper_background(rgb)).min(axis=-1) > 0.85)
    bare &= (rgb / typical).min(axis=-1) > 0.5              # cut-outs: far darker than any shading
    for threshold in (0.95, None):
        background = paper_colour(rgb, ndi.binary_erosion(bare, iterations=2))
        if threshold:                                       # refine: drop faint marks and soft edges too
            bare = usable & ((rgb / background).min(axis=-1) > threshold)
    rgb /= background
    return rgb


def near(mask: np.ndarray, reach_mm: float) -> np.ndarray:
    """Pixels within reach_mm of a True pixel of mask (worked out at 1/8 resolution)."""
    n, s = mask.shape[0], BG_SCALE
    small = mask.reshape(n // s, s, n // s, s).any(axis=(1, 3))
    close = ndi.distance_transform_edt(~small) <= reach_mm * WORK_PX / PAGE_MM / s
    return close.repeat(s, axis=0).repeat(s, axis=1)


def lift_ink(rect: np.ndarray, side: str, disc) -> tuple:
    """Split a rectified page into (cut-out coverage, pen ratio), both at WORK_PX.

    cut-out: float (H, W), 1 where the green stock shows through the liner.
    pen:     float (H, W, 3), per-channel transmission of the handwriting, 1 on bare paper.
    """
    x, y = mm_grid(WORK_PX)
    # Clearance (mm) from everything that is not liner paper: the liner edge and the disc.
    clearance = np.minimum(-liner_distance(side, x, y) - EDGE_MARGIN_MM,
                           np.hypot(x - disc[0], y - disc[1]) - disc[2] - DISC_MARGIN_MM)
    usable = clearance > 0
    ratio = flatfield.ink_ratio(flat_field(rect, usable), 1.0, knee=KNEE)
    dark = 1.0 - ratio.min(axis=-1)

    # Connected marks, followed a little way beyond the usable area: a mark that runs
    # into an ignored zone is the pop-up, a shadow, the disc rim or the border, not ink.
    labels, count = ndi.label((dark > 0) & (clearance > -RING_MM), structure=np.ones((3, 3), bool))
    index = np.arange(1, count + 1)
    stray = ndi.maximum(~usable, labels, index) > 0
    peak = ndi.maximum(dark, labels, index)
    mass = ndi.sum(dark, labels, index)
    # Classify whole marks, never single pixels (edge pixels blend toward paper). In the
    # photo the dark core of green stock has G > R; the core of a pen stroke has R > G.
    core = dark > 0.6 * np.concatenate([[1.0], peak])[labels]
    greenness = ndi.mean(rect[..., 1].astype(np.float32) - rect[..., 0], labels * core, index)
    is_cut = ~stray & (greenness > GREEN_MIN) & (peak > 0.6)
    is_stroke = ~stray & ~is_cut & (mass >= STROKE_MASS)
    # Dots, periods and other small marks count only beside real strokes; on their own
    # they are fibres and specks in the paper.
    stroke_pixels = np.concatenate([[False], is_stroke])[labels]
    beside_stroke = ndi.maximum(near(stroke_pixels, DOT_REACH_MM), labels, index) > 0
    is_dot = ~stray & ~is_cut & ~is_stroke & (mass >= DOT_MASS) & beside_stroke

    kind = np.concatenate([[0], is_cut * 1 + (is_stroke | is_dot) * 2]).astype(np.uint8)[labels]
    # Cut-out outline = the half-depth contour of the darkness. The photo is soft (the
    # left page is out of focus), so denoise and sharpen first or thin veins close up.
    smooth = ndi.gaussian_filter(np.where(kind == 1, dark, 0.0), CUT_SMOOTH_PX)
    crisp = smooth + CUT_SHARPEN * (smooth - ndi.gaussian_filter(smooth, CUT_SHARPEN_PX))
    t = np.clip((crisp - (CUT_HALF - CUT_SOFT)) / (2 * CUT_SOFT), 0.0, 1.0)
    cutout = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    pen = np.where((kind == 2)[..., None], ratio, 1.0).astype(np.float32)
    return cutout, pen


# --- 4. compose --------------------------------------------------------------------------

def halve(layer: np.ndarray) -> np.ndarray:
    """Downscale a float layer in 0..1 from WORK_PX to OUT_PX with LANCZOS."""
    chans = layer.reshape(WORK_PX, WORK_PX, -1)
    out = [np.asarray(Image.fromarray(np.ascontiguousarray(chans[..., c]), mode="F")
                      .resize((OUT_PX, OUT_PX), Image.Resampling.LANCZOS)) for c in range(chans.shape[-1])]
    return np.clip(np.stack(out, axis=-1), 0.0, 1.0).reshape((OUT_PX, OUT_PX) + layer.shape[2:])


def compose(side: str, cutout: np.ndarray, pen: np.ndarray, disc_cy: float, disc_r: float, knit: tuple) -> np.ndarray:
    """Build the final page (uint8 RGB, OUT_PX square) from clean parts.

    knit is (art or None, art width in mm, y of the art's centre in mm).
    """
    n, k = OUT_PX, OUT_PX / PAGE_MM
    x, y = mm_grid(n)
    green = paper.ribbed_green(n, n, seed=SEEDS[side], rib_period_px=RIB_MM * k)
    # The real liner is smooth; at full strength the shared paper's mottling reads as
    # blotches behind the handwriting, so only part of it is kept.
    flat = np.array(paper.CREAM, np.float32)
    sheet = flat + PAPER_TEXTURE * (paper.cream_paper(n, n, seed=SEEDS[side] + 5) - flat)
    sheet = flatfield.apply_ink(sheet, pen)

    # Knit disc, centred on the fold. An even pixel diameter keeps the fold on a texel edge.
    d_px = 2 * int(round(disc_r * k))
    left, top = int(round(fold_x(side) * k)) - d_px // 2, int(round(disc_cy * k)) - d_px // 2
    x_lo, x_hi = max(left, 0), min(left + d_px, n)          # the half that falls on this page
    patch = (slice(top, top + d_px), slice(x_lo, x_hi))
    on_disc = np.clip(0.5 - (np.hypot(x - fold_x(side), y - disc_cy) - disc_r) * k, 0.0, 1.0)[patch][..., None]
    sheet[patch] += (knit_patch(*knit, side, (top, top + d_px), (x_lo, x_hi)) - sheet[patch]) * on_disc

    gutter = np.abs(x - fold_x(side)) / GUTTER_WIDTH_MM
    sheet *= (1.0 - GUTTER_DARKEN * np.exp(-gutter * gutter))[..., None]

    # The sheet covers the green stock inside the liner outline, except through the cut-outs.
    liner = np.clip(0.5 - liner_distance(side, x, y) * k, 0.0, 1.0) * (1.0 - cutout)
    page = green + (sheet - green) * liner[..., None]
    return np.clip(page, 0, 255).round().astype(np.uint8)


def main() -> None:
    photo = Image.open(PHOTO_INSIDE_TOP).convert("RGB")
    red = np.asarray(photo)[..., 0]
    art = load_knit()
    layers, discs, fits = {}, {}, []
    for side in SIDES:
        rect = rectify_page(photo, fit_liner_quad(red, side), side)
        discs[side] = fit_disc(rect, side)
        print(f"  {side}: disc centre ({discs[side][0]:.2f}, {discs[side][1]:.2f}) mm, "
              f"diameter {2 * discs[side][2]:.2f} mm")
        if art is not None:
            fits.append(fit_knit(rect, side, discs[side], art))
            print("    knit art fits at width {1:.2f} mm, centre y {2:.2f} mm (match {0:.2f})".format(*fits[-1]))
        layers[side] = [halve(layer) for layer in lift_ink(rect, side, discs[side])]
    # One disc for both pages, centred on the fold, so that the halves meet.
    disc_cy = float(np.mean([discs[side][1] for side in SIDES]))
    disc_r = float(np.mean([discs[side][2] for side in SIDES]))
    # One placement of the art for both pages too: the mean of the fits that can be trusted.
    # With none (or no art) the art's square is taken to be the disc's bounding square.
    trusted = [fit[1:] for fit in fits if fit[0] >= KNIT_MIN_MATCH]
    knit_width, knit_cy = np.mean(trusted, axis=0) if trusted else (2 * disc_r, disc_cy)
    print(f"  disc used: centre y {disc_cy:.2f} mm, diameter {2 * disc_r:.2f} mm; "
          + (f"{KNIT_DISC.name} {knit_width:.2f} mm wide, centre y {knit_cy:.2f} mm, from {len(trusted)} fit(s)"
             if art is not None else "flat red placeholder (no knit art yet)"))
    knit = (art, float(knit_width), float(knit_cy))
    for side in SIDES:
        save_flat(f"page_{side}", compose(side, *layers[side], disc_cy, disc_r, knit), (PAGE_MM, PAGE_MM))

