"""The printed cardinal for card1 (texture "cardinal"), lifted from a photograph.

Source: the half-closed photo, where the bird is sharp, whole and lying against
the plain cream page (in the close-up it is out of focus and over-exposed).

The bird is a flat print glued to one tree slice, so every photo shows it
through some affine squash. TO_SLICE_MM undoes that: it maps a pixel of the
source crop to millimetres (s, h) in the plane of the tree slice, as the bird
stands on the open card. It was found by rectifying the tree-slice plane in
the angled photo with a fitted camera and matching this photo's silhouette to
that one (overlap 93 percent); the numbers are simply recorded here.

Steps: colour-key the bird (warm, saturated pixels), smooth the outline, heal
the white crease across the tail, replace the outermost ring of colour with
colour from just inside (no page or bough spill), even out the lighting a
little, sharpen the print slightly, warp to the slice plane 3x oversize, and
reduce that to 16 px/mm.

Run with:  python3 tools/build_assets.py cardinal
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from lib.alpha import save_slice
from lib.paths import PHOTO_HALF_CLOSED, geometry
from lib.svgraster import SliceCanvas, downsample_rgba

Image.MAX_IMAGE_PIXELS = None       # the source photo is 36 MP

# ---- source ------------------------------------------------------------------
CROP = (4600, 1150, 5250, 2200)     # left, top, right, bottom in the photo
# Crop pixel (x, y) -> (s, h) in mm on the real tree slice: [s, h] = TO_SLICE_MM @ [x, y, 1].
TO_SLICE_MM = np.array([[0.01742, 0.02205, -3.507],
                        [0.02817, -0.01331, 88.017]])

# ---- output ------------------------------------------------------------------
LENGTH_MM = 24.0                    # crest to tail tip (it measures 24.5 on the photos' scale)
SS = 3                              # oversampling of the warp
PAD_PX = 10

# ---- keying ------------------------------------------------------------------
KEY_BLUR_PX = 1.5
KEY_LEVEL = 0.36                    # warm saturation above this is bird (cream page: 0.12, mask: 0.6)
OUTLINE_BLUR_PX = 2.5               # rounds off pixel-level raggedness in the outline
INSET_PX = 3.5                      # trims the unprinted white rim of the paper off the key
SAFE_PX = 7.0                       # colour closer to the edge than this is replaced from inside
RIM_PX = 14.0                       # a little deeper, paper-white haze is replaced as well:
RIM_MIN_RGB = 78.0                  # ... pixels with every channel above this
RIM_MAX_SAT = 0.60                  # ... and less saturated than this (the beak is 0.7 and darker)
CREASE_BOX = (182, 630, 265, 705)   # where the white crease crosses the tail (crop pixels)
CREASE_GREEN = 68.0                 # the tail's own green channel stays below this

# ---- tone ---------------------------------------------------------------------
GAIN = (1.13, 0.98, 0.98)           # photo -> albedo: lifts the dim scarlet without clipping it
EVEN_SIGMA_PX = 45.0                # scale of the lighting that is evened out
EVEN_STRENGTH = 0.35                # 0 = leave as shot, 1 = flatten completely
EVEN_LIMITS = (0.85, 1.45)
CRISP_SIGMA_PX = 3.0                # unsharp mask that wins back a little of what the phone smoothed away
CRISP_AMOUNT = 0.5                  # (crest, mask and beak edges); more than this brings up sensor noise


def warm_saturation(rgb: np.ndarray) -> np.ndarray:
    """Saturation of red-to-orange pixels, 0 elsewhere: high on the bird, bright or dark."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top, bottom = rgb.max(axis=-1), rgb.min(axis=-1)
    warm = (r >= 1.22 * g) & (r >= 1.1 * b) & (r > 22.0)
    return np.where(warm, (top - bottom) / np.maximum(top, 1.0), 0.0)


def largest_piece(mask: np.ndarray) -> np.ndarray:
    labels, count = ndi.label(mask)
    if count == 0:
        raise RuntimeError("cardinal: the colour key found no bird in the crop")
    sizes = ndi.sum(mask, labels, range(1, count + 1))
    return labels == 1 + int(np.argmax(sizes))


def key_bird(rgb: np.ndarray) -> np.ndarray:
    """Boolean silhouette of the bird in the source crop."""
    keyed = ndi.gaussian_filter(warm_saturation(rgb), KEY_BLUR_PX) > KEY_LEVEL
    solid = ndi.binary_fill_holes(largest_piece(keyed))
    smooth = ndi.gaussian_filter(solid.astype(np.float32), OUTLINE_BLUR_PX) > 0.5
    return ndi.distance_transform_edt(smooth) > INSET_PX


def fill_from_nearest(rgb: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Every pixel outside `good` takes the colour of the nearest pixel inside it."""
    _, (iy, ix) = ndi.distance_transform_edt(~good, return_indices=True)
    return rgb[iy, ix]


def heal_and_defringe(rgb: np.ndarray, bird: np.ndarray) -> np.ndarray:
    """Remove the tail crease and any background colour along the outline."""
    depth = ndi.distance_transform_edt(bird)
    x0, y0, x1, y1 = CREASE_BOX
    crease = np.zeros_like(bird)
    crease[y0:y1, x0:x1] = rgb[y0:y1, x0:x1, 1] > CREASE_GREEN
    crease = ndi.binary_dilation(crease, iterations=4)
    haze = (depth < RIM_PX) & (rgb.min(axis=-1) > RIM_MIN_RGB) & (warm_saturation(rgb) < RIM_MAX_SAT)
    good = (depth > SAFE_PX) & ~crease & ~ndi.binary_dilation(haze, iterations=2)
    filled = fill_from_nearest(rgb, good)
    soft = np.stack([ndi.gaussian_filter(filled[..., c], 1.5) for c in range(3)], axis=-1)
    return np.where(good[..., None], rgb, soft)


def even_lighting(rgb: np.ndarray, bird: np.ndarray) -> np.ndarray:
    """Albedo gain, then a gentle large-scale brightness equalisation inside the bird."""
    out = rgb * np.array(GAIN, np.float32)
    luma = out @ np.array([0.299, 0.587, 0.114], np.float32)
    weight = ndi.gaussian_filter(bird.astype(np.float32), EVEN_SIGMA_PX)
    local = ndi.gaussian_filter(luma * bird, EVEN_SIGMA_PX) / np.maximum(weight, 1e-3)
    typical = float(np.median(luma[bird]))
    gain = np.clip((typical / np.maximum(local, 1.0)) ** EVEN_STRENGTH, *EVEN_LIMITS)
    return np.clip(out * gain[..., None], 0.0, 255.0)


def crisp(rgb: np.ndarray) -> np.ndarray:
    """Mild unsharp mask. Safe at the outline: by now the background is bird colour too."""
    blur = np.stack([ndi.gaussian_filter(rgb[..., c], CRISP_SIGMA_PX) for c in range(3)], axis=-1)
    return np.clip(rgb + CRISP_AMOUNT * (rgb - blur), 0.0, 255.0)


def placement(bird: np.ndarray):
    """Scale and origin that put the bird in texture millimetres.

    Returns (scale, s0, h0): texture (s, h) = scale * (slice (s, h) - (s0, h0)),
    with the crest-to-tail length equal to LENGTH_MM and (0, 0) at the bottom
    centre of the bird's bounding box.
    """
    edge = bird & ~ndi.binary_erosion(bird)
    ys, xs = np.nonzero(edge)
    pts = np.stack([xs, ys, np.ones_like(xs)], axis=1) @ TO_SLICE_MM.T
    hull = pts[:: max(1, len(pts) // 1500)]
    length = float(np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1)).max())
    s0 = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
    return LENGTH_MM / length, s0, float(pts[:, 1].min())


def build():
    """Return (rgba, px_per_mm, anchor_px) for the cardinal."""
    with Image.open(PHOTO_HALF_CLOSED) as photo:
        rgb = np.asarray(photo.crop(CROP).convert("RGB"), dtype=np.float32)
    bird = key_bird(rgb)
    colour = crisp(even_lighting(heal_and_defringe(rgb, bird), bird))
    scale, s0, h0 = placement(bird)

    bounds = geometry()["textures"]["cardinal"]
    px_per_mm = bounds["pxPerMm"]
    hi = SliceCanvas(bounds["sMin"], bounds["sMax"], bounds["hMax"], bounds.get("hMin", 0.0),
                     px_per_mm=px_per_mm * SS, pad_px=PAD_PX * SS, supersample=1)
    # Texture pixel -> slice mm -> source pixel (inverse of TO_SLICE_MM).
    px, py = np.meshgrid(np.arange(hi.width_px) + 0.5, np.arange(hi.height_px) + 0.5)
    s = (px - hi.anchor_px[0]) / hi.px_per_mm / scale + s0
    h = (hi.anchor_px[1] - py) / hi.px_per_mm / scale + h0
    inverse = np.linalg.inv(TO_SLICE_MM[:, :2])
    sx, sy = np.einsum("ij,jhw->ihw", inverse, np.stack([s - TO_SLICE_MM[0, 2], h - TO_SLICE_MM[1, 2]]))
    sample = lambda img: ndi.map_coordinates(img, [sy - 0.5, sx - 0.5], order=1, mode="nearest")  # noqa: E731

    rgba = np.zeros((hi.height_px, hi.width_px, 4), np.uint8)
    for c in range(3):
        rgba[..., c] = np.clip(sample(colour[..., c]), 0, 255).round()
    soft_edge = ndi.gaussian_filter(bird.astype(np.float32), 1.0)
    rgba[..., 3] = np.where(sample(soft_edge) > 0.5, 255, 0)
    rgba = downsample_rgba(rgba, SS)

    # Report the anchor from the finished pixels: bottom centre of the bird's bounding box.
    ys, xs = np.nonzero(rgba[..., 3] >= 128)
    anchor = (0.5 * (xs.min() + xs.max() + 1), float(ys.max() + 1))
    size_mm = ((xs.max() + 1 - xs.min()) / px_per_mm, (ys.max() + 1 - ys.min()) / px_per_mm)
    return rgba, px_per_mm, anchor, size_mm


def main() -> None:
    rgba, px_per_mm, anchor, size_mm = build()
    bounds = geometry()["textures"]["cardinal"]
    if size_mm[0] > bounds["sMax"] - bounds["sMin"] or size_mm[1] > bounds["hMax"] - bounds.get("hMin", 0.0):
        raise RuntimeError(f"cardinal: the bird ({size_mm[0]:.1f} x {size_mm[1]:.1f} mm) does not fit its canvas")
    print(f"  cardinal: {rgba.shape[1]}x{rgba.shape[0]} px, bird {size_mm[0]:.1f} x {size_mm[1]:.1f} mm, "
          f"anchor px ({anchor[0]:.1f}, {anchor[1]:.1f})")
    save_slice("cardinal", rgba, px_per_mm, anchor)
