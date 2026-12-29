"""Lift ink off photographed paper by flat-fielding.

ratio = photo / local paper colour, per channel. Bare paper comes out as 1.0
whatever the lighting was; ink comes out below 1.0 with its pressure and hue
intact. Multiply a clean synthetic paper by the ratio to re-ink it.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def paper_background(rgb: np.ndarray, scale: int = 8, element_px: int = 21, blur_px: float = 6.0) -> np.ndarray:
    """Estimate the unmarked paper colour under every pixel.

    rgb: float array (H, W, 3). Works at 1/scale resolution: a grey closing
    removes dark marks narrower than element_px (in reduced pixels), then a
    blur smooths it. Choose element_px wider than the widest stroke.
    """
    h, w = rgb.shape[:2]
    small_size = (max(1, w // scale), max(1, h // scale))
    out = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        small = np.asarray(
            Image.fromarray(rgb[..., c].astype(np.float32), mode="F").resize(small_size, Image.Resampling.BOX)
        )
        closed = ndi.grey_closing(small, size=(element_px, element_px))
        smooth = ndi.gaussian_filter(closed, blur_px)
        out[..., c] = np.asarray(Image.fromarray(smooth, mode="F").resize((w, h), Image.Resampling.BICUBIC))
    return np.maximum(out, 1.0)


def ink_ratio(rgb: np.ndarray, background: np.ndarray, knee: float = 0.92, floor: float = 0.0) -> np.ndarray:
    """Per-channel transmission of the ink layer, in [floor, 1].

    Values above `knee` (paper grain, sensor noise) are eased to exactly 1 so
    only real marks survive.
    """
    ratio = np.clip(rgb.astype(np.float32) / background, 0.0, 1.0)
    darkest = ratio.min(axis=-1, keepdims=True)
    # Smoothstep from knee-0.12 (fully kept) to knee (fully erased), driven by the darkest channel.
    t = np.clip((knee - darkest) / 0.12, 0.0, 1.0)
    keep = t * t * (3.0 - 2.0 * t)
    out = 1.0 - keep * (1.0 - ratio)
    return np.clip(out, floor, 1.0)


def apply_ink(paper: np.ndarray, ratio: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Multiply clean paper (float RGB 0..255) by an ink ratio layer."""
    r = 1.0 - strength * (1.0 - ratio)
    return np.clip(paper * r, 0.0, 255.0)
