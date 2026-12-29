"""Procedural paper stock shared by the cover and the inside pages.

Colours are albedo (what the paper looks like in neutral light), not the dim
values measured in the photographs.
"""
import numpy as np
from scipy import ndimage as ndi

CREAM = (243, 236, 214)        # inside liner
GREEN = (30, 74, 60)           # cover stock and all dark-green print
KNIT_RED = (196, 32, 38)
KNIT_WHITE = (250, 248, 242)


def _noise(h: int, w: int, seed: int, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = ndi.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma)
    return n / max(1e-6, float(n.std()))


def cream_paper(w: int, h: int, seed: int = 7, base=CREAM) -> np.ndarray:
    """Soft uncoated cream stock: faint mottling plus fine grain. Float RGB (H, W, 3)."""
    mottled = 1.0 + 0.012 * _noise(h, w, seed, 24.0) + 0.008 * _noise(h, w, seed + 1, 3.0)
    grain = 1.0 + 0.010 * _noise(h, w, seed + 2, 0.7)
    return np.clip(np.array(base, np.float32)[None, None, :] * (mottled * grain)[..., None], 0, 255)


def ribbed_green(w: int, h: int, seed: int = 11, base=GREEN, rib_period_px: float = 7.0) -> np.ndarray:
    """Dark green cover stock with fine vertical ribbing, as on the real cover. Float RGB."""
    x = np.arange(w, dtype=np.float32)[None, :]
    wobble = 0.6 * _noise(h, w, seed, 18.0)
    ribs = 0.5 + 0.5 * np.sin(2 * np.pi * (x + wobble) / rib_period_px)
    shade = 1.0 + 0.085 * (ribs - 0.5) + 0.03 * _noise(h, w, seed + 1, 30.0) + 0.02 * _noise(h, w, seed + 2, 0.8)
    return np.clip(np.array(base, np.float32)[None, None, :] * shade[..., None], 0, 255)
