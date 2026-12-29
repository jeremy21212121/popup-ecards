"""Rasterise SVG in-process with librsvg + cairo, and author slices in millimetres."""
import gi

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg  # noqa: E402

import cairo  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def render_svg(svg: str, width: int, height: int) -> np.ndarray:
    """Render an SVG document to straight-alpha RGBA uint8, shape (height, width, 4)."""
    handle = Rsvg.Handle.new_from_data(svg.encode("utf-8"))
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    viewport = Rsvg.Rectangle()
    viewport.x, viewport.y, viewport.width, viewport.height = 0, 0, width, height
    handle.render_document(ctx, viewport)
    surface.flush()
    stride = surface.get_stride()
    raw = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape(height, stride // 4, 4)[:, :width]
    # cairo ARGB32 is premultiplied, stored B, G, R, A on little-endian machines.
    premult = raw[..., [2, 1, 0, 3]].astype(np.float32)
    return unpremultiply(premult)


def unpremultiply(premult: np.ndarray) -> np.ndarray:
    alpha = premult[..., 3:4]
    rgb = np.where(alpha > 0, premult[..., :3] * 255.0 / np.maximum(alpha, 1e-6), 0.0)
    out = np.concatenate([np.clip(rgb, 0, 255), np.clip(alpha, 0, 255)], axis=-1)
    return out.round().astype(np.uint8)


def downsample_rgba(rgba: np.ndarray, factor: int) -> np.ndarray:
    """Box/Lanczos downsample in premultiplied space so edges do not pick up fringes."""
    if factor == 1:
        return rgba
    f = rgba.astype(np.float32)
    f[..., :3] *= f[..., 3:4] / 255.0
    h, w = rgba.shape[:2]
    size = (w // factor, h // factor)
    chans = [
        np.asarray(Image.fromarray(f[..., i], mode="F").resize(size, Image.Resampling.LANCZOS))
        for i in range(4)
    ]
    return unpremultiply(np.stack(chans, axis=-1))


class SliceCanvas:
    """Author one pop-up slice in millimetres.

    Inside `body`, x is s (along the slice, + toward world +X) and y is h
    (up from the slice base). The canvas adds transparent padding and reports
    the pixel of the anchor point (s = 0, h = 0), measured from the top-left.
    """

    def __init__(self, s_min, s_max, h_max, h_min=0.0, px_per_mm=12, pad_px=10, supersample=2):
        self.s_min, self.s_max, self.h_min, self.h_max = s_min, s_max, h_min, h_max
        self.px_per_mm = px_per_mm
        self.pad_px = pad_px
        self.supersample = supersample
        self.width_px = int(round((s_max - s_min) * px_per_mm)) + 2 * pad_px
        self.height_px = int(round((h_max - h_min) * px_per_mm)) + 2 * pad_px
        self.anchor_px = (pad_px - s_min * px_per_mm, pad_px + h_max * px_per_mm)

    @classmethod
    def for_texture(cls, name: str, **kwargs) -> "SliceCanvas":
        """Canvas sized from the texture's nominal bounds in the card's geometry file."""
        from .paths import geometry

        b = geometry()["textures"][name]
        return cls(b["sMin"], b["sMax"], b["hMax"], b.get("hMin", 0.0), b.get("pxPerMm", 12), **kwargs)

    def document(self, body: str, defs: str = "") -> str:
        ax, ay = self.anchor_px
        k = self.px_per_mm
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width_px}" height="{self.height_px}" '
            f'viewBox="0 0 {self.width_px} {self.height_px}">'
            f"<defs>{defs}</defs>"
            f'<g transform="translate({ax},{ay}) scale({k},{-k})">{body}</g></svg>'
        )

    def render(self, body: str, defs: str = "") -> np.ndarray:
        ss = self.supersample
        big = render_svg(self.document(body, defs), self.width_px * ss, self.height_px * ss)
        return downsample_rgba(big, ss)

    def mm_to_px(self, s: float, h: float) -> tuple:
        ax, ay = self.anchor_px
        return (ax + s * self.px_per_mm, ay - h * self.px_per_mm)
