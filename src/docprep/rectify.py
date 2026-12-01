"""Perspective rectification to a fixed physical resolution, and field crops.

Cards are warped to their ISO size at 300 DPI (ID-1: 1011 x 638 px, ID-3: 1476 x 1039 px)
rather than to the template's pixel size: templates range from 349 to 3264 px wide, which
would leave some fields 10 px tall (too small for Tesseract) and others needlessly large.
At 300 DPI every Latin field in MIDV-500 is 21-56 px tall.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from .midv import TARGET_DPI, Field, Template

Quad = NDArray[np.float32]


def canvas_quad(w: int, h: int) -> Quad:
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)


def rectify(image: NDArray[np.uint8], quad: Quad, template: Template,
            dpi: float = TARGET_DPI) -> NDArray[np.uint8]:
    """Warp the document whose corners (TL, TR, BR, BL of the document) are `quad`."""
    w, h = template.canvas_size(dpi)
    m = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), canvas_quad(w, h))
    return cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def field_on_canvas(field: Field, template: Template, dpi: float = TARGET_DPI) -> Quad:
    w, h = template.canvas_size(dpi)
    return field.quad * np.array([w / template.width, h / template.height], np.float32)


def crop_field(canvas: NDArray[np.uint8], quad: Quad, pad: float = 0.15) -> NDArray[np.uint8]:
    """Axis-aligned crop around a field box, padded by `pad` x box height on every side."""
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    p = pad * (y1 - y0)
    h, w = canvas.shape[:2]
    xa, ya = max(0, int(np.floor(x0 - p))), max(0, int(np.floor(y0 - p)))
    xb, yb = min(w, int(np.ceil(x1 + p))), min(h, int(np.ceil(y1 + p)))
    return canvas[ya:yb, xa:xb]


def field_in_frame(field: Field, template: Template, frame_quad: Quad,
                   frame_shape: tuple[int, ...]) -> bool:
    """True if the whole field box is inside the camera frame (False for cut-off fields)."""
    m = cv2.getPerspectiveTransform(template.quad, np.asarray(frame_quad, np.float32))
    pts = cv2.perspectiveTransform(field.quad.reshape(-1, 1, 2), m).reshape(-1, 2)
    h, w = frame_shape[:2]
    return bool(np.all((pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)))
