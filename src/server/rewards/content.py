"""Content factor: stops blank renders from earning format/validity points."""
from __future__ import annotations

import numpy as np
from PIL import Image

_SIZE = (32, 32)
_NEAR_WHITE = 240
_MIN_REF_CONTENT = 0.01
_MIN_PRED_CONTENT = 0.005


def _nonwhite_fraction(image: Image.Image) -> float:
    arr = np.array(image.convert("RGB").resize(_SIZE))
    return float((arr < _NEAR_WHITE).any(axis=-1).mean())


def content_factor(pred: Image.Image, ref: Image.Image) -> float:
    """Multiplier for the total reward: 0 for a blank render of a non-blank page, else 1."""
    pred_content = _nonwhite_fraction(pred)
    if _nonwhite_fraction(ref) > _MIN_REF_CONTENT and pred_content < _MIN_PRED_CONTENT:
        return pred_content / _MIN_PRED_CONTENT
    return 1.0
