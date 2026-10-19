"""AR Filters package: alpha blending, landmark geometry, and jitter smoothing."""

from backend.app.vision.ar_filters.blending import (
    alpha_blend_overlay,
    rotate_and_scale_overlay,
)
from backend.app.vision.ar_filters.geometry import (
    EMAFilter,
    OverlayTransformFilter,
    compute_eye_line,
    compute_glasses_placement,
    compute_hat_placement,
    compute_mustache_placement,
)

__all__ = [
    "EMAFilter",
    "OverlayTransformFilter",
    "alpha_blend_overlay",
    "compute_eye_line",
    "compute_glasses_placement",
    "compute_hat_placement",
    "compute_mustache_placement",
    "rotate_and_scale_overlay",
]
