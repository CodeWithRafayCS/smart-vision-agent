"""AR Filters package: alpha blending, landmark geometry, adaptive EMA smoothing, and 3D pose."""

from backend.app.vision.ar_filters.blending import (
    alpha_blend_overlay,
    rotate_and_scale_overlay,
)
from backend.app.vision.ar_filters.geometry import (
    AdaptiveEMAFilter,
    EMAFilter,
    OverlayTransformFilter,
    compute_eye_line,
    compute_glasses_placement,
    compute_hat_placement,
    compute_mustache_placement,
    estimate_head_pose_angles,
)

__all__ = [
    "AdaptiveEMAFilter",
    "EMAFilter",
    "OverlayTransformFilter",
    "alpha_blend_overlay",
    "compute_eye_line",
    "compute_glasses_placement",
    "compute_hat_placement",
    "compute_mustache_placement",
    "estimate_head_pose_angles",
    "rotate_and_scale_overlay",
]
