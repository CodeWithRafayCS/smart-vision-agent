"""
Robust alpha blending and image compositing routines for AR filter overlays.
Implements the Section A.3 alpha blending formula with edge-clipping protection.
"""

from __future__ import annotations

import cv2
import numpy as np


def alpha_blend_overlay(
    frame: np.ndarray,
    overlay_bgra: np.ndarray,
    top_left_x: int,
    top_left_y: int,
) -> np.ndarray:
    """
    Alpha-blends a 4-channel BGRA overlay onto a 3-channel BGR base frame.

    Formula (Section A.3):
        blended = alpha * overlay_bgr + (1.0 - alpha) * frame_roi

    Guarantees:
        Clips overlay and frame intersection strictly within valid pixel bounds,
        preventing crashes or out-of-bounds errors when face is near frame edges.
    """
    if overlay_bgra is None or overlay_bgra.size == 0:
        return frame
    if frame is None or frame.size == 0:
        return frame

    frame_h, frame_w = frame.shape[:2]
    ov_h, ov_w = overlay_bgra.shape[:2]

    # Calculate overlapping intersection coordinates on the base frame
    x1_frame = max(0, top_left_x)
    y1_frame = max(0, top_left_y)
    x2_frame = min(frame_w, top_left_x + ov_w)
    y2_frame = min(frame_h, top_left_y + ov_h)

    # Return unchanged frame if overlay lies completely outside frame boundary
    if x1_frame >= x2_frame or y1_frame >= y2_frame:
        return frame

    # Corresponding region of interest (ROI) within the overlay
    x1_ov = x1_frame - top_left_x
    y1_ov = y1_frame - top_left_y
    x2_ov = x1_ov + (x2_frame - x1_frame)
    y2_ov = y1_ov + (y2_frame - y1_frame)

    overlay_roi = overlay_bgra[y1_ov:y2_ov, x1_ov:x2_ov]
    frame_roi = frame[y1_frame:y2_frame, x1_frame:x2_frame]

    # Normalize alpha channel to 0.0 - 1.0 (shape: (H, W, 1))
    alpha = (overlay_roi[:, :, 3].astype(np.float32) / 255.0)[:, :, np.newaxis]
    overlay_bgr = overlay_roi[:, :, :3].astype(np.float32)
    frame_f = frame_roi.astype(np.float32)

    # Blend per pixel (Section A.3)
    blended = alpha * overlay_bgr + (1.0 - alpha) * frame_f
    frame[y1_frame:y2_frame, x1_frame:x2_frame] = blended.astype(np.uint8)

    return frame


def rotate_and_scale_overlay(
    overlay_bgra: np.ndarray,
    target_width: int,
    angle_degrees: float,
) -> np.ndarray:
    """
    Resizes and rotates a transparent BGRA asset while preserving alpha channel transparency.
    """
    if target_width <= 0 or overlay_bgra is None or overlay_bgra.size == 0:
        return overlay_bgra

    orig_h, orig_w = overlay_bgra.shape[:2]
    aspect_ratio = orig_h / orig_w
    target_height = max(1, int(target_width * aspect_ratio))

    # Resize asset
    resized = cv2.resize(
        overlay_bgra,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA if target_width < orig_w else cv2.INTER_LINEAR,
    )

    # If angle is minimal, skip rotation matrix
    if abs(angle_degrees) < 0.5:
        return resized

    center = (target_width / 2.0, target_height / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_degrees, scale=1.0)

    # Compute bounding box of rotated image to avoid clipping corners
    cos_val = abs(rot_mat[0, 0])
    sin_val = abs(rot_mat[0, 1])
    new_w = int((target_height * sin_val) + (target_width * cos_val))
    new_h = int((target_height * cos_val) + (target_width * sin_val))

    # Adjust rotation matrix for translation to new center
    rot_mat[0, 2] += (new_w / 2.0) - center[0]
    rot_mat[1, 2] += (new_h / 2.0) - center[1]

    # Warp affine with transparent border (0, 0, 0, 0)
    rotated = cv2.warpAffine(
        resized,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    return rotated
