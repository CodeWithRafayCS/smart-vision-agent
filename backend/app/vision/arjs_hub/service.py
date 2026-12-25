"""Local AR.js asset registry and Location-Based AR geospatial helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ARJS_DIR = PROJECT_ROOT / "models" / "arjs"

ARJS_ASSET_PATHS: Dict[str, str] = {
    "camera_calibration": "models/arjs/camera_para.dat",
    "marker_hiro_pattern": "models/arjs/markers/patt.hiro",
    "marker_hiro_image": "models/arjs/markers/hiro.png",
    "marker_kanji_pattern": "models/arjs/markers/patt.kanji",
    "nft_pinball_fset": "models/arjs/nft/pinball.fset",
    "nft_pinball_fset3": "models/arjs/nft/pinball.fset3",
    "nft_pinball_iset": "models/arjs/nft/pinball.iset",
}


def haversine_distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def calculate_bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute initial compass bearing (0..360 deg, 0=North) from point 1 to point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def arjs_status(root_dir: Path | None = None) -> Dict[str, Any]:
    """Report readiness of local AR.js marker patterns, NFT descriptors, and calibration assets."""
    base = root_dir or PROJECT_ROOT
    assets: Dict[str, Dict[str, Any]] = {}
    for key, rel in ARJS_ASSET_PATHS.items():
        path = base / rel
        available = path.is_file() and path.stat().st_size > 0
        assets[key] = {
            "path": rel,
            "web_path": "/" + rel,
            "available": available,
            "size_kb": round(path.stat().st_size / 1024.0, 1) if available else None,
        }

    markers_ready = bool(
        assets["camera_calibration"]["available"]
        and assets["marker_hiro_pattern"]["available"]
        and assets["marker_kanji_pattern"]["available"]
    )
    nft_ready = bool(
        assets["nft_pinball_fset"]["available"]
        and assets["nft_pinball_fset3"]["available"]
        and assets["nft_pinball_iset"]["available"]
    )
    return {
        "status": "ok",
        "repo": "https://github.com/AR-js-org/AR.js",
        "version": "3.4.8",
        "license": "MIT",
        "capabilities": {
            "marker_tracking": markers_ready,
            "nft_image_tracking": nft_ready,
            "location_based_ar": True,
        },
        "assets": assets,
    }
