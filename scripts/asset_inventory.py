"""
Smart Vision AI — Comprehensive Asset Inventory Scanner & Registry Generator.
Scans all 2D and 3D assets across the workspace, extracts geometric metadata,
verifies loading integrity, and generates a structured JSON inventory and TypeScript registry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
GLASSES_DIR = PROJECT_ROOT / "glasses"
ASSETS_DIR = PROJECT_ROOT / "assets"
PUBLIC_DIR = PROJECT_ROOT / "frontend" / "public"

OUTPUT_JSON_ROOT = PROJECT_ROOT / "assets" / "asset_inventory.json"
OUTPUT_JSON_FRONTEND = PROJECT_ROOT / "frontend" / "src" / "assets" / "asset_inventory.json"


def inspect_image(path: Path) -> Dict[str, Any]:
    """Inspect image dimensions, color mode, and transparency."""
    try:
        with Image.open(path) as img:
            w, h = img.size
            has_alpha = False
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                alpha = img.convert("RGBA").split()[-1]
                min_alpha = alpha.getextrema()[0]
                has_alpha = min_alpha < 255
            return {
                "can_load": True,
                "width": w,
                "height": h,
                "mode": img.mode,
                "has_transparency": has_alpha,
                "format": img.format,
            }
    except Exception as e:
        return {
            "can_load": False,
            "error": str(e),
        }


def inspect_glb_or_gltf(path: Path) -> Dict[str, Any]:
    """Inspect GLB/glTF for bounds, animations, skeletons, textures, materials."""
    try:
        if path.suffix.lower() == ".glb":
            with open(path, "rb") as fp:
                magic, ver, length = struct.unpack("<4sII", fp.read(12))
                if magic != b"glTF":
                    return {"can_load": False, "error": f"Invalid magic: {magic}"}
                chunk_len, chunk_type = struct.unpack("<II", fp.read(8))
                json_bytes = fp.read(chunk_len)
                data = json.loads(json_bytes.decode("utf-8", errors="ignore"))
        else:
            with open(path, "r", encoding="utf-8") as fp:
                data = json.load(fp)

        # Accessors min/max
        min_coords = [float("inf")] * 3
        max_coords = [float("-inf")] * 3
        for acc in data.get("accessors", []):
            if acc.get("type") == "VEC3" and "min" in acc and "max" in acc:
                for i in range(3):
                    min_coords[i] = min(min_coords[i], acc["min"][i])
                    max_coords[i] = max(max_coords[i], acc["max"][i])

        if min_coords[0] != float("inf"):
            span_x = round(max_coords[0] - min_coords[0], 3)
            span_y = round(max_coords[1] - min_coords[1], 3)
            span_z = round(max_coords[2] - min_coords[2], 3)
            center = [
                round((max_coords[i] + min_coords[i]) / 2.0, 3) for i in range(3)
            ]
        else:
            span_x, span_y, span_z = 0.0, 0.0, 0.0
            center = [0.0, 0.0, 0.0]

        animations = [a.get("name", "unnamed") for a in data.get("animations", [])]
        skins = data.get("skins", [])
        textures = data.get("textures", []) or data.get("images", [])
        materials = data.get("materials", [])
        meshes = data.get("meshes", [])

        return {
            "can_load": True,
            "dimensions": {"x": span_x, "y": span_y, "z": span_z},
            "center": center,
            "has_animations": len(animations) > 0,
            "animation_count": len(animations),
            "animation_names": animations,
            "has_skeleton": len(skins) > 0,
            "skin_count": len(skins),
            "has_textures": len(textures) > 0,
            "texture_count": len(textures),
            "has_materials": len(materials) > 0,
            "material_count": len(materials),
            "mesh_count": len(meshes),
        }
    except Exception as e:
        return {
            "can_load": False,
            "error": str(e),
        }


def scan_inventory() -> Dict[str, Any]:
    """Scan and index all local assets."""
    search_dirs = [MODELS_DIR, GLASSES_DIR, ASSETS_DIR, PUBLIC_DIR]
    seen_paths = set()
    assets: List[Dict[str, Any]] = []

    ext_filters = {".glb", ".gltf", ".png", ".jpg", ".jpeg", ".webp", ".gif"}

    for base_dir in search_dirs:
        if not base_dir.exists():
            continue
        for root, _, files in os.walk(base_dir):
            for file in files:
                p = Path(root) / file
                ext = p.suffix.lower()
                if ext not in ext_filters:
                    continue

                rel_proj = p.relative_to(PROJECT_ROOT).as_posix()
                if rel_proj in seen_paths:
                    continue
                seen_paths.add(rel_proj)

                size_bytes = p.stat().st_size
                asset_item: Dict[str, Any] = {
                    "filename": p.name,
                    "relative_path": rel_proj,
                    "extension": ext,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                }

                if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
                    asset_item["type"] = "2D_IMAGE"
                    asset_item.update(inspect_image(p))
                elif ext in {".glb", ".gltf"}:
                    asset_item["type"] = "3D_MODEL"
                    asset_item.update(inspect_glb_or_gltf(p))

                assets.append(asset_item)

    # Sort alphabetically by filename
    assets.sort(key=lambda x: x["filename"].lower())

    summary = {
        "total_assets": len(assets),
        "total_3d_models": sum(1 for a in assets if a.get("type") == "3D_MODEL"),
        "total_2d_images": sum(1 for a in assets if a.get("type") == "2D_IMAGE"),
        "total_size_mb": round(sum(a["size_bytes"] for a in assets) / (1024 * 1024), 2),
        "assets": assets,
    }

    return summary


def main():
    print("Scanning Smart Vision AI asset inventory across all project directories...")
    summary = scan_inventory()
    print(f"Discovered {summary['total_assets']} total assets:")
    print(f"  - 3D Models: {summary['total_3d_models']}")
    print(f"  - 2D Images: {summary['total_2d_images']}")
    print(f"  - Total Size: {summary['total_size_mb']} MB")

    OUTPUT_JSON_ROOT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON_ROOT, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"Wrote root inventory to: {OUTPUT_JSON_ROOT}")

    OUTPUT_JSON_FRONTEND.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON_FRONTEND, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print(f"Wrote frontend inventory to: {OUTPUT_JSON_FRONTEND}")


if __name__ == "__main__":
    main()
