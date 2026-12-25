"""
Canonical model provisioning and verification script for Smart Vision Agent.
Reads model definitions from models/manifest.json (single source of truth).
Models and binaries are excluded from Git commits via .gitignore.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"


def load_manifest() -> Dict[str, Any]:
    """Load the canonical local model manifest."""
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Canonical manifest not found: {MANIFEST_PATH}")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


def resolve_existing_model_path(model_spec: Dict[str, Any]) -> Path | None:
    """Return existing local path for a manifest entry (canonical or legacy root)."""
    candidates = [PROJECT_ROOT / model_spec["local_path"]]
    legacy = model_spec.get("legacy_root_path")
    if legacy:
        candidates.append(PROJECT_ROOT / legacy)
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def download_file(url: str, dest_path: Path) -> None:
    """Download a file atomically with progress reporting."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")

    print(f"Downloading {dest_path.name} from {url}...")

    def reporthook(count: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            percent = int(count * block_size * 100 / total_size)
            downloaded_mb = (count * block_size) / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            sys.stdout.write(
                f"\r  Progress: {percent}% [{downloaded_mb:.1f} MB / {total_mb:.1f} MB]"
            )
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=reporthook)
        print()
        tmp_path.replace(dest_path)
        print(f"Successfully saved to {dest_path}")
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Download failed for {url}: {e}") from e


def verify_local_assets(manifest: Dict[str, Any]) -> int:
    """Verify presence of required models, local MediaPipe WASM files, and optional GLBs."""
    missing_required: List[str] = []

    print("=== Required ML Models ===")
    for key, spec in manifest["models"].items():
        found = resolve_existing_model_path(spec)
        if found:
            size_mb = found.stat().st_size / (1024 * 1024)
            print(f"  [OK] {key}: {found.relative_to(PROJECT_ROOT)} ({size_mb:.2f} MB)")
        else:
            print(f"  [MISSING] {key}: expected at {spec['local_path']}")
            missing_required.append(key)

    wasm_spec = manifest["mediapipe_wasm"]
    wasm_dir = PROJECT_ROOT / wasm_spec["local_package_dir"]
    print("\n=== Local MediaPipe WASM Runtime ===")
    for fname in wasm_spec["required_files"]:
        fpath = wasm_dir / fname
        if fpath.is_file() and fpath.stat().st_size > 0:
            print(f"  [OK] {fname}")
        else:
            print(f"  [MISSING] {fpath.relative_to(PROJECT_ROOT)}")
            missing_required.append(f"wasm:{fname}")

    glb_spec = manifest.get("optional_3d_assets", {})
    expected_glbs = glb_spec.get("expected_filenames", [])
    glb_dir = PROJECT_ROOT / glb_spec.get("local_dir", "models")
    present_glbs = [name for name in expected_glbs if (glb_dir / name).is_file()]
    print(f"\n=== Optional 3D GLB Assets ({len(present_glbs)}/{len(expected_glbs)} present) ===")

    suite_spec = manifest.get("ultralytics_suite", {})
    suite_tasks = suite_spec.get("tasks", {})
    if suite_tasks:
        print(f"\n=== Structured Ultralytics Suite ({suite_spec.get('release_tag', 'custom')}) ===")
        for task, spec in suite_tasks.items():
            path = PROJECT_ROOT / spec["local_path"]
            if path.is_file() and path.stat().st_size > 0:
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  [OK] {task}: {spec['local_path']} ({size_mb:.2f} MB)")
            else:
                print(f"  [OPTIONAL MISSING] {task}: {spec['local_path']}")

    mp_spec = manifest.get("mediapipe_suite", {})
    mp_tasks = mp_spec.get("tasks", {})
    if mp_tasks:
        print(f"\n=== Structured MediaPipe Suite (v{mp_spec.get('package_version', 'custom')}) ===")
        for task, spec in mp_tasks.items():
            path = PROJECT_ROOT / spec["local_path"]
            if path.is_file() and path.stat().st_size > 0:
                size_kb = path.stat().st_size / 1024
                print(f"  [OK] {task}: {spec['local_path']} ({size_kb:.1f} KB)")
            else:
                print(f"  [OPTIONAL MISSING] {task}: {spec['local_path']}")

    if missing_required:
        print(f"\nVerification incomplete. Missing required assets: {', '.join(missing_required)}")
        return 1
    print("\nAll required local ML models and WASM assets verified.")
    return 0


def main() -> int:
    manifest = load_manifest()
    model_keys = list(manifest["models"].keys())

    parser = argparse.ArgumentParser(
        description="Provision and verify local model weights from models/manifest.json."
    )
    parser.add_argument(
        "--model",
        choices=model_keys + ["all"],
        default="all",
        help="Specify which model to download (default: all)",
    )
    parser.add_argument(
        "--suite",
        choices=["core", "ultralytics", "mediapipe"],
        default="core",
        help="Provision 'core' required models (default), 'ultralytics' YOLO26 suite, or 'mediapipe' suite.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify local models and WASM files without downloading anything.",
    )
    args = parser.parse_args()

    if args.verify:
        return verify_local_assets(manifest)

    if args.suite == "ultralytics":
        suite_tasks = manifest.get("ultralytics_suite", {}).get("tasks", {})
        for task, spec in suite_tasks.items():
            dest = PROJECT_ROOT / spec["local_path"]
            if dest.is_file() and dest.stat().st_size > 0:
                print(f"Ultralytics '{task}' weight already exists at {dest}. Skipping.")
                continue
            print(f"Fetching ultralytics/{task}: {spec['description']} (Licence: {spec['license']})")
            download_file(spec["url"], dest)
        return 0

    if args.suite == "mediapipe":
        mp_tasks = manifest.get("mediapipe_suite", {}).get("tasks", {})
        for task, spec in mp_tasks.items():
            dest = PROJECT_ROOT / spec["local_path"]
            if dest.is_file() and dest.stat().st_size > 0:
                print(f"MediaPipe '{task}' weight already exists at {dest}. Skipping.")
                continue
            print(f"Fetching mediapipe/{task}: {spec['description']} (Licence: {spec['license']})")
            download_file(spec["url"], dest)
        return 0

    targets = model_keys if args.model == "all" else [args.model]
    for key in targets:
        spec = manifest["models"][key]
        existing = resolve_existing_model_path(spec)
        if existing is not None:
            print(f"Model {spec['filename']} already exists at {existing}. Skipping.")
            continue

        dest = PROJECT_ROOT / spec["local_path"]
        print(f"Fetching {key} ({spec['description']}, Licence: {spec['license']})")
        download_file(spec["url"], dest)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
