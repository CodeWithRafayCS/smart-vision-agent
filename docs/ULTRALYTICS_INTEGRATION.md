# Ultralytics Integration Guide

Smart Vision Agent integrates the official [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) framework in a clean, structured, **local-first** layout with zero automatic runtime downloads.

> **Version note:** The latest released model family in Ultralytics is **YOLO26** (`v8.4.0` assets). YOLO27 is listed as *Coming Soon* in the upstream README and is not yet released.

## 1. How Ultralytics Is Structured Internally

| Module | Responsibility |
| --- | --- |
| `ultralytics/models/` | High-level entrypoints: `YOLO`, `YOLOWorld`, `YOLOE`, `RTDETR`, `SAM`, `FastSAM`, `NAS` |
| `ultralytics/engine/` | Unified execution pipeline: `Predictor`, `Trainer`, `Validator`, `Exporter`, `Results` |
| `ultralytics/cfg/models/` | YAML model definitions (`v8`, `11`, `12`, `26`, `rt-detr`, etc.) |
| `ultralytics/trackers/` | Built-in multi-object trackers (`ultralytics-tracker`, `botsort`, `bytetrack`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`) |
| `ultralytics/solutions/` | Prebuilt CV workflows (object counting, heatmaps, security alarms, distance calculation, etc.) |
| `ultralytics/utils/` | Asset downloading, plotting, metrics, NMS, and settings |

All YOLO tasks return a unified `Results` object (`boxes`, `masks`, `keypoints`, `probs`, `obb`, `names`).

## 2. Structured Project Layout

All third-party reference code and downloaded `.pt` weights are **gitignored** so GitHub stays clean:

```text
smart-vision-agent/
├── vendor/
│   └── ultralytics/                 # Shallow clone of upstream repo (gitignored reference)
├── models/
│   ├── manifest.json                # Single source of truth (tracked)
│   └── ultralytics/                 # Structured local task weights (gitignored)
│       ├── detect/yolo26n.pt        # COCO-80 object detection (5.54 MB)
│       ├── segment/yolo26n-seg.pt   # COCO-80 instance segmentation (6.72 MB)
│       ├── pose/yolo26n-pose.pt     # COCO-17 body keypoints (7.88 MB)
│       └── classify/yolo26n-cls.pt  # ImageNet-1000 classification (5.79 MB)
└── backend/app/vision/
    ├── object_detection/
    │   └── detector.py              # Existing detector (now also searches models/ultralytics/detect/)
    └── ultralytics_hub/
        ├── __init__.py
        ├── registry.py              # Local task folder resolver & metadata (no auto-downloads)
        └── multi_task.py            # Lazy, thread-safe runner for segment / pose / classify
```

## 3. Provisioning & Switching Models

Provision or verify all structured YOLO26 task weights:

```bash
python scripts/download_models.py --suite ultralytics
python scripts/download_models.py --verify
```

Switch the primary object detector between legacy `yolov8n.pt` and newer `yolo26n.pt` via `.env`:

```env
YOLO_MODEL_PATH=models/ultralytics/detect/yolo26n.pt
```

Restart FastAPI after changing `.env`. Existing `yolov8n.pt` remains supported and untouched.

## 4. API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/vision/ultralytics/status` | Installed Ultralytics version, per-task readiness, sizes, and available tracker configs |
| `POST` | `/detect/objects` | Primary object detection + temporal tracking (existing contract preserved) |
| `POST` | `/vision/ultralytics/segment` | Instance segmentation (`boxes` + simplified normalized mask polygons) |
| `POST` | `/vision/ultralytics/pose` | Body pose estimation (`boxes` + 17 named COCO keypoints) |
| `POST` | `/vision/ultralytics/classify` | Top-K ImageNet-1000 image classification |

Every endpoint validates payload size (`HTTP 413`), decodes safely (`HTTP 400`), and returns structured `HTTP 503` (`model_unavailable`) if a local weight is missing instead of attempting to download from the internet at runtime.
