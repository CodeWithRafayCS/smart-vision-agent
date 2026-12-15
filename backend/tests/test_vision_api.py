"""Unit tests for Object Detection and Visual Understanding API endpoints."""

import base64
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def create_dummy_base64_image(w=200, h=200, color=(100, 150, 200)) -> str:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def test_detect_objects_endpoint():
    img_b64 = create_dummy_base64_image()
    res = client.post("/detect/objects", json={"image": img_b64, "confidence_threshold": 0.25})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "detections" in data
    assert "latency_ms" in data


def test_describe_visual_endpoint():
    img_b64 = create_dummy_base64_image()
    res = client.post(
        "/vision/describe",
        json={"image": img_b64, "prompt": "What am I holding?"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "answer" in data
    assert len(data["answer"]) > 10


def test_describe_visual_color_and_count_reasoning():
    from backend.app.vision.understanding.visual_ai import VisualUnderstandingService

    # Blue test image with synthetic bottle detection
    blue_img = np.full((200, 200, 3), (220, 40, 20), dtype=np.uint8)  # BGR -> blue
    dets = [
        {
            "label": "bottle",
            "confidence": 0.88,
            "box": {
                "x1": 0.25,
                "y1": 0.2,
                "x2": 0.75,
                "y2": 0.8,
                "pixel_x1": 50,
                "pixel_y1": 40,
                "pixel_x2": 150,
                "pixel_y2": 160,
            },
        }
    ]
    res_color = VisualUnderstandingService._generate_local_explanation(dets, "What color is this?", blue_img)
    assert "blue" in res_color["answer"].lower()
    assert "bottle" in res_color["answer"].lower()

    res_count = VisualUnderstandingService._generate_local_explanation(dets, "How many objects do you see?", blue_img)
    assert "1" in res_count["answer"]
    assert "bottle" in res_count["answer"].lower()


def test_detect_objects_rejects_empty_payload():
    res = client.post("/detect/objects", json={"image": "   ", "confidence_threshold": 0.35})
    assert res.status_code == 400
