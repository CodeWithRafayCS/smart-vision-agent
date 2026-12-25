"""Phase 13 tests for Document Intelligence: layout grouping, reading order, classification, field extraction, and JARVIS Q&A."""

from __future__ import annotations

import base64
import io
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app.main import app
from backend.app.vision.object_detection.memory import visual_memory_manager
from backend.app.vision.understanding import ocr as ocr_mod
from backend.app.vision.understanding.document_intelligence import (
    analyze_document,
    answer_document_question,
    classify_document,
    extract_key_information,
    group_words_to_lines_and_paragraphs,
)


def _word(text: str, x1: float, y1: float, x2: float, y2: float, conf: float | None = None) -> dict:
    return {
        "text": text,
        "confidence": conf,
        "box": {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "pixel_x1": int(x1 * 640),
            "pixel_y1": int(y1 * 480),
            "pixel_x2": int(x2 * 640),
            "pixel_y2": int(y2 * 480),
        },
    }


def _make_b64_png() -> str:
    img = Image.new("RGB", (320, 180), color=(245, 245, 245))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_word_to_line_paragraph_grouping_and_reading_order():
    # Intentionally scrambled order across two paragraphs separated by a large vertical gap
    blocks = [
        _word("world", 0.25, 0.42, 0.38, 0.47),
        _word("HEADER", 0.10, 0.10, 0.30, 0.18),
        _word("Hello", 0.10, 0.42, 0.23, 0.47),
        _word("LINE", 0.32, 0.10, 0.46, 0.18),
        _word("Next", 0.10, 0.50, 0.20, 0.55),
        _word("row", 0.22, 0.50, 0.30, 0.55),
    ]
    res = group_words_to_lines_and_paragraphs(blocks)
    assert [ln["text"] for ln in res["lines"]] == ["HEADER LINE", "Hello world", "Next row"]
    assert len(res["paragraphs"]) == 2
    assert res["paragraphs"][0]["text"] == "HEADER LINE"
    assert res["paragraphs"][1]["text"] == "Hello world Next row"


def test_rotated_layout_warning_flagged_conservatively():
    blocks = [
        _word("VERTICAL", 0.10, 0.10, 0.14, 0.40),
        _word("TEXT", 0.20, 0.10, 0.24, 0.40),
        _word("BLOCK", 0.30, 0.10, 0.34, 0.40),
    ]
    res = group_words_to_lines_and_paragraphs(blocks)
    assert any("rotated" in w.lower() or "vertical" in w.lower() for w in res["layout_warnings"])


def test_document_classification_and_unknown_cases():
    receipt_lines = [{"text": "STORE RECEIPT", "height": 0.06}, {"text": "Subtotal: $20.00", "height": 0.04}, {"text": "Total: $22.50", "height": 0.04}]
    receipt_text = "STORE RECEIPT\nSubtotal: $20.00\nTax: $2.50\nTotal: $22.50"
    r_info = extract_key_information(receipt_lines, receipt_text)
    r_cls = classify_document(receipt_text, receipt_lines, r_info)
    assert r_cls["type"] == "receipt"
    assert r_cls["confidence"] in {"moderate", "high"}
    assert r_info["total_amount"] == "$22.50"

    form_lines = [{"text": "Applicant: Jane Doe", "height": 0.04}, {"text": "Email: jane@example.com", "height": 0.04}, {"text": "Signature: ______", "height": 0.04}]
    form_text = "\n".join(l["text"] for l in form_lines)
    f_info = extract_key_information(form_lines, form_text)
    f_cls = classify_document(form_text, form_lines, f_info)
    assert f_cls["type"] == "form"
    assert f_info["emails"] == ["jane@example.com"]
    assert len(f_info["key_values"]) >= 2

    notice_lines = [{"text": "WARNING NO ENTRY", "height": 0.08}, {"text": "AUTHORIZED STAFF ONLY", "height": 0.05}]
    notice_text = "\n".join(l["text"] for l in notice_lines)
    n_cls = classify_document(notice_text, notice_lines, extract_key_information(notice_lines, notice_text))
    assert n_cls["type"] == "notice_sign"

    prose_lines = [
        {"text": "This handbook explains the architecture and setup steps.", "height": 0.04},
        {"text": "It also covers local testing and verification procedures.", "height": 0.04},
        {"text": "Read every section before deploying changes to production.", "height": 0.04},
    ]
    prose_text = "\n".join(l["text"] for l in prose_lines)
    g_cls = classify_document(prose_text, prose_lines, extract_key_information(prose_lines, prose_text))
    assert g_cls["type"] == "general_document"

    unknown_cls = classify_document("Hi", [{"text": "Hi", "height": 0.04}], extract_key_information([{"text": "Hi", "height": 0.04}], "Hi"))
    assert unknown_cls["type"] == "unknown"
    assert unknown_cls["confidence"] == "insufficient"


def test_key_info_extraction_and_empty_partial_handling():
    lines = [
        {"text": "INVOICE #42", "height": 0.07},
        {"text": "Date: 2026-12-23", "height": 0.04},
        {"text": "Support: billing@example.org", "height": 0.04},
        {"text": "Phone: +1 555-234-5678", "height": 0.04},
        {"text": "Total Due: $149.99", "height": 0.04},
    ]
    raw = "\n".join(l["text"] for l in lines)
    info = extract_key_information(lines, raw)
    assert "INVOICE #42" in info["headings"]
    assert "2026-12-23" in info["dates"]
    assert info["total_amount"] == "$149.99"
    assert "billing@example.org" in info["emails"]
    assert any("555-234-5678" in p for p in info["phones"])
    assert any(kv["label"] == "Date" and kv["value"] == "2026-12-23" for kv in info["key_values"])

    empty_doc = analyze_document({"status": "empty", "text": "", "quality_warnings": ["Frame lighting is very dark."]})
    assert empty_doc["classification"]["type"] == "unknown"
    assert empty_doc["key_info"]["dates"] == []
    assert empty_doc["key_info"]["total_amount"] is None
    assert "dark" in " ".join(empty_doc["unreadable_notes"]).lower()

    partial_doc = analyze_document({"status": "ok", "text": "OK", "lines": ["OK"], "blocks": [], "average_confidence": 0.42})
    assert any("low" in n.lower() for n in partial_doc["unreadable_notes"])
    assert any("short" in n.lower() for n in partial_doc["unreadable_notes"])


def test_ocr_endpoint_document_payload_and_jarvis_document_questions(monkeypatch: pytest.MonkeyPatch):
    ocr_svc = ocr_mod.LocalOCRService.get_instance()
    monkeypatch.setattr(
        ocr_svc,
        "extract_text_bgr",
        lambda _img, language=None: {
            "status": "ok",
            "available": True,
            "engine": "tesseract",
            "language": "en-US",
            "text": "STORE RECEIPT\nDate: 12/23/2026\nSubtotal: $40.00\nTotal: $44.00",
            "lines": ["STORE RECEIPT", "Date: 12/23/2026", "Subtotal: $40.00", "Total: $44.00"],
            "blocks": [
                _word("STORE", 0.1, 0.1, 0.25, 0.17, 0.95),
                _word("RECEIPT", 0.27, 0.1, 0.46, 0.17, 0.94),
                _word("Date:", 0.1, 0.25, 0.22, 0.30, 0.92),
                _word("12/23/2026", 0.24, 0.25, 0.45, 0.30, 0.91),
                _word("Subtotal:", 0.1, 0.35, 0.28, 0.40, 0.93),
                _word("$40.00", 0.30, 0.35, 0.44, 0.40, 0.95),
                _word("Total:", 0.1, 0.45, 0.22, 0.50, 0.96),
                _word("$44.00", 0.24, 0.45, 0.38, 0.50, 0.97),
            ],
            "confidence_supported": True,
            "average_confidence": 0.94,
            "quality_warnings": [],
        },
    )

    client = TestClient(app)
    sid = "doc-s1"
    r_ocr = client.post("/vision/ocr", json={"image": _make_b64_png(), "language": "en-US", "session_id": sid})
    assert r_ocr.status_code == 200
    body = r_ocr.json()
    assert body["document"]["classification"]["type"] == "receipt"
    assert body["document"]["key_info"]["total_amount"] == "$44.00"
    assert "12/23/2026" in body["document"]["key_info"]["dates"]

    # JARVIS document questions reuse fresh session snapshot cleanly
    q_say = client.post("/agent/command", json={"text": "What does this document say?", "session_id": sid})
    assert q_say.json()["action"]["tool"] == "answer_document_intelligence"
    assert "store receipt" in q_say.json()["speech"].lower()

    q_sum = client.post("/agent/command", json={"text": "Summarize this page.", "session_id": sid})
    assert "receipt" in q_sum.json()["speech"].lower()
    assert "$44.00" in q_sum.json()["speech"]

    q_about = client.post("/agent/command", json={"text": "What is the document about?", "session_id": sid})
    assert "receipt" in q_about.json()["speech"].lower()

    q_dates = client.post("/agent/command", json={"text": "What dates are mentioned?", "session_id": sid})
    assert "12/23/2026" in q_dates.json()["speech"]

    q_total = client.post("/agent/command", json={"text": "What is the total amount shown?", "session_id": sid})
    assert "$44.00" in q_total.json()["speech"]

    q_missing = client.post("/agent/command", json={"text": "What information is missing or unreadable?", "session_id": sid})
    assert q_missing.json()["action"]["tool"] == "answer_document_intelligence"

    # Session isolation & stale snapshot handling
    q_other = client.post("/agent/command", json={"text": "What dates are mentioned?", "session_id": "doc-s2"})
    assert q_other.json()["action"]["parameters"]["needs_live_frame"] is True
    assert visual_memory_manager.get_document_snapshot("doc-s2") is None

    stale = answer_document_question("Summarize this page.", None)
    assert stale["needs_live_frame"] is True
