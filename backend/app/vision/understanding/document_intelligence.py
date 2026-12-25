"""
Local Document Intelligence built strictly on top of existing OCR output.
Performs geometric line/paragraph grouping, reading-order reconstruction,
lightweight document classification, key-field extraction, grounded
summarization, and session-scoped Q&A without extra models, cloud APIs,
or persistent storage/logging of document contents or personal data.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_DATE_PATTERNS = (
    re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"),
    re.compile(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"\s+\d{4}\b",
        re.IGNORECASE,
    ),
)

_AMOUNT_RE = re.compile(
    r"(?:(?:USD|EUR|GBP|PKR|CAD|AUD)\s*|\$|€|£)\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\b\d{1,3}(?:,\d{3})*\.\d{2}\b",
    re.IGNORECASE,
)

_TOTAL_LINE_RE = re.compile(
    r"\b(?:grand\s+total|total\s+due|amount\s+due|balance\s+due|net\s+total|total)\b",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w)")
_KV_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /#_-]{1,30}):\s+(.+)$")

_NOTICE_KEYWORDS = (
    "warning",
    "caution",
    "danger",
    "notice",
    "attention",
    "no entry",
    "do not",
    "authorized",
    "exit",
    "open",
    "closed",
    "hours",
    "keep out",
    "restricted",
)

_RECEIPT_KEYWORDS = (
    "receipt",
    "invoice",
    "subtotal",
    "sub total",
    "tax",
    "vat",
    "change due",
    "cash",
    "card",
    "thank you for shopping",
    "qty",
    "total",
    "paid",
)

_FORM_KEYWORDS = (
    "signature",
    "applicant",
    "full name",
    "first name",
    "last name",
    "date of birth",
    "dob",
    "address",
    "phone",
    "email",
    "department",
    "account",
    "id number",
    "registration",
    "please fill",
)


def _normalize_spacing(text: str) -> str:
    return " ".join((text or "").split()).strip()


def _union_box(boxes: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "x1": round(min(float(b["x1"]) for b in boxes), 4),
        "y1": round(min(float(b["y1"]) for b in boxes), 4),
        "x2": round(max(float(b["x2"]) for b in boxes), 4),
        "y2": round(max(float(b["y2"]) for b in boxes), 4),
        "pixel_x1": int(min(int(b.get("pixel_x1", 0)) for b in boxes)),
        "pixel_y1": int(min(int(b.get("pixel_y1", 0)) for b in boxes)),
        "pixel_x2": int(max(int(b.get("pixel_x2", 0)) for b in boxes)),
        "pixel_y2": int(max(int(b.get("pixel_y2", 0)) for b in boxes)),
    }


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        key = item.strip()
        if not key or key.lower() in seen:
            continue
        seen.add(key.lower())
        out.append(key)
    return out


def group_words_to_lines_and_paragraphs(
    blocks: List[Dict[str, Any]],
    fallback_lines: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Group OCR word blocks into reading-order lines and paragraphs using bounding-box geometry."""
    valid_words: List[Dict[str, Any]] = []
    vertical_count = 0

    for blk in blocks or []:
        txt = _normalize_spacing(str(blk.get("text") or ""))
        box = blk.get("box")
        if not txt or not isinstance(box, dict) or not all(k in box for k in ("x1", "y1", "x2", "y2")):
            continue
        w = max(1e-4, float(box["x2"]) - float(box["x1"]))
        h = max(1e-4, float(box["y2"]) - float(box["y1"]))
        cy = (float(box["y1"]) + float(box["y2"])) / 2.0
        if len(txt) >= 3 and h > w * 1.9:
            vertical_count += 1
        valid_words.append(
            {
                "text": txt,
                "box": box,
                "x1": float(box["x1"]),
                "x2": float(box["x2"]),
                "y1": float(box["y1"]),
                "y2": float(box["y2"]),
                "cy": cy,
                "h": h,
                "confidence": blk.get("confidence"),
            }
        )

    warnings: List[str] = []
    if not valid_words:
        clean_lines = [_normalize_spacing(l) for l in (fallback_lines or []) if _normalize_spacing(l)]
        if not clean_lines:
            return {"lines": [], "paragraphs": [], "layout_warnings": []}
        line_objs = [{"text": txt, "box": None, "height": 0.0, "word_count": len(txt.split())} for txt in clean_lines]
        return {
            "lines": line_objs,
            "paragraphs": [{"text": "\n".join(clean_lines), "lines": clean_lines, "box": None}],
            "layout_warnings": [],
        }

    # Check if text orientation appears heavily rotated/vertical
    if len(valid_words) >= 3 and (vertical_count / len(valid_words)) >= 0.45:
        warnings.append("Text orientation appears rotated or vertical; reading order may be approximate.")

    # Sort top-to-bottom by vertical center, then left-to-right
    valid_words.sort(key=lambda item: (item["cy"], item["x1"]))

    median_h = sorted(w["h"] for w in valid_words)[len(valid_words) // 2]
    row_tol = max(0.015, median_h * 0.6)

    grouped_rows: List[List[Dict[str, Any]]] = []
    for word in valid_words:
        placed = False
        for row in grouped_rows:
            row_cy = sum(w["cy"] for w in row) / len(row)
            if abs(word["cy"] - row_cy) <= row_tol:
                row.append(word)
                placed = True
                break
        if not placed:
            grouped_rows.append([word])

    # Sort each line left-to-right and rows top-to-bottom
    lines_out: List[Dict[str, Any]] = []
    for row in grouped_rows:
        row.sort(key=lambda w: w["x1"])
        line_text = _normalize_spacing(" ".join(w["text"] for w in row))
        line_box = _union_box([w["box"] for w in row])
        avg_h = sum(w["h"] for w in row) / len(row)
        lines_out.append(
            {
                "text": line_text,
                "box": line_box,
                "height": round(avg_h, 4),
                "word_count": len(row),
            }
        )
    lines_out.sort(key=lambda ln: (ln["box"]["y1"], ln["box"]["x1"]) if ln["box"] else (0.0, 0.0))

    # Group adjacent lines into paragraphs based on vertical line-gap ratio
    paragraphs_out: List[Dict[str, Any]] = []
    cur_para: List[Dict[str, Any]] = []
    for ln in lines_out:
        if not cur_para:
            cur_para = [ln]
            continue
        prev = cur_para[-1]
        if prev["box"] and ln["box"]:
            gap = ln["box"]["y1"] - prev["box"]["y2"]
            ref_h = max(0.015, max(prev["height"], ln["height"]))
            if gap > ref_h * 0.9:
                paragraphs_out.append(
                    {
                        "text": " ".join(p["text"] for p in cur_para),
                        "lines": [p["text"] for p in cur_para],
                        "box": _union_box([p["box"] for p in cur_para if p["box"]]),
                    }
                )
                cur_para = [ln]
                continue
        cur_para.append(ln)

    if cur_para:
        paragraphs_out.append(
            {
                "text": " ".join(p["text"] for p in cur_para),
                "lines": [p["text"] for p in cur_para],
                "box": _union_box([p["box"] for p in cur_para if p["box"]]) if any(p["box"] for p in cur_para) else None,
            }
        )

    return {
        "lines": lines_out,
        "paragraphs": paragraphs_out,
        "layout_warnings": warnings,
    }


def extract_key_information(
    lines: List[Dict[str, Any]],
    raw_text: str,
) -> Dict[str, Any]:
    """Extract headings, dates, amounts, email/phone patterns, and label/value pairs without guessing."""
    line_texts = [ln["text"] for ln in lines if ln.get("text")]
    heights = [float(ln.get("height", 0.0)) for ln in lines if float(ln.get("height", 0.0)) > 0]
    median_h = sorted(heights)[len(heights) // 2] if heights else 0.0

    headings: List[str] = []
    for idx, ln in enumerate(lines[:6]):
        txt = ln.get("text", "").strip()
        if not txt or len(txt) > 80:
            continue
        is_taller = median_h > 0 and float(ln.get("height", 0.0)) >= median_h * 1.25
        is_upper_short = txt.isupper() and len(txt.split()) <= 8 and any(ch.isalpha() for ch in txt)
        if is_taller or (idx == 0 and is_upper_short):
            headings.append(txt)

    dates: List[str] = []
    for pat in _DATE_PATTERNS:
        dates.extend(m.group(0).strip() for m in pat.finditer(raw_text))

    amounts: List[str] = []
    for m in _AMOUNT_RE.finditer(raw_text):
        amounts.append(m.group(0).strip())

    total_amount: Optional[str] = None
    for txt in line_texts:
        if _TOTAL_LINE_RE.search(txt) and "subtotal" not in txt.lower() and "sub total" not in txt.lower():
            hits = [m.group(0).strip() for m in _AMOUNT_RE.finditer(txt)]
            if hits:
                total_amount = hits[-1]
    if total_amount is None:
        # Check grand/total fallback lines including subtotal-free order
        for txt in line_texts:
            if _TOTAL_LINE_RE.search(txt):
                hits = [m.group(0).strip() for m in _AMOUNT_RE.finditer(txt)]
                if hits:
                    total_amount = hits[-1]

    emails = [m.group(0).strip() for m in _EMAIL_RE.finditer(raw_text)]
    phones = [m.group(0).strip() for m in _PHONE_RE.finditer(raw_text)]

    key_values: List[Dict[str, str]] = []
    for txt in line_texts:
        m = _KV_LINE_RE.match(txt)
        if m:
            label = m.group(1).strip()
            val = m.group(2).strip()
            if label and val and not label.lower().startswith("http"):
                key_values.append({"label": label, "value": val})

    return {
        "headings": _dedupe_preserve_order(headings)[:5],
        "dates": _dedupe_preserve_order(dates)[:8],
        "amounts": _dedupe_preserve_order(amounts)[:10],
        "total_amount": total_amount,
        "emails": _dedupe_preserve_order(emails)[:5],
        "phones": _dedupe_preserve_order(phones)[:5],
        "key_values": key_values[:12],
    }


def classify_document(
    raw_text: str,
    lines: List[Dict[str, Any]],
    key_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Classify document type conservatively using transparent local keyword and structure cues."""
    lower = (raw_text or "").lower()
    word_count = len((raw_text or "").split())

    if word_count == 0:
        return {
            "type": "unknown",
            "display_name": "Unknown Document",
            "confidence": "insufficient",
            "indicators": [],
        }

    receipt_hits: List[str] = []
    for kw in _RECEIPT_KEYWORDS:
        if kw in lower:
            receipt_hits.append(f"keyword:{kw}")
    if key_info.get("total_amount"):
        receipt_hits.append("total_amount_present")
    if len(key_info.get("amounts") or []) >= 2:
        receipt_hits.append("multiple_amounts")

    form_hits: List[str] = []
    for kw in _FORM_KEYWORDS:
        if kw in lower:
            form_hits.append(f"keyword:{kw}")
    if len(key_info.get("key_values") or []) >= 2:
        form_hits.append("multiple_label_value_pairs")

    notice_hits: List[str] = []
    for kw in _NOTICE_KEYWORDS:
        if kw in lower:
            notice_hits.append(f"keyword:{kw}")
    if word_count <= 20 and len(lines) <= 4 and any(ln.get("text", "").isupper() for ln in lines):
        notice_hits.append("short_uppercase_banner")

    scores: List[Tuple[int, str, str, List[str]]] = [
        (len(receipt_hits), "receipt", "Receipt / Invoice", receipt_hits),
        (len(form_hits), "form", "Form", form_hits),
        (len(notice_hits), "notice_sign", "Notice / Sign", notice_hits),
    ]
    scores.sort(key=lambda x: x[0], reverse=True)
    top_score, top_type, top_name, top_hits = scores[0]

    # Require at least 2 independent cues for specialized classes to avoid false positives
    if top_score >= 2:
        conf = "high" if top_score >= 4 else "moderate"
        return {
            "type": top_type,
            "display_name": top_name,
            "confidence": conf,
            "indicators": top_hits[:5],
        }

    if word_count >= 12 or len(lines) >= 3:
        indicators = ["multi_line_prose"] if len(lines) >= 3 else ["sufficient_word_count"]
        return {
            "type": "general_document",
            "display_name": "General Printed Document",
            "confidence": "moderate" if word_count >= 25 else "low",
            "indicators": indicators,
        }

    return {
        "type": "unknown",
        "display_name": "Unknown / Short Text",
        "confidence": "insufficient",
        "indicators": ["insufficient_structural_cues"],
    }


def analyze_document(ocr_result: Dict[str, Any]) -> Dict[str, Any]:
    """Build structured Document Intelligence payload from an existing LocalOCRService result."""
    status = ocr_result.get("status", "empty")
    raw_text = str(ocr_result.get("text") or "")
    quality_warnings = list(ocr_result.get("quality_warnings") or [])

    if status != "ok" or not raw_text.strip():
        missing_notes = list(quality_warnings)
        if status in {"unavailable", "timeout", "error", "unsupported_language"}:
            missing_notes.append(ocr_result.get("error") or f"OCR status: {status}.")
        elif not missing_notes:
            missing_notes.append("No readable text was detected in the frame.")
        return {
            "status": status,
            "raw_text": raw_text,
            "normalized_text": "",
            "lines": [],
            "paragraphs": [],
            "classification": {
                "type": "unknown",
                "display_name": "Unknown Document",
                "confidence": "insufficient",
                "indicators": [],
            },
            "key_info": {
                "headings": [],
                "dates": [],
                "amounts": [],
                "total_amount": None,
                "emails": [],
                "phones": [],
                "key_values": [],
            },
            "summary": "No readable document text could be summarized from this frame.",
            "facts_note": "No text extracted; classification and key fields remain empty.",
            "unreadable_notes": missing_notes,
            "interpretation_is_inferred": True,
        }

    grouped = group_words_to_lines_and_paragraphs(
        blocks=ocr_result.get("blocks") or [],
        fallback_lines=ocr_result.get("lines") or [],
    )
    lines = grouped["lines"]
    paragraphs = grouped["paragraphs"]
    normalized_text = "\n\n".join(p["text"] for p in paragraphs) if paragraphs else _normalize_spacing(raw_text)

    key_info = extract_key_information(lines, raw_text)
    classification = classify_document(raw_text, lines, key_info)

    unreadable_notes: List[str] = list(quality_warnings) + list(grouped["layout_warnings"])
    avg_conf = ocr_result.get("average_confidence")
    if isinstance(avg_conf, (int, float)) and avg_conf < 0.60:
        unreadable_notes.append("OCR word confidence is low; extracted values may be partial or inaccurate.")
    if len(raw_text.split()) <= 3:
        unreadable_notes.append("Only very short text was captured; the document may be cropped or partially visible.")

    # Concise grounded summary distinguishing extracted facts from inferred classification
    parts: List[str] = [f"Appears to be a {classification['display_name']} ({classification['confidence']} heuristic confidence)."]
    if key_info["headings"]:
        parts.append(f"Heading: \"{key_info['headings'][0]}\".")
    elif paragraphs:
        snippet = paragraphs[0]["text"][:140]
        parts.append(f"Opening text: \"{snippet}\".")
    if key_info["total_amount"]:
        parts.append(f"Total detected: {key_info['total_amount']}.")
    if key_info["dates"]:
        parts.append(f"Date(s): {', '.join(key_info['dates'][:3])}.")
    if key_info["key_values"]:
        parts.append(f"{len(key_info['key_values'])} labeled field(s) extracted.")

    return {
        "status": "ok",
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "lines": lines,
        "paragraphs": paragraphs,
        "classification": classification,
        "key_info": key_info,
        "summary": " ".join(parts),
        "facts_note": "Extracted text, dates, amounts, contacts, and form pairs come directly from local OCR; type and summary are local heuristic interpretations.",
        "unreadable_notes": unreadable_notes,
        "interpretation_is_inferred": True,
    }


def answer_document_question(
    question: str,
    doc_snapshot: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Answer contextual questions about the latest fresh session document observation."""
    q_lower = (question or "").strip().lower()
    if any(p in q_lower for p in ("summarize", "summary", "what is the document about", "what is this document about")):
        q_kind = "summary"
    elif any(p in q_lower for p in ("what date", "which date", "dates are mentioned", "dates mentioned")):
        q_kind = "dates"
    elif any(p in q_lower for p in ("total amount", "how much", "what is the total", "amount shown")):
        q_kind = "total_amount"
    elif any(p in q_lower for p in ("missing", "unreadable", "unclear", "low quality")):
        q_kind = "unreadable"
    else:
        q_kind = "read_text"

    if doc_snapshot is None:
        return {
            "speech": "No recent document scan is available in this session. Scanning the camera frame is required.",
            "status": "empty",
            "query_kind": q_kind,
            "needs_live_frame": True,
            "document": None,
        }

    doc = doc_snapshot.get("document") or {}
    status = doc.get("status", "empty")
    if status != "ok":
        notes = " ".join(doc.get("unreadable_notes") or [])
        speech = notes or "No readable document text was extracted from the last scan."
        return {
            "speech": speech,
            "status": "unavailable" if status in {"unavailable", "timeout", "error"} else "empty",
            "query_kind": q_kind,
            "needs_live_frame": False,
            "document": doc,
        }

    key_info = doc.get("key_info") or {}
    cls_info = doc.get("classification") or {}

    if q_kind == "dates":
        dates = key_info.get("dates") or []
        speech = (
            f"Dates found in the document: {', '.join(dates)}."
            if dates
            else "No date patterns were detected in the extracted document text."
        )
        return {"speech": speech, "status": "ok" if dates else "empty", "query_kind": q_kind, "needs_live_frame": False, "document": doc}

    if q_kind == "total_amount":
        total = key_info.get("total_amount")
        amounts = key_info.get("amounts") or []
        if total:
            speech = f"The detected total amount is {total}."
            st = "ok"
        elif amounts:
            speech = f"No explicit total line was matched, though these amounts appeared: {', '.join(amounts[:4])}."
            st = "ok"
        else:
            speech = "No monetary amount or total was detected in the extracted text."
            st = "empty"
        return {"speech": speech, "status": st, "query_kind": q_kind, "needs_live_frame": False, "document": doc}

    if q_kind == "unreadable":
        notes = doc.get("unreadable_notes") or []
        if notes:
            speech = f"Readability/completeness notes: {' '.join(notes)}"
            return {"speech": speech, "status": "ok", "query_kind": q_kind, "needs_live_frame": False, "document": doc}
        return {
            "speech": "No quality or orientation warnings were flagged on the latest document scan.",
            "status": "ok",
            "query_kind": q_kind,
            "needs_live_frame": False,
            "document": doc,
        }

    if q_kind == "summary":
        summary = doc.get("summary") or f"Detected {cls_info.get('display_name', 'document')}."
        return {"speech": summary, "status": "ok", "query_kind": q_kind, "needs_live_frame": False, "document": doc}

    raw_text = (doc.get("raw_text") or "").strip()
    snippet = raw_text.replace("\n", " ")[:320]
    speech = f"The document reads ({cls_info.get('display_name', 'document')}): \"{snippet}\""
    return {"speech": speech, "status": "ok", "query_kind": q_kind, "needs_live_frame": False, "document": doc}
