"""
Local-first Optical Character Recognition (OCR) subsystem for Smart Vision AI.
Supports optional pytesseract/Tesseract binaries and Windows built-in WinRT OCR
(Windows.Media.Ocr.OcrEngine) in memory without downloading models or writing
frames to disk. Degrades gracefully when engines or languages are unavailable.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from backend.app.core.config import settings


def assess_frame_quality(bgr_img: Optional[np.ndarray]) -> Dict[str, Any]:
    """Evaluate luminance, resolution, and sharpness before running OCR."""
    if bgr_img is None or bgr_img.size == 0:
        return {
            "poor_quality": True,
            "warnings": ["Frame is empty or unreadable."],
            "mean_luma": 0.0,
            "blur_variance": 0.0,
        }

    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings: List[str] = []
    if min(h, w) < 32:
        warnings.append("Frame resolution is too small for reliable text extraction.")
    if mean_luma < 24.0:
        warnings.append("Frame lighting is very dark; text contrast may be insufficient.")
    elif mean_luma > 246.0:
        warnings.append("Frame appears severely overexposed.")
    if blur_var < 12.0 and min(h, w) >= 32:
        warnings.append("Frame appears blurry or lacks crisp text edges.")

    return {
        "poor_quality": len(warnings) > 0,
        "warnings": warnings,
        "mean_luma": round(mean_luma, 1),
        "blur_variance": round(blur_var, 1),
    }


def _find_tesseract_cmd() -> Optional[str]:
    """Locate optional tesseract binary on PATH or standard Windows install path."""
    if importlib.util.find_spec("pytesseract") is None:
        return None
    exe = shutil.which("tesseract")
    if exe:
        return exe
    win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if win_default.is_file():
        return str(win_default)
    return None


def _winrt_language_variants(lang: str) -> List[str]:
    cleaned = (lang or "en-US").strip()
    if cleaned.lower() in {"eng", "en"}:
        return ["en-US", "en-GB"]
    return [cleaned]


def _make_synthetic_warmup_frame() -> np.ndarray:
    """Create a tiny high-contrast in-memory BGR image for warm-up without a camera frame."""
    img = np.full((64, 192, 3), 255, dtype=np.uint8)
    cv2.putText(img, "OK", (28, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    return img


class _WinRTOCRWorker:
    """Persistent WinRT Windows.Media.Ocr subprocess worker (Windows 10/11 built-in)."""

    def __init__(self, timeout_seconds: Optional[float] = None) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stdout_q: Optional[queue.Queue[Optional[str]]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._supported_languages: Optional[List[str]] = None
        self._timeout_seconds = timeout_seconds

    def is_platform_supported(self) -> bool:
        return sys.platform == "win32"

    def _effective_timeout(self) -> float:
        if self._timeout_seconds is not None:
            return max(0.05, float(self._timeout_seconds))
        return max(1.0, float(settings.ocr_worker_timeout_seconds))

    def _build_worker_script(self) -> str:
        return (
            "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
            "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
            "[Windows.Storage.Streams.DataWriter, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
            "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { "
            "  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' "
            "})[0]; "
            "$asTaskUInt = $asTaskGeneric.MakeGenericMethod([uint32]); "
            "$asTaskDec = $asTaskGeneric.MakeGenericMethod([Windows.Graphics.Imaging.BitmapDecoder]); "
            "$asTaskBmp = $asTaskGeneric.MakeGenericMethod([Windows.Graphics.Imaging.SoftwareBitmap]); "
            "$asTaskOcr = $asTaskGeneric.MakeGenericMethod([Windows.Media.Ocr.OcrResult]); "
            "$engines = @{}; "
            "function Await-Method($op, $methodInfo) { "
            "  $task = $methodInfo.Invoke($null, @($op)); "
            "  $task.GetAwaiter().GetResult() "
            "}; "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "  $bmp = $null; $stream = $null; "
            "  try { "
            "    $parts = $line -split '\\|\\|\\|', 2; "
            "    $reqLang = $parts[0]; "
            "    $b64 = if ($parts.Length -gt 1) { $parts[1] } else { '' }; "
            "    if ($reqLang -eq '__EXIT__') { break; } "
            "    if ($reqLang -eq '__LIST__') { "
            "      $langs = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }); "
            "      [Console]::Out.WriteLine((@{ ok=$true; languages=$langs } | ConvertTo-Json -Compress)); "
            "      [Console]::Out.Flush(); continue; "
            "    } "
            "    if (-not $engines.ContainsKey($reqLang)) { "
            "      $langObj = [Windows.Globalization.Language]::new($reqLang); "
            "      if (-not [Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($langObj)) { "
            "        $avail = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }); "
            "        [Console]::Out.WriteLine((@{ ok=$false; error='unsupported_language'; languages=$avail } | ConvertTo-Json -Compress)); "
            "        [Console]::Out.Flush(); continue; "
            "      } "
            "      $created = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langObj); "
            "      if ($null -eq $created) { "
            "        [Console]::Out.WriteLine((@{ ok=$false; error='engine_init_failed' } | ConvertTo-Json -Compress)); "
            "        [Console]::Out.Flush(); continue; "
            "      } "
            "      $engines[$reqLang] = $created; "
            "    } "
            "    $engine = $engines[$reqLang]; "
            "    $bytes = [Convert]::FromBase64String($b64); "
            "    $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new(); "
            "    $writer = [Windows.Storage.Streams.DataWriter]::new($stream.GetOutputStreamAt(0)); "
            "    $writer.WriteBytes($bytes); "
            "    [void](Await-Method ($writer.StoreAsync()) $asTaskUInt); "
            "    $writer.DetachStream() | Out-Null; $writer.Dispose(); "
            "    $stream.Seek(0); "
            "    $decoder = Await-Method ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) $asTaskDec; "
            "    $bmp = Await-Method ($decoder.GetSoftwareBitmapAsync()) $asTaskBmp; "
            "    $ocrRes = Await-Method ($engine.RecognizeAsync($bmp)) $asTaskOcr; "
            "    $lineObjs = @(); "
            "    foreach ($l in $ocrRes.Lines) { "
            "      $wObjs = @(); "
            "      foreach ($w in $l.Words) { "
            "        $r = $w.BoundingRect; "
            "        $wObjs += @{ text=$w.Text; x=[Math]::Round($r.X, 1); y=[Math]::Round($r.Y, 1); w=[Math]::Round($r.Width, 1); h=[Math]::Round($r.Height, 1) }; "
            "      } "
            "      $lineObjs += @{ text=$l.Text; words=$wObjs }; "
            "    } "
            "    $out = @{ ok=$true; language=$engine.RecognizerLanguage.LanguageTag; text=$ocrRes.Text; lines=$lineObjs }; "
            "    [Console]::Out.WriteLine(($out | ConvertTo-Json -Depth 6 -Compress)); "
            "    [Console]::Out.Flush(); "
            "  } catch { "
            "    [Console]::Out.WriteLine((@{ ok=$false; error=$_.Exception.Message } | ConvertTo-Json -Compress)); "
            "    [Console]::Out.Flush(); "
            "  } finally { "
            "    if ($null -ne $bmp) { $bmp.Dispose() } "
            "    if ($null -ne $stream) { $stream.Dispose() } "
            "  } "
            "}"
        )

    def _start_stdout_reader(self, proc: subprocess.Popen[str]) -> queue.Queue[Optional[str]]:
        q: queue.Queue[Optional[str]] = queue.Queue()

        def _reader() -> None:
            try:
                if proc.stdout is None:
                    return
                for raw_line in proc.stdout:
                    q.put(raw_line)
            except Exception:
                pass
            finally:
                q.put(None)

        self._reader_thread = threading.Thread(target=_reader, daemon=True)
        self._reader_thread.start()
        return q

    def _terminate_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_q = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("__EXIT__|||\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._terminate_proc_locked()
            self._supported_languages = None

    def _ensure_worker(self) -> Optional[subprocess.Popen[str]]:
        if not self.is_platform_supported():
            return None
        if self._proc is not None and self._proc.poll() is None and self._stdout_q is not None:
            return self._proc
        self._terminate_proc_locked()
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", self._build_worker_script()],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
            self._proc = proc
            self._stdout_q = self._start_stdout_reader(proc)
            return proc
        except Exception:
            self._proc = None
            self._stdout_q = None
            return None

    def _readline_with_timeout_locked(self) -> Optional[str]:
        if self._stdout_q is None:
            return None
        timeout = self._effective_timeout()
        line = self._stdout_q.get(timeout=timeout)
        if line is None:
            return ""
        return line.strip()

    def available_languages(self) -> List[str]:
        if self._supported_languages is not None:
            return list(self._supported_languages)
        with self._lock:
            if self._supported_languages is not None:
                return list(self._supported_languages)
            proc = self._ensure_worker()
            if proc is None or proc.stdin is None:
                return []
            try:
                proc.stdin.write("__LIST__|||\n")
                proc.stdin.flush()
                raw = self._readline_with_timeout_locked()
                data = json.loads(raw) if raw else {}
                langs = data.get("languages") or []
                if isinstance(langs, str):
                    langs = [langs]
                self._supported_languages = [str(l) for l in langs]
                return list(self._supported_languages)
            except Exception:
                self._terminate_proc_locked()
                return []

    def recognize_png_b64(self, png_b64: str, language: str) -> Dict[str, Any]:
        with self._lock:
            proc = self._ensure_worker()
            if proc is None or proc.stdin is None:
                return {"ok": False, "error": "winrt_worker_unavailable"}
            try:
                proc.stdin.write(f"{language}|||{png_b64}\n")
                proc.stdin.flush()
                raw = self._readline_with_timeout_locked()
                if not raw:
                    self._terminate_proc_locked()
                    return {"ok": False, "error": "empty_worker_response"}
                return json.loads(raw)
            except queue.Empty:
                self._terminate_proc_locked()
                return {"ok": False, "timeout": True, "error": "ocr_timeout"}
            except Exception as exc:
                self._terminate_proc_locked()
                return {"ok": False, "error": str(exc)}


class LocalOCRService:
    """Offline OCR coordinator supporting Tesseract (optional) and Windows WinRT OCR."""

    _instance: Optional[LocalOCRService] = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._winrt = _WinRTOCRWorker()
        self._tesseract_cmd = _find_tesseract_cmd()
        self._cache_lock = threading.Lock()
        self._warmup_lock = threading.Lock()
        self._frame_cache: OrderedDict[str, Tuple[float, Dict[str, Any]]] = OrderedDict()
        self._cache_ttl_seconds = 4.0
        self._cache_max_entries = 4

        self._warmup_status: str = "uninitialized"
        self._warmed_up: bool = False
        self._warmup_latency_ms: Optional[float] = None
        self._init_error: Optional[str] = None
        self._warm_engine: Optional[str] = None

    @classmethod
    def get_instance(cls) -> LocalOCRService:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = LocalOCRService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._init_lock:
            if cls._instance is not None:
                cls._instance.shutdown()
            cls._instance = None

    def shutdown(self) -> None:
        """Release persistent worker subprocess and ephemeral cache safely."""
        with self._cache_lock:
            self._frame_cache.clear()
        self._winrt.close()
        self._warmed_up = False
        if self._warmup_status == "ready":
            self._warmup_status = "uninitialized"

    def warmup(self, language: Optional[str] = None) -> Dict[str, Any]:
        """Pre-initialize and warm OCR worker at startup using a synthetic image."""
        with self._warmup_lock:
            if self._warmed_up and self._warmup_status == "ready":
                return self.get_status_info()

            t0 = time.perf_counter()
            if not settings.enable_local_ocr:
                self._warmup_status = "disabled"
                self._warmed_up = False
                self._warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self.get_status_info()

            self._warmup_status = "warming"
            target_lang = (language or settings.ocr_default_language).strip() or "en-US"
            synthetic = _make_synthetic_warmup_frame()

            try:
                if self._tesseract_cmd is not None:
                    res = self._run_tesseract(synthetic, target_lang)
                    if res is not None and not res.get("error"):
                        self._warmed_up = True
                        self._warmup_status = "ready"
                        self._warm_engine = "tesseract"
                        self._init_error = None
                        self._warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        return self.get_status_info()

                if self._winrt.is_platform_supported():
                    langs = self._winrt.available_languages()
                    if langs:
                        warm_lang = target_lang if target_lang in langs else langs[0]
                        winrt_res = self._run_winrt(synthetic, warm_lang)
                        if winrt_res is not None and not winrt_res.get("error"):
                            self._warmed_up = True
                            self._warmup_status = "ready"
                            self._warm_engine = "windows_winrt_ocr"
                            self._init_error = None
                            self._warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            return self.get_status_info()
                        self._init_error = (
                            winrt_res.get("error") if winrt_res else "WinRT OCR warmup failed."
                        )
                        self._warmup_status = "failed"
                        self._warmed_up = False
                        self._warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        return self.get_status_info()

                self._warmup_status = "unavailable"
                self._warmed_up = False
                self._init_error = "No local OCR engine available."
                self._warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self.get_status_info()
            except Exception as exc:
                self._warmup_status = "failed"
                self._warmed_up = False
                self._init_error = str(exc)
                self._warmup_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return self.get_status_info()

    def get_status_info(self) -> Dict[str, Any]:
        """Report local OCR engine availability and warm-up status without downloading models."""
        if not settings.enable_local_ocr:
            return {
                "available": False,
                "status": "disabled",
                "engine": None,
                "languages": [],
                "warmed_up": False,
                "warmup_latency_ms": self._warmup_latency_ms,
                "confidence_supported": False,
                "error": self._init_error,
            }

        if self._warmup_status == "failed":
            return {
                "available": False,
                "status": "failed",
                "engine": None,
                "languages": [],
                "warmed_up": False,
                "warmup_latency_ms": self._warmup_latency_ms,
                "confidence_supported": False,
                "error": self._init_error,
            }

        if self._tesseract_cmd is not None:
            return {
                "available": True,
                "status": "ready",
                "engine": "tesseract",
                "languages": [settings.ocr_default_language],
                "warmed_up": self._warmed_up,
                "warmup_latency_ms": self._warmup_latency_ms,
                "confidence_supported": True,
                "error": self._init_error,
            }

        if self._winrt.is_platform_supported():
            try:
                langs = self._winrt.available_languages()
            except Exception as exc:
                self._init_error = str(exc)
                self._warmup_status = "failed"
                langs = []
            if langs:
                return {
                    "available": True,
                    "status": "ready",
                    "engine": "windows_winrt_ocr",
                    "languages": langs,
                    "warmed_up": self._warmed_up,
                    "warmup_latency_ms": self._warmup_latency_ms,
                    "confidence_supported": False,
                    "error": self._init_error,
                }

        return {
            "available": False,
            "status": self._warmup_status if self._warmup_status == "failed" else "unavailable",
            "engine": None,
            "languages": [],
            "warmed_up": False,
            "warmup_latency_ms": self._warmup_latency_ms,
            "confidence_supported": False,
            "error": self._init_error,
        }

    def _get_cached(self, key: str) -> Optional[Dict[str, Any]]:
        now = time.monotonic()
        with self._cache_lock:
            item = self._frame_cache.get(key)
            if item is None:
                return None
            ts, value = item
            if (now - ts) > self._cache_ttl_seconds:
                self._frame_cache.pop(key, None)
                return None
            self._frame_cache.move_to_end(key)
            return copy.deepcopy(value)

    def _put_cached(self, key: str, result: Dict[str, Any]) -> None:
        now = time.monotonic()
        with self._cache_lock:
            while len(self._frame_cache) >= self._cache_max_entries:
                self._frame_cache.popitem(last=False)
            self._frame_cache[key] = (now, copy.deepcopy(result))

    def _run_tesseract(self, bgr_img: np.ndarray, language: str) -> Optional[Dict[str, Any]]:
        if self._tesseract_cmd is None:
            return None
        try:
            import pytesseract  # type: ignore[import-untyped]

            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd
            lang_code = "eng" if language.lower().startswith("en") else language
            rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            data = pytesseract.image_to_data(
                rgb, lang=lang_code, output_type=pytesseract.Output.DICT
            )
            h, w = bgr_img.shape[:2]
            blocks: List[Dict[str, Any]] = []
            lines_map: Dict[Tuple[int, int, int], List[str]] = {}
            valid_confs: List[float] = []

            text_list = data.get("text", [])
            n = len(text_list)
            for i in range(n):
                txt = str(text_list[i] or "").strip()
                if not txt:
                    continue

                conf: Optional[float] = None
                try:
                    conf_raw = float(data["conf"][i])
                    if conf_raw >= 0:
                        conf = round(max(0.0, min(100.0, conf_raw)) / 100.0, 2)
                        valid_confs.append(conf)
                except (KeyError, IndexError, TypeError, ValueError):
                    conf = None

                x = int(data["left"][i])
                y = int(data["top"][i])
                bw = max(1, int(data["width"][i]))
                bh = max(1, int(data["height"][i]))
                line_key = (
                    int(data.get("block_num", [0] * n)[i]),
                    int(data.get("par_num", [0] * n)[i]),
                    int(data.get("line_num", [0] * n)[i]),
                )
                lines_map.setdefault(line_key, []).append(txt)

                blocks.append(
                    {
                        "text": txt,
                        "confidence": conf,
                        "box": {
                            "x1": round(x / max(1, w), 4),
                            "y1": round(y / max(1, h), 4),
                            "x2": round(min(w, x + bw) / max(1, w), 4),
                            "y2": round(min(h, y + bh) / max(1, h), 4),
                            "pixel_x1": x,
                            "pixel_y1": y,
                            "pixel_x2": min(w, x + bw),
                            "pixel_y2": min(h, y + bh),
                        },
                    }
                )

            lines_text = [" ".join(words) for words in lines_map.values() if words]
            full_text = "\n".join(lines_text).strip()
            avg_conf = (
                round(sum(valid_confs) / len(valid_confs), 3) if valid_confs else None
            )
            return {
                "engine": "tesseract",
                "language": language,
                "text": full_text,
                "lines": lines_text,
                "blocks": blocks,
                "confidence_supported": True,
                "average_confidence": avg_conf,
            }
        except Exception as exc:
            return {"engine": "tesseract", "error": str(exc)}

    def _run_winrt(self, bgr_img: np.ndarray, language: str) -> Optional[Dict[str, Any]]:
        if not self._winrt.is_platform_supported():
            return None

        h, w = bgr_img.shape[:2]
        # Upscale small regions gently so WinRT OCR recognizes crisp characters
        proc_img = bgr_img
        scale_factor = 1.0
        if min(h, w) < 360:
            scale_factor = min(2.0, 360.0 / max(1, min(h, w)))
            proc_img = cv2.resize(
                bgr_img,
                (max(1, int(w * scale_factor)), max(1, int(h * scale_factor))),
                interpolation=cv2.INTER_CUBIC,
            )

        ok_enc, png_buf = cv2.imencode(".png", proc_img)
        if not ok_enc:
            return {"engine": "windows_winrt_ocr", "error": "Failed to encode frame for OCR."}
        png_b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")

        for candidate_lang in _winrt_language_variants(language):
            res = self._winrt.recognize_png_b64(png_b64, candidate_lang)
            if not res.get("ok"):
                err = str(res.get("error", "ocr_failed"))
                if res.get("timeout") or err == "ocr_timeout":
                    return {
                        "engine": "windows_winrt_ocr",
                        "timeout": True,
                        "error": "Local OCR timed out before completing recognition.",
                    }
                if err == "unsupported_language":
                    return {
                        "engine": "windows_winrt_ocr",
                        "unsupported_language": True,
                        "supported_languages": res.get("languages", []),
                        "error": f"Language '{candidate_lang}' is not installed for Windows OCR.",
                    }
                return {"engine": "windows_winrt_ocr", "error": err}

            raw_lines = res.get("lines") or []
            if isinstance(raw_lines, dict):
                raw_lines = [raw_lines]

            lines_text: List[str] = []
            blocks: List[Dict[str, Any]] = []
            for line_entry in raw_lines:
                ltxt = str(line_entry.get("text") or "").strip()
                if ltxt:
                    lines_text.append(ltxt)
                words = line_entry.get("words") or []
                if isinstance(words, dict):
                    words = [words]
                for word in words:
                    wtxt = str(word.get("text") or "").strip()
                    if not wtxt:
                        continue
                    px1 = int(round(float(word.get("x", 0)) / scale_factor))
                    py1 = int(round(float(word.get("y", 0)) / scale_factor))
                    pw = int(round(float(word.get("w", 1)) / scale_factor))
                    ph = int(round(float(word.get("h", 1)) / scale_factor))
                    px2 = min(w, px1 + max(1, pw))
                    py2 = min(h, py1 + max(1, ph))
                    blocks.append(
                        {
                            "text": wtxt,
                            "confidence": None,  # WinRT OCR does not expose numeric confidence
                            "box": {
                                "x1": round(max(0, px1) / max(1, w), 4),
                                "y1": round(max(0, py1) / max(1, h), 4),
                                "x2": round(px2 / max(1, w), 4),
                                "y2": round(py2 / max(1, h), 4),
                                "pixel_x1": max(0, px1),
                                "pixel_y1": max(0, py1),
                                "pixel_x2": px2,
                                "pixel_y2": py2,
                            },
                        }
                    )

            full_text = str(res.get("text") or "\n".join(lines_text)).strip()
            return {
                "engine": "windows_winrt_ocr",
                "language": res.get("language", candidate_lang),
                "text": full_text,
                "lines": lines_text,
                "blocks": blocks,
                "confidence_supported": False,
                "average_confidence": None,
            }

        return {"engine": "windows_winrt_ocr", "error": "No OCR language succeeded."}

    def extract_text_bgr(
        self,
        bgr_img: Optional[np.ndarray],
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run local OCR on a BGR numpy frame with quality checks and graceful fallbacks."""
        t0 = time.perf_counter()
        target_lang = (language or settings.ocr_default_language).strip() or "en-US"
        quality = assess_frame_quality(bgr_img)

        if bgr_img is None or bgr_img.size == 0:
            return {
                "status": "error",
                "available": False,
                "engine": None,
                "language": target_lang,
                "text": "",
                "lines": [],
                "blocks": [],
                "confidence_supported": False,
                "average_confidence": None,
                "quality_warnings": quality["warnings"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": "Empty frame provided to OCR.",
            }

        if not settings.enable_local_ocr:
            return {
                "status": "unavailable",
                "available": False,
                "engine": None,
                "language": target_lang,
                "text": "",
                "lines": [],
                "blocks": [],
                "confidence_supported": False,
                "average_confidence": None,
                "quality_warnings": quality["warnings"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": "Local OCR is disabled in backend configuration.",
            }

        frame_hash = hashlib.sha256(bgr_img.tobytes()).hexdigest()[:24]
        cache_key = f"ocr:{target_lang}:{frame_hash}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            cached["cached"] = True
            return cached

        raw_out = self._run_tesseract(bgr_img, target_lang)
        if raw_out is None or raw_out.get("error"):
            winrt_out = self._run_winrt(bgr_img, target_lang)
            if winrt_out is not None:
                raw_out = winrt_out

        if raw_out is None:
            return {
                "status": "unavailable",
                "available": False,
                "engine": None,
                "language": target_lang,
                "text": "",
                "lines": [],
                "blocks": [],
                "confidence_supported": False,
                "average_confidence": None,
                "quality_warnings": quality["warnings"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": "No local OCR engine (Tesseract or Windows WinRT OCR) is available on this host.",
            }

        if raw_out.get("unsupported_language"):
            return {
                "status": "unsupported_language",
                "available": True,
                "engine": raw_out.get("engine"),
                "language": target_lang,
                "supported_languages": raw_out.get("supported_languages", []),
                "text": "",
                "lines": [],
                "blocks": [],
                "confidence_supported": bool(raw_out.get("confidence_supported", False)),
                "average_confidence": None,
                "quality_warnings": quality["warnings"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": raw_out.get("error"),
            }

        if raw_out.get("timeout"):
            return {
                "status": "timeout",
                "available": False,
                "engine": raw_out.get("engine"),
                "language": target_lang,
                "text": "",
                "lines": [],
                "blocks": [],
                "confidence_supported": False,
                "average_confidence": None,
                "quality_warnings": quality["warnings"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": raw_out.get("error", "Local OCR timed out."),
            }

        if raw_out.get("error"):
            return {
                "status": "error",
                "available": False,
                "engine": raw_out.get("engine"),
                "language": target_lang,
                "text": "",
                "lines": [],
                "blocks": [],
                "confidence_supported": False,
                "average_confidence": None,
                "quality_warnings": quality["warnings"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": raw_out["error"],
            }

        text = raw_out.get("text", "")
        result = {
            "status": "ok" if text else "empty",
            "available": True,
            "engine": raw_out.get("engine"),
            "language": raw_out.get("language", target_lang),
            "text": text,
            "lines": raw_out.get("lines", []),
            "blocks": raw_out.get("blocks", []),
            "confidence_supported": bool(raw_out.get("confidence_supported", False)),
            "average_confidence": raw_out.get("average_confidence"),
            "quality_warnings": quality["warnings"],
            "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self._put_cached(cache_key, result)
        return result
