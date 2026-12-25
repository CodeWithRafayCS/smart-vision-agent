"""
Local offline Text-to-Speech (TTS) WAV synthesizer for Jarvis.
Provides a fast, persistent Windows System.Speech worker fallback when browser
Web Speech API synthesis is muted or unavailable.
"""

from __future__ import annotations

import base64
import queue
import subprocess
import sys
import threading
from typing import Optional

from backend.app.core.config import settings


class LocalTTSService:
    _instance: Optional[LocalTTSService] = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> LocalTTSService:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = LocalTTSService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._init_lock:
            if cls._instance is not None:
                cls._instance.shutdown()
            cls._instance = None

    def _ensure_worker(self) -> Optional[subprocess.Popen[str]]:
        if sys.platform != "win32":
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "  if ($line -eq '__EXIT__|||') { break; } "
            "  try { "
            "    $parts = $line -split '\\|\\|\\|', 2; "
            "    $rate = [int]$parts[0]; "
            "    $txt = $parts[1]; "
            "    $s.Rate = [Math]::Max(-5, [Math]::Min(5, $rate)); "
            "    $ms = New-Object System.IO.MemoryStream; "
            "    $s.SetOutputToWaveStream($ms); "
            "    $s.Speak($txt); "
            "    [Console]::Out.WriteLine([Convert]::ToBase64String($ms.ToArray())); "
            "    [Console]::Out.Flush(); "
            "    $ms.Dispose(); "
            "  } catch { "
            "    [Console]::Out.WriteLine(''); "
            "    [Console]::Out.Flush(); "
            "  } "
            "}"
        )

        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
            return self._proc
        except Exception:
            self._proc = None
            return None

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str], timeout: float = 1.5) -> None:
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("__EXIT__|||\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
            proc.wait(timeout=max(0.05, float(timeout)))
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass

    def close(self, timeout: float = 1.5) -> None:
        """Idempotently shut down persistent TTS PowerShell worker, forcing kill if hung."""
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None:
                return
            self._terminate_proc(proc, timeout=timeout)

    def shutdown(self, timeout: float = 1.5) -> None:
        """Alias for close() matching LocalOCRService lifecycle API."""
        self.close(timeout=timeout)

    @staticmethod
    def _readline_with_timeout(proc: subprocess.Popen[str], timeout_sec: float) -> Optional[str]:
        """Read one stdout line with a strict timeout so a hung worker cannot stall future requests."""
        assert proc.stdout is not None
        out_q: queue.Queue[Optional[str]] = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                out_q.put(proc.stdout.readline())  # type: ignore[union-attr]
            except Exception:
                out_q.put(None)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        try:
            return out_q.get(timeout=max(0.05, float(timeout_sec)))
        except queue.Empty:
            return None

    def synthesize_wav_base64(
        self,
        text: str,
        rate: float = 1.0,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Synthesize English speech into base64-encoded WAV audio with bounded worker timeout."""
        clean = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
        if not clean:
            return ""

        # Map frontend rate (0.7..1.5) to System.Speech Rate (-3..+4)
        sapi_rate = int(round((rate - 1.0) * 8.0))
        sapi_rate = max(-4, min(4, sapi_rate))
        effective_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(settings.tts_worker_timeout_seconds)
        )

        with self._lock:
            proc = self._ensure_worker()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return ""
            try:
                proc.stdin.write(f"{sapi_rate}|||{clean}\n")
                proc.stdin.flush()
                line = self._readline_with_timeout(proc, effective_timeout)
                if line is None:
                    # Hung or crashed stdout read: kill & reset worker so next request recovers cleanly
                    self._proc = None
                    self._terminate_proc(proc, timeout=0.3)
                    return ""
                return line.strip()
            except Exception:
                self._proc = None
                self._terminate_proc(proc, timeout=0.3)
                return ""
