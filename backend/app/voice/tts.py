"""
Local offline Text-to-Speech (TTS) WAV synthesizer for Jarvis.
Provides a fast, persistent Windows System.Speech worker fallback when browser
Web Speech API synthesis is muted or unavailable.
"""

from __future__ import annotations

import base64
import subprocess
import sys
import threading
from typing import Optional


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

    def _ensure_worker(self) -> Optional[subprocess.Popen[str]]:
        if sys.platform != "win32":
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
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

    def synthesize_wav_base64(self, text: str, rate: float = 1.0) -> str:
        """Synthesize English speech into base64-encoded WAV audio."""
        clean = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
        if not clean:
            return ""

        # Map frontend rate (0.7..1.5) to System.Speech Rate (-3..+4)
        sapi_rate = int(round((rate - 1.0) * 8.0))
        sapi_rate = max(-4, min(4, sapi_rate))

        with self._lock:
            proc = self._ensure_worker()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return ""
            try:
                proc.stdin.write(f"{sapi_rate}|||{clean}\n")
                proc.stdin.flush()
                b64 = proc.stdout.readline().strip()
                return b64
            except Exception:
                self._proc = None
                return ""
