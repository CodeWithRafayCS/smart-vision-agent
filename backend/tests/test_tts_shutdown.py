"""Regression tests for Phase 9 graceful TTS shutdown and resilient lifespan teardown."""

from __future__ import annotations

import io
import subprocess
from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.app.vision.understanding import ocr as ocr_mod
from backend.app.voice import tts as tts_mod

# Capture the real unpatched method during collection before conftest autouse stub runs
_REAL_SYNTHESIZE_WAV_BASE64 = tts_mod.LocalTTSService.synthesize_wav_base64


def test_tts_graceful_shutdown_idempotent_and_force_kill_fallback():
    """LocalTTSService.shutdown sends __EXIT__|||, stays idempotent, and force-kills hung processes."""
    tts = tts_mod.LocalTTSService()

    # 1. Idempotent when never started
    tts.shutdown()
    tts.close()

    # 2. Graceful exit sends exit sentinel and waits once; second call is a no-op
    class GracefulProc:
        def __init__(self) -> None:
            self.written: list[str] = []
            self.closed = False
            outer = self

            class StdinCapture:
                def write(self, s: str) -> int:
                    outer.written.append(s)
                    return len(s)

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    outer.closed = True

            self.stdin = StdinCapture()
            self.wait_calls = 0
            self.terminated = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.wait_calls += 1
            return 0

        def terminate(self):
            self.terminated = True

        def kill(self):
            raise AssertionError("kill must not run on clean exit")

    clean_proc = GracefulProc()
    tts._proc = clean_proc  # type: ignore[assignment]
    tts.shutdown(timeout=0.5)
    assert "__EXIT__|||" in "".join(clean_proc.written)
    assert clean_proc.closed is True
    assert clean_proc.wait_calls == 1
    assert clean_proc.terminated is False
    assert tts._proc is None

    # Repeated shutdown is idempotent
    tts.shutdown()
    assert clean_proc.wait_calls == 1

    # 3. Timeout triggers terminate -> kill fallback without leaving self._proc dangling
    class HungProc:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.terminated = False
            self.killed = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired(cmd="powershell", timeout=timeout or 0.1)
            return -9

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    hung = HungProc()
    tts._proc = hung  # type: ignore[assignment]
    tts.shutdown(timeout=0.05)
    assert hung.terminated is True
    assert hung.killed is True
    assert tts._proc is None


def test_tts_readline_timeout_recovers_and_clears_hung_worker(monkeypatch: pytest.MonkeyPatch):
    """Exercise the real synthesize_wav_base64() timeout path: hung worker is killed and next call succeeds."""
    import time

    tts = tts_mod.LocalTTSService()

    class StalledProc:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.terminated = False
            self.killed = False

            class SlowStdout:
                def readline(self) -> str:
                    time.sleep(0.5)
                    return "should-not-wait\n"

            self.stdout = SlowStdout()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

    class HealthyProc:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("UklGRg==\n")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    stalled = StalledProc()
    healthy = HealthyProc()
    workers = iter([stalled, healthy])
    monkeypatch.setattr(tts, "_ensure_worker", lambda: next(workers))

    # 1. Hung worker hits bounded timeout inside real synthesize_wav_base64()
    out_hung = _REAL_SYNTHESIZE_WAV_BASE64(tts, "Hello world", rate=1.0, timeout_seconds=0.06)
    assert out_hung == ""
    assert stalled.stdin.closed is True
    assert tts._proc is None

    # 2. Subsequent call recovers cleanly against a healthy worker (not permanently blocked)
    out_ok = _REAL_SYNTHESIZE_WAV_BASE64(tts, "Systems nominal", rate=1.0, timeout_seconds=0.5)
    assert out_ok == "UklGRg=="


def test_lifespan_cleanup_runs_both_workers_when_one_fails(monkeypatch: pytest.MonkeyPatch):
    """Lifespan teardown executes TTS shutdown even if OCR shutdown raises (and vice versa)."""
    ocr_mod.LocalOCRService.reset_instance()
    tts_mod.LocalTTSService.reset_instance()
    ocr_svc = ocr_mod.LocalOCRService.get_instance()
    tts_svc = tts_mod.LocalTTSService.get_instance()

    called = {"ocr": 0, "tts": 0}

    def broken_ocr_shutdown():
        called["ocr"] += 1
        raise RuntimeError("OCR shutdown failure")

    def clean_tts_shutdown():
        called["tts"] += 1

    monkeypatch.setattr(ocr_svc, "shutdown", broken_ocr_shutdown)
    monkeypatch.setattr(tts_svc, "shutdown", clean_tts_shutdown)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    assert called["ocr"] == 1
    assert called["tts"] == 1

    # Reverse failure direction: TTS fails, OCR still shuts down
    called2 = {"ocr": 0, "tts": 0}
    monkeypatch.setattr(
        ocr_svc, "shutdown", lambda: called2.__setitem__("ocr", called2["ocr"] + 1)
    )

    def broken_tts_shutdown():
        called2["tts"] += 1
        raise RuntimeError("TTS shutdown failure")

    monkeypatch.setattr(tts_svc, "shutdown", broken_tts_shutdown)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    assert called2["ocr"] == 1
    assert called2["tts"] == 1
