"""Python client for the native macOS CoreAudio VoiceProcessingIO full-duplex hardware AEC bridge.

Spawns `artifacts/vpio_duplex` (compiled from `audio/vpio_duplex.swift`), which runs Apple's
native `AVAudioEngine` with `VoiceProcessingIO` enabled on both input and output — giving
FaceTime-grade (-30+ dB) hardware acoustic echo cancellation on bare MacBook speakers with
zero drift and zero startup calibration!
"""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import threading
import time
from typing import Callable, List, Optional

import numpy as np

PLAY_SR = 24000
MIC_SR = 16000


def ensure_vpio_binary(
    swift_src: Path = Path("audio/vpio_duplex.swift"),
    binary_path: Path = Path("artifacts/vpio_duplex"),
) -> Path:
    """Compile `audio/vpio_duplex.swift` -> `artifacts/vpio_duplex` if missing or stale."""
    if binary_path.exists() and (
        not swift_src.exists() or binary_path.stat().st_mtime >= swift_src.stat().st_mtime
    ):
        return binary_path
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "swiftc",
        "-O",
        "-module-cache-path",
        "/tmp/swift_modcache",
        "-framework",
        "AVFoundation",
        "-framework",
        "Foundation",
        str(swift_src),
        "-o",
        str(binary_path),
    ]
    subprocess.run(cmd, check=True)
    return binary_path


class VPIODuplexPlayer:
    """Drop-in full-duplex player + hardware-AEC mic receiver backed by Apple `VoiceProcessingIO`."""

    def __init__(
        self,
        on_mic_chunk: Callable[[np.ndarray, bool], None],
        binary_path: Path = Path("artifacts/vpio_duplex"),
        record_output: bool = False,
    ) -> None:
        self._bin = ensure_vpio_binary(binary_path=binary_path)
        self._on_mic_chunk = on_mic_chunk
        self._record_output = record_output
        self.recorded_blocks: List[np.ndarray] = []

        self._lock = threading.Lock()
        self._hw_playing: bool = False
        self._pending_until: float = 0.0
        self.last_spoke_monotonic: float = 0.0
        self._spoken_texts: List[str] = []
        self._stop_ev = threading.Event()

        self._proc = subprocess.Popen(
            [str(self._bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stdout_thread.start()

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            txt = line.decode(errors="ignore").rstrip()
            if txt:
                print(txt, flush=True)

    @staticmethod
    def _read_exact(stream, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        while not self._stop_ev.is_set():
            hdr = self._read_exact(self._proc.stdout, 6)
            if hdr is None:
                break
            tag, playing_byte, nbytes = struct.unpack("<BBI", hdr)
            payload = self._read_exact(self._proc.stdout, nbytes)
            if payload is None:
                break
            if tag != 0x01:
                continue
            arr = np.frombuffer(payload, dtype=np.float32).copy()
            playing = bool(playing_byte)
            now = time.monotonic()
            with self._lock:
                self._hw_playing = playing
                if playing:
                    self.last_spoke_monotonic = now
            self._on_mic_chunk(arr, playing)

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._hw_playing or (time.monotonic() < self._pending_until)

    def reset_turn_transcript(self) -> None:
        with self._lock:
            self._spoken_texts.clear()

    def enqueue(self, wav_24k: np.ndarray, clause_text: str = "") -> None:
        pcm = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(pcm) == 0:
            return
        payload = pcm.tobytes()
        dur = len(pcm) / float(PLAY_SR)
        now = time.monotonic()
        with self._lock:
            if clause_text:
                self._spoken_texts.append(clause_text)
            if self._record_output:
                self.recorded_blocks.append(pcm.copy())
            # Guarantee is_speaking flips True immediately until CoreAudio confirms playback
            base = max(now, self._pending_until)
            self._pending_until = min(base + dur, now + dur + 0.35)
            self.last_spoke_monotonic = now
            if self._proc.stdin is not None and not self._stop_ev.is_set():
                try:
                    self._proc.stdin.write(struct.pack("<BI", 1, len(payload)) + payload)
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    pass

    def interrupt(self) -> str:
        """Immediately halt playback inside CoreAudio VoiceProcessingIO (<20 ms) and return spoken text."""
        with self._lock:
            spoken = " ".join(self._spoken_texts).strip()
            self._spoken_texts.clear()
            self._hw_playing = False
            self._pending_until = 0.0
            if self._proc.stdin is not None and not self._stop_ev.is_set():
                try:
                    self._proc.stdin.write(struct.pack("<BI", 2, 0))
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    pass
        return spoken

    def close(self) -> None:
        self._stop_ev.set()
        with self._lock:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(struct.pack("<BI", 3, 0))
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except Exception:
                    pass
        try:
            self._proc.wait(timeout=2.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
