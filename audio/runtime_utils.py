"""Self-contained runtime helpers for L3Voice-4B (TTS, audio playback, trimming, pooling).

Zero dependencies on legacy experiment scripts.
"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

SR = 16000
PLAY_SR = 24000
FADE_OUT_SAMPLES = int(0.020 * PLAY_SR)  # 20 ms cosine fade-out on barge-in

SYS_QA_PROMPT = "Answer the user's spoken question or request concisely in one short sentence."
SYS_REPEAT_PROMPT = "Repeat the user's spoken words verbatim."


def rms_dbfs(wav: np.ndarray) -> float:
    if len(wav) == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def get_process_rss_gb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        return float(int(out)) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def trim_and_normalize_speech(
    wav: np.ndarray,
    sr: int = SR,
    pad_sec: float = 0.12,
    rel_thresh: float = 0.08,
    min_abs_rms: float = 0.008,
    target_rms: float = 0.08,
) -> np.ndarray:
    """Trim leading/trailing silence from mic audio and RMS-normalize to ~-22 dBFS."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) < int(0.2 * sr):
        return wav

    wav = wav - float(np.mean(wav))
    win = int(0.02 * sr)
    hop = int(0.01 * sr)
    n_frames = max(1, (len(wav) - win) // hop + 1)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        chunk = wav[s : s + win]
        rms[i] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))

    peak_rms = float(np.max(rms))
    thresh = max(min_abs_rms, peak_rms * rel_thresh)
    active = np.where(rms >= thresh)[0]
    if len(active) > 0:
        pad_samples = int(pad_sec * sr)
        start = max(0, int(active[0] * hop) - pad_samples)
        end = min(len(wav), int(active[-1] * hop + win) + pad_samples)
        wav = wav[start:end]

    cur_rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if cur_rms > 1e-4:
        gain = min(15.0, target_rms / cur_rms)
        wav = np.clip(wav * gain, -0.98, 0.98).astype(np.float32)
    return wav


def pool_to_k_bins(seq: np.ndarray, k: int) -> np.ndarray:
    """Temporally pool `[T, D]` into `[K, D]` contiguous bins preserving order."""
    T, D = seq.shape
    if T == 0:
        return np.zeros((k, D), dtype=np.float32)
    if k == 1:
        return seq.mean(axis=0, keepdims=True).astype(np.float32)
    if T >= k:
        edges = np.linspace(0, T, k + 1, dtype=int)
        out = np.zeros((k, D), dtype=np.float32)
        for i in range(k):
            a, b = edges[i], max(edges[i] + 1, edges[i + 1])
            out[i] = seq[a:b].mean(axis=0)
        return out
    idx = np.linspace(0, T - 1, k)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    frac = (idx - lo)[:, None]
    return ((1.0 - frac) * seq[lo] + frac * seq[hi]).astype(np.float32)


def build_mid_last_win3(mid_seq: np.ndarray, last_seq: np.ndarray, k: int) -> np.ndarray:
    """Build `[mid_t, last_{t-1}, last_t, last_{t+1}]` of shape `[k, 4*D]`."""
    m_mid = pool_to_k_bins(mid_seq.astype(np.float32), k)
    m_last = pool_to_k_bins(last_seq.astype(np.float32), k)
    prev_m = np.vstack([m_last[:1], m_last[:-1]])
    next_m = np.vstack([m_last[1:], m_last[-1:]])
    return np.concatenate([m_mid, prev_m, m_last, next_m], axis=-1).astype(np.float32)


def _estimate_word_timings(text: str, duration_sec: float, offset_sec: float = 0.0) -> List[Dict[str, Any]]:
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    weights = np.array([max(1, len(w)) for w in words], dtype=np.float64)
    weights /= weights.sum()
    cur = offset_sec
    out: List[Dict[str, Any]] = []
    for w, frac in zip(words, weights):
        dt = float(duration_sec * frac)
        out.append({"word": w, "start": round(cur, 4), "end": round(cur + dt, 4)})
        cur += dt
    return out


class TTSBackend:
    """Unified 24 kHz TTS wrapper supporting Kokoro-82M, macOS `say`, and offline fallback."""

    def __init__(self, engine: str = "auto", kokoro_voice: Optional[str] = None) -> None:
        self.engine = self._resolve_engine(engine)
        self.kokoro_voice = kokoro_voice
        self._kokoro_pipe = None
        if self.engine == "kokoro":
            from kokoro import KPipeline  # type: ignore

            self._kokoro_pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        print(f"[TTSBackend] Selected engine: {self.engine}", flush=True)

    @staticmethod
    def _resolve_engine(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import kokoro  # noqa: F401

            return "kokoro"
        except Exception:
            pass
        if shutil.which("say") is not None:
            return "macos_say"
        print("[TTSBackend] WARNING: Neither kokoro nor macOS say available; using offline synthetic fallback.")
        return "synthetic"

    def synthesize(self, text: str, role: str = "assistant") -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Return `(mono float32 24 kHz waveform, estimated word timings)`."""
        if self.engine == "kokoro":
            return self._synth_kokoro(text, role)
        if self.engine == "macos_say":
            return self._synth_macos_say(text, role)
        return self._synth_fallback(text, role)

    def _synth_kokoro(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        voice = self.kokoro_voice if (self.kokoro_voice and role == "assistant") else ("am_michael" if role == "user" else "af_heart")
        chunks = []
        for _, _, audio in self._kokoro_pipe(text, voice=voice, speed=1.05):
            if audio is not None and len(audio) > 0:
                arr = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
                chunks.append(arr)
        if not chunks:
            return self._synth_fallback(text, role)
        wav = np.concatenate(chunks, axis=0)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        return wav.astype(np.float32), _estimate_word_timings(text, len(wav) / PLAY_SR)

    def _synth_macos_say(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        voice = "Daniel" if role == "user" else "Samantha"
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "utt.wav"
            subprocess.run(
                ["say", "-v", voice, "-o", str(wav_path), "--data-format=LEI16@24000", text],
                check=True,
            )
            wav, sr = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != PLAY_SR and len(wav) > 0:
                n_out = max(1, int(round(len(wav) * PLAY_SR / float(sr))))
                wav = np.interp(np.linspace(0.0, 1.0, n_out), np.linspace(0.0, 1.0, len(wav)), wav).astype(np.float32)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        return wav.astype(np.float32), _estimate_word_timings(text, len(wav) / PLAY_SR)

    def _synth_fallback(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        words = [w for w in text.strip().split() if w]
        rng = np.random.default_rng(abs(hash((text, role))) % (2**32))
        base_f0 = 135.0 if role == "user" else 205.0
        segments: List[np.ndarray] = []
        timings: List[Dict[str, Any]] = []
        cursor = 0
        for w in words:
            n = int(max(0.14, min(0.42, 0.045 * len(w) + 0.09)) * PLAY_SR)
            t = np.arange(n, dtype=np.float32) / PLAY_SR
            f0 = base_f0 * (1.0 + 0.12 * float(rng.standard_normal()))
            sig = 0.5 * np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(4.0 * np.pi * f0 * t)
            word_wav = (sig * np.hanning(n) * 0.35).astype(np.float32)
            gap = np.zeros(int(0.04 * PLAY_SR), dtype=np.float32)
            timings.append({"word": w, "start": round(cursor / PLAY_SR, 4), "end": round((cursor + n) / PLAY_SR, 4)})
            segments.extend([word_wav, gap])
            cursor += n + len(gap)
        wav = np.concatenate(segments, axis=0) if segments else np.zeros(480, dtype=np.float32)
        return wav, timings


class StreamingAudioPlayer:
    """Thread-safe 24 kHz output buffer with instant 20 ms cosine fade-out on barge-in."""

    def __init__(self, record_output: bool = False) -> None:
        self._lock = threading.Lock()
        self._chunks: Deque[Tuple[np.ndarray, str]] = deque()
        self._cur_audio: Optional[np.ndarray] = None
        self._cur_text: str = ""
        self._cur_pos: int = 0
        self._spoken_texts: List[str] = []
        self._fading_tail: Optional[np.ndarray] = None
        self._record_output = record_output
        self.recorded_blocks: List[np.ndarray] = []
        self.current_output_dbfs: float = -100.0
        self._recent_out_dbs: Deque[float] = deque(maxlen=12)
        self.last_spoke_monotonic: float = 0.0

    def recent_out_db(self) -> float:
        with self._lock:
            return float(max(self._recent_out_dbs)) if self._recent_out_dbs else -100.0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return (
                self._cur_audio is not None
                or len(self._chunks) > 0
                or self._fading_tail is not None
            )

    def reset_turn_transcript(self) -> None:
        with self._lock:
            self._spoken_texts.clear()

    def enqueue(self, wav_24k: np.ndarray, text_label: str) -> None:
        wav = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(wav) == 0:
            return
        with self._lock:
            self._chunks.append((wav, text_label))

    def interrupt(self) -> str:
        with self._lock:
            if self._cur_audio is not None and self._cur_text:
                frac = min(1.0, self._cur_pos / max(1, len(self._cur_audio)))
                words = self._cur_text.split()
                keep = max(1, int(round(len(words) * frac)))
                self._spoken_texts.append(" ".join(words[:keep]))

                remaining = self._cur_audio[self._cur_pos :]
                fade_n = min(FADE_OUT_SAMPLES, len(remaining))
                if fade_n > 0:
                    curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                    self._fading_tail = (remaining[:fade_n] * curve).astype(np.float32)

            self._cur_audio = None
            self._cur_text = ""
            self._cur_pos = 0
            self._chunks.clear()
            self._recent_out_dbs.clear()
            return " ".join(self._spoken_texts).strip()

    def get_spoken_text(self) -> str:
        with self._lock:
            parts = list(self._spoken_texts)
            if self._cur_text:
                parts.append(self._cur_text)
            return " ".join(parts).strip()

    def read_block(self, n_samples: int) -> np.ndarray:
        out = np.zeros(n_samples, dtype=np.float32)
        filled = 0
        with self._lock:
            if self._fading_tail is not None:
                take = min(n_samples, len(self._fading_tail))
                out[:take] = self._fading_tail[:take]
                self._fading_tail = self._fading_tail[take:] if take < len(self._fading_tail) else None
                filled = take

            while filled < n_samples:
                if self._cur_audio is None:
                    if not self._chunks:
                        break
                    self._cur_audio, self._cur_text = self._chunks.popleft()
                    self._cur_pos = 0

                avail = len(self._cur_audio) - self._cur_pos
                take = min(avail, n_samples - filled)
                out[filled : filled + take] = self._cur_audio[self._cur_pos : self._cur_pos + take]
                self._cur_pos += take
                filled += take

                if self._cur_pos >= len(self._cur_audio):
                    if self._cur_text:
                        self._spoken_texts.append(self._cur_text)
                    self._cur_audio = None
                    self._cur_text = ""
                    self._cur_pos = 0

        db = rms_dbfs(out)
        with self._lock:
            self.current_output_dbfs = db
            self._recent_out_dbs.append(db)
        if db > -60.0:
            self.last_spoke_monotonic = time.monotonic()

        if self._record_output:
            self.recorded_blocks.append(out.copy())
        return out
