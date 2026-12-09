"""Clean unit tests for L3Voice-4B runtime, audio helpers, and async tool workers."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.background_worker import ToolAwareClauseParser, build_default_task_manager
from audio.runtime_utils import (
    PLAY_SR,
    StreamingAudioPlayer,
    build_mid_last_win3,
    pool_to_k_bins,
    trim_and_normalize_speech,
)


def test_trim_and_normalize_removes_silence() -> None:
    rng = np.random.default_rng(42)
    speech = rng.standard_normal(16000).astype(np.float32) * 0.1
    wav = np.concatenate([np.zeros(8000, dtype=np.float32), speech, np.zeros(8000, dtype=np.float32)])
    out = trim_and_normalize_speech(wav, sr=16000, pad_sec=0.05)
    assert len(out) < len(wav)
    assert 0.04 < float(np.sqrt(np.mean(out**2))) < 0.15


def test_pooling_and_win3_shapes() -> None:
    rng = np.random.default_rng(7)
    hm = rng.standard_normal((60, 1280)).astype(np.float32)
    hl = rng.standard_normal((60, 1280)).astype(np.float32)
    assert pool_to_k_bins(hl, 12).shape == (12, 1280)
    assert pool_to_k_bins(hl[:4], 10).shape == (10, 1280)
    assert build_mid_last_win3(hm, hl, 12).shape == (12, 5120)


def test_streaming_audio_player_bargein_fade() -> None:
    player = StreamingAudioPlayer(record_output=True)
    player.enqueue(np.full(PLAY_SR, 0.25, dtype=np.float32), "Hello there friend.")
    assert player.is_speaking
    blk1 = player.read_block(960)
    assert np.max(np.abs(blk1)) > 0.2
    spoken = player.interrupt()
    assert isinstance(spoken, str)
    _ = player.read_block(960)  # drains 20 ms (480 samples) fade tail
    assert not player.is_speaking


def test_clause_parser_and_async_manager() -> None:
    parser = ToolAwareClauseParser()
    c1, _ = parser.feed("It is 25 degrees in Pune. ")
    c2, _ = parser.flush()
    assert "25 degrees" in " ".join(c1 + c2)

    mgr = build_default_task_manager()
    assert mgr.list_active() == []
    mgr.cancel_all(reason="test_done")


def test_checkpoint_schema_if_present() -> None:
    ckpt = ROOT / "checkpoints/l3voice_4b_mlx.npz"
    if not ckpt.is_file():
        return
    z = np.load(ckpt, allow_pickle=True)
    assert "log_norm_scale" in z.files
    assert "W_ridge" in z.files
    meta = json.loads(str(z["meta_json"].item()))
    assert meta["patch_layer"] == 3
    assert meta["trainable_params"] == 17680129
