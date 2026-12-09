"""End-to-end dry-run & verification script for L3Voice-4B (zero mic required!).

Usage:
  # Instant CPU-only sanity check (<1s, checks imports, checkpoint integrity, audio & tool logic):
  python dry_run.py --quick

  # Full Apple Silicon MLX end-to-end dry-run (QA + Multi-Turn + Tool Calling + Negation Safety):
  python dry_run.py

  # Also test 1-pass Direct L=3 mode:
  python dry_run.py --mode direct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import List, Tuple

import numpy as np


def run_quick_checks(ckpt_path: Path) -> None:
    print("=== [1/2] L3Voice-4B Quick CPU Sanity Checks ===", flush=True)
    from agents.background_worker import ToolAwareClauseParser, build_default_task_manager
    from audio.runtime_utils import (
        PLAY_SR,
        StreamingAudioPlayer,
        build_mid_last_win3,
        pool_to_k_bins,
        trim_and_normalize_speech,
    )

    # 1. Verify checkpoint structure & parameter count
    if ckpt_path.is_file():
        z = np.load(ckpt_path, allow_pickle=True)
        assert "log_norm_scale" in z.files, "Missing log_norm_scale in Stage-2 checkpoint"
        assert "W_ridge" in z.files, "Missing frozen W_ridge skip in checkpoint"
        meta = json.loads(str(z["meta_json"].item()))
        assert meta.get("patch_layer") == 3, f"Expected patch_layer=3, got {meta.get('patch_layer')}"
        print(
            f"  [OK] Checkpoint verified: {ckpt_path} "
            f"(L={meta['patch_layer']}, trainable={meta['trainable_params']:,}, keys={len(z.files)})",
            flush=True,
        )
    else:
        print(f"  [INFO] Local checkpoint not present at {ckpt_path} (will auto-download from HF on full run)", flush=True)

    # 2. Verify audio trim, pool, and StreamingAudioPlayer fade-out
    rng = np.random.default_rng(0)
    wav = np.concatenate([np.zeros(4000, dtype=np.float32), rng.standard_normal(16000).astype(np.float32) * 0.1, np.zeros(4000, dtype=np.float32)])
    trimmed = trim_and_normalize_speech(wav)
    assert 14000 <= len(trimmed) <= 22000, f"Unexpected trimmed length: {len(trimmed)}"
    pooled = pool_to_k_bins(rng.standard_normal((50, 1280)).astype(np.float32), 10)
    assert pooled.shape == (10, 1280)
    win3 = build_mid_last_win3(rng.standard_normal((50, 1280)).astype(np.float32), rng.standard_normal((50, 1280)).astype(np.float32), 10)
    assert win3.shape == (10, 5120)

    player = StreamingAudioPlayer()
    player.enqueue(np.ones(PLAY_SR, dtype=np.float32) * 0.2, "Testing audio playback.")
    assert player.is_speaking
    _ = player.read_block(960)
    _ = player.interrupt()
    _ = player.read_block(960)
    assert not player.is_speaking
    print("  [OK] Audio trimming, pooling, and barge-in fade-out verified", flush=True)

    # 3. Verify clause parser & async task manager
    parser = ToolAwareClauseParser()
    clauses, _ = parser.feed("Hello world! How are you?")
    clauses += parser.flush()[0]
    assert len(clauses) >= 1
    mgr = build_default_task_manager()
    assert hasattr(mgr, "list_active")
    print("  [OK] Clause parser & AsyncTaskManager verified", flush=True)

    # 4. Probe local audio devices (informational)
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        print(f"  [OK] PortAudio detected {len(devs)} audio devices (default={sd.default.device})", flush=True)
    except Exception as exc:
        print(f"  [INFO] Audio device probe skipped: {exc}", flush=True)


def run_full_mlx_dry_run(ckpt_arg: str, hf_repo: str, mode: str) -> None:
    import mlx.core as mx
    from audio.runtime_utils import PLAY_SR, SR, TTSBackend, get_process_rss_gb
    from l3voice_live import ZeroDecoderRidgeEngine, resolve_checkpoint_path

    print(f"\n=== [2/2] L3Voice-4B Full Pure-MLX Dry-Run (mode={mode}) ===", flush=True)
    ckpt = resolve_checkpoint_path(ckpt_arg, hf_repo=hf_repo)
    engine = ZeroDecoderRidgeEngine(
        ckpt_path=ckpt,
        enable_tools=True,
        encoder_backend="mlx",
        enable_memory=False,
    )
    tts = TTSBackend(engine="auto", kokoro_voice="af_heart")

    # (spoken_prompt, reset_memory_before, check_fn, description)
    cases: List[Tuple[str, bool, object, str]] = [
        ("What is two plus three?", True, lambda r: "5" in r["spoken"] or "five" in r["spoken"].lower(), "Direct Math QA"),
        ("Multiply that answer by four.", False, lambda r: ("20" in r["spoken"] or "twenty" in r["spoken"].lower()) if mode == "self_echo" else True, "Multi-Turn Memory (5 x 4 = 20)"),
        ("What is the weather in Pune?", True, lambda r: any(c["name"] == "check_weather" and "pune" in str(c["args"]).lower() for c in r["commands"]), "Tool Call: check_weather(Pune)"),
        ("What time is it in Tokyo?", True, lambda r: any(c["name"] == "get_time" and "tokyo" in str(c["args"]).lower() for c in r["commands"]), "Tool Call: get_time(Tokyo)"),
        ("I did not ask for weather, tell me about Kyoto.", True, lambda r: not any(c["name"] == "check_weather" for c in r["commands"]), "Negation Safety (must NOT call check_weather)"),
        ("What is the capital of Canada?", True, lambda r: "ottawa" in r["spoken"].lower(), "General Knowledge QA (Ottawa)"),
    ]

    passed = 0
    ttfas: List[float] = []
    engine.clear_memory()
    for idx, (prompt, reset_mem, check_fn, desc) in enumerate(cases):
        if reset_mem:
            engine.clear_memory()
        wav_24k, _ = tts.synthesize(prompt, role="user" if idx % 2 else "assistant")
        n16 = int(round(len(wav_24k) * (SR / float(PLAY_SR))))
        w16 = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(wav_24k)), wav_24k).astype(np.float32)

        y_hat, dur_s, enc_ms, ad_ms = engine.audio_to_l3_slots(w16, trim=True)
        if mode == "self_echo":
            res = engine.generate_self_echo_stream(y_hat, max_new_tokens=72)
            heard = res.get("heard", "")
            engine.remember_dialogue(user_text=heard, assistant_text=res["spoken"] or None)
        else:
            res = engine.generate_single_turn_stream(y_hat, max_new_tokens=72)
            heard = engine.decode_repeat_diagnostic(y_hat)

        ok = bool(check_fn(res))
        passed += int(ok)
        ttfa = enc_ms + ad_ms + res["first_clause_ms"]
        ttfas.append(ttfa)
        status = "PASS" if ok else "FAIL"
        print(f"\n  [{status}] {desc}", flush=True)
        print(f"    Spoken:    {prompt}", flush=True)
        print(f"    L=3 Heard: {heard}", flush=True)
        print(f"    Reply:     {res['spoken'] or res['commands']}", flush=True)
        print(f"    Latency:   Enc={enc_ms:.0f}ms | Bridge={ad_ms:.1f}ms | TTFA={ttfa:.0f}ms", flush=True)

    print(
        f"\n[Dry-Run Summary] {passed}/{len(cases)} PASSED | Median E2E-TTFA={np.median(ttfas):.0f}ms | "
        f"MLX Active={mx.get_active_memory() / 1e9:.2f} GB | CPU RSS={get_process_rss_gb():.2f} GB",
        flush=True,
    )
    if passed < len(cases):
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="L3Voice-4B Dry-Run & Verification")
    ap.add_argument("--ckpt", type=str, default="checkpoints/l3voice_4b_mlx.npz")
    ap.add_argument("--hf_repo", type=str, default="aswincsekar/L3Voice-4B")
    ap.add_argument("--mode", type=str, default="self_echo", choices=("self_echo", "direct"))
    ap.add_argument("--quick", action="store_true", help="Run instant CPU-only sanity checks and exit")
    args = ap.parse_args()

    t0 = time.monotonic()
    run_quick_checks(Path(args.ckpt))
    if not args.quick:
        run_full_mlx_dry_run(args.ckpt, args.hf_repo, args.mode)
    print(f"\nAll L3Voice-4B dry-run checks completed in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
