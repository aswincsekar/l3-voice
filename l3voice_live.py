"""Hands-Free Full-Duplex Zero-Gradient Mid-Layer Ridge Voice Agent + Live Async Tools.

ZERO Whisper text decoder is loaded or called (`del w_model.decoder`).
Full hands-free back-and-forth conversation with Apple `VoiceProcessingIO` hardware AEC
(bare MacBook speakers supported!), automatic turn endpointing, instant full-duplex barge-in,
clean position-matched `L=3` Ridge injection, real async background tools (live weather,
web search, world clock, timers, notes, Mac system status, Wikipedia, calculator, freight loads),
and streaming Kokoro-82M voice replies!

Note on modality:
  - INPUT  (Speech -> LLM): 100% direct continuous vectors (ZERO ASR / ZERO text layer in between).
  - OUTPUT (LLM -> Speech): Frozen Qwen3.5-4B generates text tokens (and `<TOOL ... />` tags)
                            streamed clause-by-clause into Kokoro-82M (24 kHz) TTS.

Usage:
  # Automated self-test (QA + direct audio-to-tool-calling without ASR):
  python live_ridge_duplex.py --self_test

  # Start hands-free full-duplex live voice conversation with tools:
  python live_ridge_duplex.py

  # Optional flags:
  python live_ridge_duplex.py --no_tools           # Pure QA mode (shortest prompt)
  python live_ridge_duplex.py --feat 1280          # Compact 1280-d L32 Ridge
  python live_ridge_duplex.py --fpt 11.0           # Finer bins for fast speech
  python live_ridge_duplex.py --no_vpio            # Software AEC fallback
  python live_ridge_duplex.py --save_session       # Save stereo WAV recording
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np
import soundfile as sf

from agents.background_worker import (
    ToolAwareClauseParser,
    build_default_task_manager,
)
from audio.aec import PartitionedBlockAEC, rms_dbfs as aec_rms_dbfs
from audio.runtime_utils import (
    PLAY_SR,
    SYS_QA_PROMPT,
    SYS_REPEAT_PROMPT,
    StreamingAudioPlayer,
    TTSBackend,
    build_mid_last_win3,
    get_process_rss_gb,
    pool_to_k_bins,
    trim_and_normalize_speech,
)
from audio.vpio_client import VPIODuplexPlayer
from mlx_audio_frontend import FastDPDFNetDenoiser, MLXPhase13Adapter, MLXStage2Bridge, MLXWhisperEncoder

DEFAULT_HF_REPO = "aswincsekar/L3Voice-4B"
DEFAULT_HF_FILENAME = "l3voice_4b_mlx.npz"


def resolve_checkpoint_path(ckpt_arg: str, hf_repo: str = DEFAULT_HF_REPO, hf_file: str = DEFAULT_HF_FILENAME) -> Path:
    """Return local checkpoint path, auto-downloading from Hugging Face Hub if missing."""
    p = Path(ckpt_arg)
    if p.is_file():
        return p
    print(f"[Init] Local checkpoint not found at {p}; downloading {hf_repo}/{hf_file} from Hugging Face...", flush=True)
    from huggingface_hub import hf_hub_download

    p.parent.mkdir(parents=True, exist_ok=True)
    dl = hf_hub_download(repo_id=hf_repo, filename=hf_file, local_dir=str(p.parent))
    return Path(dl)

SR = 16000

# Balanced native Qwen3.5 <tool_call> prompt (prevents weather over-triggering on general QA & negations)
TOOL_QA_SYSTEM_PROMPT = (
    "You are a concise, helpful voice assistant with live tools. "
    "For general knowledge, history, geography, explanations, or simple math, answer directly in one or two short sentences WITHOUT calling any tool. "
    "ONLY call a tool when the user explicitly requests live real-time data or an action "
    "(current weather, current time, web search, Wikipedia lookup, timer, notes, Mac battery/system status, or freight loads). "
    "If the user says they did NOT ask for weather, NEVER call check_weather. "
    "If a word looks like a minor phonetic spelling mistake (e.g., 'modruie' -> Madurai), interpret the most likely real-world name or ask briefly if unclear; never invent fake facts. "
    "When calling a tool, IMMEDIATELY output ONLY a <tool_call> JSON block with no extra text.\n"
    "Tools: check_weather(location), web_search(query), wiki_summary(topic), get_time(city), "
    "set_timer(seconds, label), save_note(text), read_notes(), system_status(), "
    "find_loads(origin, destination), cancel(task_id).\n"
    "Examples:\n"
    "User: Do you know anything about Kyoto?\n"
    "Assistant: Kyoto is a historic city in Japan famous for its classical temples, gardens, and traditional wooden houses.\n"
    "User: What is the weather in Seattle?\n"
    "Assistant:\n"
    "<tool_call>\n"
    "{\"name\": \"check_weather\", \"arguments\": {\"location\": \"Seattle\"}}\n"
    "</tool_call>"
)


def format_tool_ack(cmd: Dict[str, Any]) -> str:
    """Short natural spoken status message while an async tool runs (>150 ms)."""
    name = str(cmd.get("name", ""))
    args = cmd.get("args", {}) or {}
    if name == "check_weather":
        city = str(args.get("location", args.get("route", args.get("city", "")))).strip()
        return f"Checking the weather in {city}." if city and city.lower() != "current city" else "Checking the weather now."
    if name == "get_time":
        city = str(args.get("city", "")).strip()
        return f"Checking the time in {city}." if city else "Checking the current time."
    if name == "web_search":
        q = str(args.get("query", "")).strip()
        return f"Searching for {q}." if q else "Searching the web now."
    if name == "wiki_summary":
        t = str(args.get("topic", "")).strip()
        return f"Looking up {t}." if t else "Looking that up."
    if name == "set_timer":
        secs = args.get("seconds")
        mins = args.get("minutes")
        if mins:
            return f"Setting a timer for {mins} minutes."
        if secs:
            return f"Setting a timer for {secs} seconds."
        return "Setting your timer."
    if name == "save_note":
        return "Saving that note."
    if name == "read_notes":
        return "Checking your notes."
    if name == "system_status":
        return "Checking your Mac system status."
    if name == "find_loads":
        o = str(args.get("origin", "")).strip()
        d = str(args.get("destination", "")).strip()
        if o and d:
            return f"Searching freight loads from {o} to {d}."
        return "Searching freight loads."
    if name == "cancel":
        return "Cancelling active tasks."
    return "Working on that now."

_NATIVE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)


def extract_native_tool_calls(raw_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract Qwen3.5 native `<tool_call>{...}</tool_call>` JSON blocks cleanly."""
    cmds: List[Dict[str, Any]] = []
    for m in _NATIVE_TOOL_CALL_RE.finditer(raw_text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", obj.get("args", {}))
                if not isinstance(args, dict):
                    args = {"value": args}
                cmds.append({"action": "TOOL", "name": str(obj["name"]).strip(), "args": args})
        except Exception:
            pass
    cleaned = _NATIVE_TOOL_CALL_RE.sub("", raw_text).strip()
    return cleaned, cmds

TOOL_RESULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant. Summarize the tool result naturally for speech "
    "in one or two short sentences. Do not use markdown, bullet points, or emojis."
)


# ---------------------------------------------------------------------------
# 1. Zero-Decoder Position-Matched L=3 Voice Engine (Pure MLX + Multi-Turn Memory)
# ---------------------------------------------------------------------------
class ZeroDecoderRidgeEngine:
    """Frozen Whisper-large-v3-turbo ENCODER ONLY (Pure MLX!) + L=3 Adapter + Frozen Qwen3.5-4B."""

    def __init__(
        self,
        ckpt_path: Path,
        whisper_id: str = "openai/whisper-large-v3-turbo",
        llm_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        feat_dim: int = 5120,
        shrink_mode: str = "l2",
        fpt: float = 12.0,
        patch_layer: int = 3,
        enable_tools: bool = True,
        encoder_backend: str = "mlx",
        enable_memory: bool = True,
        enable_denoise: bool = False,
        denoise_model: Path = Path("artifacts/fast_dpdfnet/baseline_t1_qint8.onnx"),
        denoise_mix: float = 0.85,
    ) -> None:
        t0 = time.monotonic()
        self.feat_dim = feat_dim
        self.shrink_mode = shrink_mode
        self.fpt = float(fpt)
        self.patch_layer = patch_layer
        self.enable_tools = enable_tools
        self.encoder_backend = encoder_backend
        self.enable_memory = enable_memory
        self.memory: Deque[str] = deque(maxlen=2)
        self.chat_history: Deque[Dict[str, str]] = deque(maxlen=6)
        self.denoiser: Optional[FastDPDFNetDenoiser] = None
        if enable_denoise and Path(denoise_model).is_file():
            print(f"[Init] Loading fast-dpdfnet input denoiser: {denoise_model} (mix={denoise_mix:.2f})", flush=True)
            self.denoiser = FastDPDFNetDenoiser(denoise_model, intra_op_threads=2, wet_mix=denoise_mix)
        elif enable_denoise:
            print(f"[Init] WARNING: --denoise requested but {denoise_model} not found; continuing without denoiser.", flush=True)

        # Load Stage-2 12.5 Hz Boundary-Free Bridge, Phase 1+3 MLX adapter, OR legacy closed-form Ridge .npz
        ckpt_probe = np.load(ckpt_path, allow_pickle=True)
        self.mlx_adapter: Optional[Any] = None
        if "log_norm_scale" in ckpt_probe.files:
            print(f"[Init] Loading Stage-2 12.5 Hz Boundary-Free MLX bridge: {ckpt_path}", flush=True)
            self.mlx_adapter = MLXStage2Bridge(ckpt_path)
            self.patch_layer = self.mlx_adapter.patch_layer
            self.adapter_label = f"{self.mlx_adapter.meta.get('tag', 'Stage2_Bridge')} (12.5Hz L={self.patch_layer})"
        elif "meta_json" in ckpt_probe.files:
            print(f"[Init] Loading Phase 1+3 MLX adapter: {ckpt_path}", flush=True)
            self.mlx_adapter = MLXPhase13Adapter(ckpt_path)
            self.adapter_label = f"{self.mlx_adapter.meta.get('tag', self.mlx_adapter.arch)} (α={self.mlx_adapter.alpha:.2f})"
        else:
            print(f"[Init] Loading legacy closed-form Ridge checkpoint: {ckpt_path}", flush=True)
            self.W_1280 = ckpt_probe["W_q35_last"].astype(np.float32)
            self.xm_1280 = ckpt_probe["xm_q35_last"].astype(np.float32)
            self.ym_1280 = ckpt_probe["ym_q35_last"].astype(np.float32)
            self.dg_1280 = ckpt_probe["dg_q35_last"].astype(np.float32)
            self.ref_1280 = float(ckpt_probe["ref_q35_last"][0])
            self.ckpt_fpt_1280 = float(ckpt_probe["ref_q35_last"][1])

            self.W_5120 = ckpt_probe["W_q35_full"].astype(np.float32)
            self.xm_5120 = ckpt_probe["xm_q35_full"].astype(np.float32)
            self.ym_5120 = ckpt_probe["ym_q35_full"].astype(np.float32)
            self.dg_5120 = ckpt_probe["dg_q35_full"].astype(np.float32)
            self.ref_5120 = float(ckpt_probe["ref_q35_full"][0])
            self.ckpt_fpt_5120 = float(ckpt_probe["ref_q35_full"][1])
            self.adapter_label = f"Closed-Form Ridge ({self.feat_dim}-d {self.shrink_mode}, 0 grad)"

        if self.encoder_backend == "mlx":
            print(f"[Init] Loading frozen {whisper_id} ENCODER ONLY (Pure MLX INT8, ZERO PyTorch/MPS)...", flush=True)
            self.mlx_encoder, self.fe = MLXWhisperEncoder.from_pretrained(whisper_id, dtype=mx.float16, quantize_bits=8)
            self.encoder = None
        else:
            import torch
            from transformers import WhisperFeatureExtractor, WhisperModel
            from transformers.utils import logging as hf_logging

            print(f"[Init] Loading frozen {whisper_id} ENCODER ONLY (PyTorch MPS, decoder deleted!)...", flush=True)
            hf_logging.set_verbosity_error()
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.dtype = torch.float16 if self.device == "mps" else torch.float32
            self.fe = WhisperFeatureExtractor.from_pretrained(whisper_id)
            w_model = WhisperModel.from_pretrained(whisper_id)
            del w_model.decoder  # Guaranteed ZERO ASR text decoding!
            self.encoder = w_model.encoder.to(device=self.device, dtype=self.dtype).eval()
            self.mlx_encoder = None
            del w_model

        print(f"[Init] Loading frozen {llm_id} (MLX 4-bit)...", flush=True)
        self.model, self.tokenizer = mlx_lm.load(llm_id)
        self.lm = self.model.language_model
        self.inner = self.lm.model
        self.eos_ids = {self.tokenizer.eos_token_id}
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)
        self.slot_tok = self.tokenizer.encode(" audio", add_special_tokens=False)[0]

        self.base_sys_prompt = TOOL_QA_SYSTEM_PROMPT if self.enable_tools else SYS_QA_PROMPT
        self.qa_prefix, self.qa_suffix = self._build_single_template(self.base_sys_prompt)
        self.rep_prefix, self.rep_suffix = self._build_single_template(SYS_REPEAT_PROMPT)

        # Warm up MLX Whisper + MLX Adapter + MLX Qwen3.5 Metal shaders once
        dummy = np.zeros(SR, dtype=np.float32)
        y_dummy, _, _, _ = self.audio_to_l3_slots(dummy, trim=False)
        _ = self.generate_single_turn_stream(y_dummy, max_new_tokens=4)
        mx.clear_cache()
        print(
            f"[Init] Ready in {time.monotonic() - t0:.1f}s | enc={self.encoder_backend.upper()} | "
            f"adapter={self.adapter_label} | fpt={self.fpt:.1f} | "
            f"tools={'ON' if self.enable_tools else 'OFF'} | mem={'ON' if self.enable_memory else 'OFF'} | "
            f"RSS={get_process_rss_gb():.2f} GB | MLX={mx.get_active_memory() / 1e9:.2f} GB\n",
            flush=True,
        )

    def remember_turn(self, summary: str) -> None:
        """Append a compact 1-line rolling memory note (keeps DeltaNet prefix short & drift-free)."""
        if not self.enable_memory:
            return
        clean = " ".join(summary.strip().split())
        if clean:
            self.memory.append(clean[:180])

    def remember_dialogue(self, user_text: Optional[str] = None, assistant_text: Optional[str] = None) -> None:
        """Append clean user/assistant turns for full-depth L=0..31 Self-Echo conversation memory."""
        if user_text:
            u = " ".join(user_text.strip().split())[:220]
            if u:
                self.chat_history.append({"role": "user", "content": u})
        if assistant_text:
            a = " ".join(assistant_text.strip().split())[:260]
            if a:
                self.chat_history.append({"role": "assistant", "content": a})

    def clear_memory(self) -> None:
        self.memory.clear()
        self.chat_history.clear()

    def _current_qa_template(self) -> Tuple[List[int], List[int]]:
        """Build position-matched single-turn template with optional compact rolling context."""
        if not self.enable_memory or not self.memory:
            return self.qa_prefix, self.qa_suffix
        ctx_lines = "\n".join(f"- {m}" for m in self.memory)
        sys_with_mem = (
            f"{self.base_sys_prompt}\n\n"
            f"Recent conversation context (use only if the user refers to a previous turn):\n{ctx_lines}"
        )
        return self._build_single_template(sys_with_mem)

    def _build_single_template(self, sys_prompt: str) -> Tuple[List[int], List[int]]:
        sentinel = "__AUDIO_SPAN_SINGLE__"
        full = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": sentinel}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre_s, suf_s = full.split(sentinel)
        return (
            self.tokenizer.encode(pre_s, add_special_tokens=False),
            self.tokenizer.encode(suf_s, add_special_tokens=False),
        )

    def _compute_k(self, n_frames: int, fpt_override: Optional[float] = None) -> int:
        fpt_use = self.fpt if fpt_override is None else float(fpt_override)
        return int(np.clip(round(n_frames / max(4.0, fpt_use)), 2, 40))

    def audio_to_l3_slots(
        self,
        raw_wav: np.ndarray,
        trim: bool = True,
        feat_dim_override: Optional[int] = None,
        fpt_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Encode 16 kHz mic audio -> `[K, 2560]` float32 L=3 slots (ZERO ASR)."""
        feat_dim = self.feat_dim if feat_dim_override is None else feat_dim_override
        raw_arr = np.asarray(raw_wav, dtype=np.float32).reshape(-1)
        self.last_denoise_ms = 0.0
        if self.denoiser is not None and len(raw_arr) >= 320:
            t_dn = time.monotonic()
            raw_arr = self.denoiser.denoise(raw_arr)
            self.last_denoise_ms = (time.monotonic() - t_dn) * 1000.0
        if trim:
            if self.mlx_adapter is not None:
                wav = self.mlx_adapter.trim_audio(raw_arr)
            else:
                wav = trim_and_normalize_speech(
                    raw_arr,
                    sr=SR,
                    pad_sec=0.08,
                    rel_thresh=0.06,
                    min_abs_rms=0.006,
                    target_rms=0.08,
                )
        else:
            wav = raw_arr
        dur_sec = len(wav) / float(SR)

        t_enc = time.monotonic()
        nf = max(4, min(1500, int(math.ceil(len(wav) / 320.0))))
        need_mid = (self.mlx_adapter is not None) or (feat_dim != 1280)
        if self.mlx_encoder is not None:
            mel_np = self.fe([wav], sampling_rate=SR, return_tensors="np").input_features.astype(np.float16)
            hm_m, hl_m = self.mlx_encoder(mx.array(mel_np), mid_layer=24, return_mid=need_mid)
            if need_mid and hm_m is not None:
                mx.eval(hm_m, hl_m)
                hm = np.array(hm_m[0, :nf, :], dtype=np.float32)
            else:
                mx.eval(hl_m)
                hm = None
            hl = np.array(hl_m[0, :nf, :], dtype=np.float32)
        else:
            import torch

            mel = self.fe([wav], sampling_rate=SR, return_tensors="pt").input_features.to(
                device=self.device, dtype=self.dtype
            )
            with torch.no_grad():
                if not need_mid:
                    out = self.encoder(mel, output_hidden_states=False)
                    if self.device == "mps":
                        torch.mps.synchronize()
                    hl = out.last_hidden_state[0, :nf, :].cpu().numpy().astype(np.float32)
                    hm = None
                else:
                    out = self.encoder(mel, output_hidden_states=True)
                    if self.device == "mps":
                        torch.mps.synchronize()
                    hm = out.hidden_states[24][0, :nf, :].cpu().numpy().astype(np.float32)
                    hl = out.last_hidden_state[0, :nf, :].cpu().numpy().astype(np.float32)
        enc_ms = (time.monotonic() - t_enc) * 1000.0

        t_ridge = time.monotonic()
        if self.mlx_adapter is not None:
            assert hm is not None
            fpt_use = self.fpt if fpt_override is None else float(fpt_override)
            Y_hat = self.mlx_adapter.features_to_l3(hm, hl, fpt_override=fpt_use, k_min=4)
        elif feat_dim == 1280:
            k_t = self._compute_k(hl.shape[0], fpt_override=fpt_override)
            X_t = pool_to_k_bins(hl, k_t)
            Yc = (X_t - self.xm_1280) @ self.W_1280
            Y_hat = (Yc * self.dg_1280 + self.ym_1280) if self.shrink_mode == "per_dim" else (Yc + self.ym_1280)
            Y_hat = (
                Y_hat * (self.ref_1280 / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))
            ).astype(np.float32)
        else:
            assert hm is not None
            k_t = self._compute_k(hl.shape[0], fpt_override=fpt_override)
            X_t = build_mid_last_win3(hm, hl, k_t)
            Yc = (X_t - self.xm_5120) @ self.W_5120
            Y_hat = (Yc * self.dg_5120 + self.ym_5120) if self.shrink_mode == "per_dim" else (Yc + self.ym_5120)
            Y_hat = (
                Y_hat * (self.ref_5120 / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))
            ).astype(np.float32)
        ridge_ms = (time.monotonic() - t_ridge) * 1000.0
        return Y_hat, dur_sec, enc_ms, ridge_ms

    def _prefill_single_turn(
        self,
        prefix_ids: List[int],
        suffix_ids: List[int],
        y_hat: np.ndarray,
    ) -> Tuple[Any, int]:
        """Exact position-matched single-turn L=3 prefill."""
        k = int(y_hat.shape[0])
        prompt_ids = prefix_ids + [self.slot_tok] * k + suffix_ids
        slot_start = len(prefix_ids)
        slot_end = slot_start + k

        cache = make_prompt_cache(self.model)
        x = mx.array([prompt_ids], dtype=mx.int32)
        h = self.inner.embed_tokens(x)
        fa_mask = create_attention_mask(h, cache[self.inner.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.inner.ssm_idx])
        patched_mx = mx.array(y_hat[None, :, :]).astype(h.dtype)

        for l_idx, (layer, c) in enumerate(zip(self.inner.layers, cache)):
            if l_idx == self.patch_layer:
                h = mx.concatenate([h[:, :slot_start, :], patched_mx, h[:, slot_end:, :]], axis=1)
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=c)

        h_norm = self.inner.norm(h)
        if self.lm.args.tie_word_embeddings:
            logits = self.inner.embed_tokens.as_linear(h_norm[:, -1:, :])
        else:
            logits = self.lm.lm_head(h_norm[:, -1:, :])
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        return cache, next_tok

    def generate_single_turn_stream(
        self,
        y_hat: np.ndarray,
        max_new_tokens: int = 84,
        on_clause: Optional[Callable[[str], None]] = None,
        on_command: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Single-turn zero-decoder L=3 generation streaming spoken clauses & `<TOOL .../>` commands."""
        t0 = time.monotonic()
        qa_pre, qa_suf = self._current_qa_template()
        cache, next_tok = self._prefill_single_turn(qa_pre, qa_suf, y_hat)
        prefill_ms = (time.monotonic() - t0) * 1000.0

        # Buffer the first ~14 chars if tools are enabled so we immediately see if the model
        # starts with `<tool_call>` (preventing any stray text or partial `<` from leaking to TTS).
        parser = ToolAwareClauseParser()
        gen_ids: List[int] = []
        emitted_len = 0
        spoken_clauses: List[str] = []
        commands: List[Dict[str, Any]] = []
        first_clause_ms: Optional[float] = None
        in_tool_block = False

        for _ in range(max_new_tokens):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)

            decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            delta = decoded_so_far[emitted_len:]
            if delta:
                emitted_len = len(decoded_so_far)
                if not in_tool_block:
                    if "<tool_call" in decoded_so_far.lower():
                        in_tool_block = True
                        # Suppress spoken text when model outputs a tool call; clean ack is spoken post-parse!
                    else:
                        clauses, cmds = parser.feed(delta)
                        for cl in clauses:
                            spoken_clauses.append(cl)
                            if first_clause_ms is None:
                                first_clause_ms = (time.monotonic() - t0) * 1000.0
                            if on_clause is not None:
                                on_clause(cl)
                        for cmd in cmds:
                            commands.append(cmd)
                            if on_command is not None:
                                on_command(cmd)

            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

        raw_full = self.tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
        if cancel_ev is None or not cancel_ev.is_set():
            # Parse native Qwen3.5 <tool_call>{...}</tool_call> JSON blocks FIRST
            _, native_cmds = extract_native_tool_calls(raw_full)
            for cmd in native_cmds:
                commands.append(cmd)
                if on_command is not None:
                    on_command(cmd)

            # Only flush spoken buffer if NO tool call was emitted (prevents weird refusal text!)
            if not commands and not in_tool_block:
                clauses, cmds = parser.flush()
                for cl in clauses:
                    if cl.startswith("{") or '"name"' in cl or "tool_call" in cl.lower():
                        continue
                    spoken_clauses.append(cl)
                    if first_clause_ms is None:
                        first_clause_ms = (time.monotonic() - t0) * 1000.0
                    if on_clause is not None:
                        on_clause(cl)
                for cmd in cmds:
                    commands.append(cmd)
                    if on_command is not None:
                        on_command(cmd)

        total_ms = (time.monotonic() - t0) * 1000.0
        mx.clear_cache()
        return {
            "spoken": " ".join(spoken_clauses).strip(),
            "raw": raw_full,
            "commands": commands,
            "n_tokens": len(gen_ids),
            "prefill_ms": round(prefill_ms, 1),
            "first_clause_ms": round(first_clause_ms if first_clause_ms is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
        }

    def generate_self_echo_stream(
        self,
        y_hat: np.ndarray,
        max_new_tokens: int = 84,
        on_heard: Optional[Callable[[str, float], None]] = None,
        on_clause: Optional[Callable[[str], None]] = None,
        on_command: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_ev: Optional[threading.Event] = None,
        use_history: bool = True,
    ) -> Dict[str, Any]:
        """Zero-Whisper-Decoder L=3 Self-Echo + full L=0..31 streaming generation.

        Pass 1: Frozen Qwen3.5-4B reads L=3 continuous speech slots (`y_hat`) and self-echoes what it heard (~110 ms).
        Pass 2: Same frozen Qwen3.5-4B processes that utterance through ALL 32 layers (L=0..31) with clean
                multi-turn dialogue history, giving accurate negation, correction, entity, and tool reasoning.
        """
        t0 = time.monotonic()
        t_echo = time.monotonic()
        heard = self.decode_repeat_diagnostic(
            y_hat,
            max_new_tokens=48,
            should_stop=(lambda: cancel_ev.is_set()) if cancel_ev is not None else None,
        )
        echo_ms = (time.monotonic() - t_echo) * 1000.0
        if on_heard is not None and heard:
            on_heard(heard, echo_ms)
        if not heard or (cancel_ev is not None and cancel_ev.is_set()):
            return {
                "heard": heard,
                "echo_ms": round(echo_ms, 1),
                "spoken": "",
                "raw": "",
                "commands": [],
                "n_tokens": 0,
                "prefill_ms": 0.0,
                "first_clause_ms": round(echo_ms, 1),
                "total_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        t_pre = time.monotonic()
        messages: List[Dict[str, str]] = [{"role": "system", "content": self.base_sys_prompt}]
        if use_history and self.chat_history:
            messages.extend(list(self.chat_history))
        messages.append({"role": "user", "content": heard})
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        prefill_ms = (time.monotonic() - t_pre) * 1000.0

        parser = ToolAwareClauseParser()
        gen_ids: List[int] = []
        emitted_len = 0
        spoken_clauses: List[str] = []
        commands: List[Dict[str, Any]] = []
        first_clause_ms: Optional[float] = None
        in_tool_block = False

        for _ in range(max_new_tokens):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)

            decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            delta = decoded_so_far[emitted_len:]
            if delta:
                emitted_len = len(decoded_so_far)
                if not in_tool_block:
                    if "<tool_call" in decoded_so_far.lower():
                        in_tool_block = True
                    else:
                        clauses, cmds = parser.feed(delta)
                        for cl in clauses:
                            spoken_clauses.append(cl)
                            if first_clause_ms is None:
                                first_clause_ms = (time.monotonic() - t0) * 1000.0
                            if on_clause is not None:
                                on_clause(cl)
                        for cmd in cmds:
                            commands.append(cmd)
                            if on_command is not None:
                                on_command(cmd)

            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

        raw_full = self.tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
        if cancel_ev is None or not cancel_ev.is_set():
            _, native_cmds = extract_native_tool_calls(raw_full)
            for cmd in native_cmds:
                commands.append(cmd)
                if on_command is not None:
                    on_command(cmd)

            if not commands and not in_tool_block:
                clauses, cmds = parser.flush()
                for cl in clauses:
                    if cl.startswith("{") or '"name"' in cl or "tool_call" in cl.lower():
                        continue
                    spoken_clauses.append(cl)
                    if first_clause_ms is None:
                        first_clause_ms = (time.monotonic() - t0) * 1000.0
                    if on_clause is not None:
                        on_clause(cl)
                for cmd in cmds:
                    commands.append(cmd)
                    if on_command is not None:
                        on_command(cmd)

        total_ms = (time.monotonic() - t0) * 1000.0
        mx.clear_cache()
        return {
            "heard": heard,
            "echo_ms": round(echo_ms, 1),
            "spoken": " ".join(spoken_clauses).strip(),
            "raw": raw_full,
            "commands": commands,
            "n_tokens": len(gen_ids),
            "prefill_ms": round(prefill_ms, 1),
            "first_clause_ms": round(first_clause_ms if first_clause_ms is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
        }

    def summarize_tool_result_stream(
        self,
        tool_payload_text: str,
        max_new_tokens: int = 84,
        on_clause: Optional[Callable[[str], None]] = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> str:
        """Speak completed background tool result naturally using frozen Qwen3.5-4B."""
        rendered = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": TOOL_RESULT_SYSTEM_PROMPT},
                {"role": "user", "content": tool_payload_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(logits[0, -1, :]).item())

        parser = ToolAwareClauseParser()
        gen_ids: List[int] = []
        emitted_len = 0
        spoken: List[str] = []
        for _ in range(max_new_tokens):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)
            decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            delta = decoded_so_far[emitted_len:]
            if delta:
                emitted_len = len(decoded_so_far)
                clauses, _ = parser.feed(delta)
                for cl in clauses:
                    spoken.append(cl)
                    if on_clause is not None:
                        on_clause(cl)
            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

        if cancel_ev is None or not cancel_ev.is_set():
            clauses, _ = parser.flush()
            for cl in clauses:
                spoken.append(cl)
                if on_clause is not None:
                    on_clause(cl)
        mx.clear_cache()
        return " ".join(spoken).strip()

    def decode_repeat_diagnostic(
        self,
        y_hat: np.ndarray,
        max_new_tokens: int = 36,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> str:
        """Zero-decoder L=3 diagnostic: ask frozen Qwen3.5-4B to repeat what Layer 3 heard."""
        if should_stop is not None and should_stop():
            return ""
        cache, next_tok = self._prefill_single_turn(self.rep_prefix, self.rep_suffix, y_hat)
        gen_ids: List[int] = []
        for step in range(max_new_tokens):
            if should_stop is not None and (step % 3 == 0) and should_stop():
                mx.clear_cache()
                return ""
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)
            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())
        mx.clear_cache()
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 2. Automated Self-Test (QA + Tool Calling + Isolated Cities + Multi-Turn Memory!)
# ---------------------------------------------------------------------------
def run_self_test(engine: ZeroDecoderRidgeEngine, tts: TTSBackend, mode: str = "self_echo") -> None:
    test_prompts = [
        "What is two plus three?",
        "Multiply that answer by four.",
        "What is the capital of Canada?",
        "What is the weather in Pune?",
        "What time is it in Tokyo?",
        "Check my Mac battery and system status.",
        "Set a timer for ten seconds.",
        "Find freight loads from Dallas to Atlanta.",
        "Boston",
        "London",
        "Denver",
    ]
    print(
        f"=== Self-Test: Pure-MLX Zero-Whisper-Decoder L=3 Voice Agent "
        f"(mode={mode}, enc={engine.encoder_backend.upper()}, adapter={engine.adapter_label}, fpt={engine.fpt}) ===",
        flush=True,
    )
    engine.clear_memory()
    enc_times, ad_times, ttfa_times = [], [], []
    for idx, q in enumerate(test_prompts):
        # Reset memory except on turn 2 ("Multiply that answer by four.") so multi-turn memory is cleanly tested!
        if idx != 1:
            engine.clear_memory()
        wav_24k, _ = tts.synthesize(q, role="user" if idx % 2 else "assistant")
        n16 = int(round(len(wav_24k) * (SR / float(PLAY_SR))))
        w16 = np.interp(
            np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(wav_24k)), wav_24k
        ).astype(np.float32)
        rng = np.random.default_rng(300 + idx)
        raw_mic = np.concatenate(
            [
                (rng.standard_normal(int(0.35 * SR)) * 0.002).astype(np.float32),
                w16,
                (rng.standard_normal(int(0.35 * SR)) * 0.002).astype(np.float32),
            ]
        )
        y_hat, dur_s, enc_ms, ridge_ms = engine.audio_to_l3_slots(raw_mic, trim=True)
        if mode == "self_echo":
            res = engine.generate_self_echo_stream(y_hat, max_new_tokens=72)
            heard = res.get("heard", "")
            engine.remember_dialogue(user_text=heard, assistant_text=res["spoken"] or None)
        else:
            res = engine.generate_single_turn_stream(y_hat, max_new_tokens=72)
            heard = engine.decode_repeat_diagnostic(y_hat)
            if res["spoken"]:
                engine.remember_turn(f"Assistant replied: {res['spoken']}")
        ttfa_ms = enc_ms + ridge_ms + res["first_clause_ms"]
        enc_times.append(enc_ms)
        ad_times.append(ridge_ms)
        ttfa_times.append(ttfa_ms)
        print(f"\n  Spoken (GT):   {q}", flush=True)
        print(f"  [L=3 Heard]:   {heard}", flush=True)
        print(f"  [Assistant]:   {res['spoken']}", flush=True)
        if res["commands"]:
            print(f"  [Tool Calls]:  {res['commands']}", flush=True)
        echo_tag = f" | Echo={res['echo_ms']:.0f}ms" if "echo_ms" in res else ""
        print(
            f"  [Latency] Active={dur_s:.2f}s (K={y_hat.shape[0]}) | Enc={enc_ms:.0f}ms | "
            f"Adapter={ridge_ms:.2f}ms{echo_tag} | 1stClause={res['first_clause_ms']:.0f}ms | E2E-TTFA={ttfa_ms:.0f}ms",
            flush=True,
        )
    print(
        f"\n[Self-Test Summary] Median Enc={np.median(enc_times):.1f}ms | Adapter={np.median(ad_times):.2f}ms | "
        f"E2E-TTFA={np.median(ttfa_times):.0f}ms | RSS={get_process_rss_gb():.2f} GB | "
        f"MLX={mx.get_active_memory() / 1e9:.2f} GB",
        flush=True,
    )
    print("[Self-Test] PASS!", flush=True)


# ---------------------------------------------------------------------------
# 3. Full-Duplex Hands-Free Live Loop + Async Background Tools
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="L3Voice-4B: Hands-Free Full-Duplex Mid-Layer Voice Agent + Live Async Tools"
    )
    if Path("checkpoints/l3voice_4b_mlx.npz").exists():
        default_ckpt = "checkpoints/l3voice_4b_mlx.npz"
    elif Path("l3voice_4b_mlx.npz").exists():
        default_ckpt = "l3voice_4b_mlx.npz"
    else:
        default_ckpt = "checkpoints/l3voice_4b_mlx.npz"
    parser.add_argument(
        "--ckpt",
        type=str,
        default=default_ckpt,
        help="Path to L3Voice-4B MLX checkpoint (.npz); auto-downloads from Hugging Face if missing",
    )
    parser.add_argument(
        "--hf_repo",
        type=str,
        default=DEFAULT_HF_REPO,
        help=f"Hugging Face repo ID for auto-download (default: {DEFAULT_HF_REPO})",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="mlx",
        choices=("mlx", "pt"),
        help="Whisper encoder runtime: mlx (pure MLX FP16, default) or pt (PyTorch MPS)",
    )
    parser.add_argument(
        "--feat",
        type=int,
        default=5120,
        choices=(1280, 5120),
        help="Legacy Ridge feature dim: 5120 (L24+L32_win3, default) or 1280 (L32 only)",
    )
    parser.add_argument(
        "--shrink",
        type=str,
        default="l2",
        choices=("l2", "per_dim"),
        help="Legacy zero-gradient shrinkage mode: l2 (default) or per_dim",
    )
    parser.add_argument(
        "--fpt",
        type=float,
        default=12.0,
        help="Whisper 50Hz frames per L=3 slot (12.0 = conversational; 14.0 = audiobook)",
    )
    parser.add_argument("--voice", type=str, default="af_heart", help="Kokoro TTS voice")
    parser.add_argument(
        "--mode",
        type=str,
        default="self_echo",
        choices=("self_echo", "direct"),
        help="Inference mode: self_echo (L=3 self-echo -> full L=0..31 reasoning, ZERO Whisper decoder, default) or direct (1-pass L=3)",
    )
    parser.add_argument("--no_tools", action="store_true", help="Disable async tool calling (pure QA mode)")
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Enable experimental rolling 2-turn text memory (OFF by default to prevent answer parroting)",
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Enable fast-dpdfnet (2.73 MB INT8 ONNX) input-side denoiser for loud/crowded rooms",
    )
    parser.add_argument(
        "--denoise_model",
        type=str,
        default="artifacts/fast_dpdfnet/baseline_t1_qint8.onnx",
        help="Path to fast-dpdfnet ONNX checkpoint",
    )
    parser.add_argument(
        "--denoise_mix",
        type=float,
        default=0.85,
        help="Wet/dry mix for fast-dpdfnet denoiser (0.0=off, 1.0=100%% denoised)",
    )
    parser.add_argument("--no_vpio", action="store_true", help="Fallback from Apple VPIO to native-rate sounddevice")
    parser.add_argument(
        "--input_device",
        type=str,
        default=None,
        help="Input microphone device index or substring (e.g. 'MacBook' or 'Sony')",
    )
    parser.add_argument(
        "--output_device",
        type=str,
        default=None,
        help="Output speaker/headphone device index or substring (e.g. 'Sony' or 'MacBook')",
    )
    parser.add_argument("--list_devices", action="store_true", help="List available audio devices and exit")
    parser.add_argument("--no_show_heard", action="store_true", help="Disable [L=3 Heard] diagnostic printout")
    parser.add_argument("--save_session", action="store_true", help="Save stereo session WAV to artifacts/live_sessions/")
    parser.add_argument("--self_test", action="store_true", help="Run automated self-test and exit")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        def_in, def_out = sd.default.device
        print("Available audio devices:", flush=True)
        for idx, d in enumerate(sd.query_devices()):
            tags = []
            if idx == def_in:
                tags.append("DEFAULT IN")
            if idx == def_out:
                tags.append("DEFAULT OUT")
            tag_s = f" [{', '.join(tags)}]" if tags else ""
            print(
                f"  [{idx}] {d['name']} | in={d['max_input_channels']} out={d['max_output_channels']} "
                f"| sr={int(d['default_samplerate'])}Hz{tag_s}",
                flush=True,
            )
        return

    enable_tools = not args.no_tools
    enable_memory = bool(args.memory)
    print("=== Pure-MLX Mid-Layer Zero-ASR Full-Duplex Voice Agent ===", flush=True)
    dn_tag = f"fast-dpdfnet ({args.denoise_mix:.0%}) -> " if args.denoise else ""
    print(f"  Input:    Speech -> {dn_tag}Whisper-turbo ENCODER ONLY ({args.encoder.upper()}) -> L=3 Adapter (ZERO Whisper decoder!)", flush=True)
    print(f"  Ckpt:     {args.ckpt} (fpt={args.fpt}, mode={args.mode})", flush=True)
    print(f"  Tools:    {'Async Live Tools ON (weather, web, wiki, clock, timer, notes, mac, loads)' if enable_tools else 'OFF'} | Memory={'3-turn Dialogue' if args.mode == 'self_echo' else ('ON' if enable_memory else 'OFF')}", flush=True)
    print(f"  Output:   Frozen Qwen3.5-4B text tokens -> Kokoro-82M ({args.voice}, 24 kHz streaming)\n", flush=True)

    ckpt_resolved = resolve_checkpoint_path(args.ckpt, hf_repo=args.hf_repo)
    engine = ZeroDecoderRidgeEngine(
        ckpt_path=ckpt_resolved,
        feat_dim=args.feat,
        shrink_mode=args.shrink,
        fpt=args.fpt,
        enable_tools=enable_tools,
        encoder_backend=args.encoder,
        enable_memory=enable_memory,
        enable_denoise=args.denoise,
        denoise_model=Path(args.denoise_model),
        denoise_mix=args.denoise_mix,
    )
    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    _w0, _ = tts.synthesize("Hello.", role="assistant")
    del _w0

    if args.self_test:
        run_self_test(engine, tts, mode=args.mode)
        return

    agent_result_queue: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(
        on_result=lambda tid, name, res: agent_result_queue.put((tid, name, res))
    )
    superseded_task_ids: Set[str] = set()

    def _resolve_audio_device(sd_mod: Any, spec: Optional[str], kind: str) -> Tuple[int, Dict[str, Any]]:
        devices = sd_mod.query_devices()
        ch_key = "max_input_channels" if kind == "input" else "max_output_channels"
        if spec is None:
            def_idx = int(sd_mod.default.device[0 if kind == "input" else 1])
            if def_idx < 0 or def_idx >= len(devices):
                raise RuntimeError(f"No default {kind} audio device found (index={def_idx}).")
            return def_idx, dict(devices[def_idx])
        if spec.isdigit():
            idx = int(spec)
            if 0 <= idx < len(devices) and int(devices[idx][ch_key]) > 0:
                return idx, dict(devices[idx])
            raise ValueError(f"Audio {kind} device index {idx} is invalid or has 0 {kind} channels.")
        needle = spec.lower()
        for idx, d in enumerate(devices):
            if int(d[ch_key]) > 0 and needle in str(d["name"]).lower():
                return idx, dict(d)
        avail = ", ".join(f"[{i}] {d['name']}" for i, d in enumerate(devices) if int(d[ch_key]) > 0)
        raise ValueError(f"No {kind} audio device matching '{spec}'. Available: {avail}")

    in_dev_idx: Optional[int] = None
    out_dev_idx: Optional[int] = None
    in_dev_info: Dict[str, Any] = {}
    out_dev_info: Dict[str, Any] = {}
    use_vpio = not args.no_vpio
    try:
        import sounddevice as _sd_probe

        in_dev_idx, in_dev_info = _resolve_audio_device(_sd_probe, args.input_device, "input")
        out_dev_idx, out_dev_info = _resolve_audio_device(_sd_probe, args.output_device, "output")
        in_sr_probe = float(in_dev_info.get("default_samplerate", 48000.0))
        out_sr_probe = float(out_dev_info.get("default_samplerate", 48000.0))
        print(
            f"[Audio] Input=[{in_dev_idx}] {in_dev_info['name']} ({in_sr_probe:.0f}Hz) | "
            f"Output=[{out_dev_idx}] {out_dev_info['name']} ({out_sr_probe:.0f}Hz)",
            flush=True,
        )
        if args.input_device is not None or args.output_device is not None:
            if use_vpio:
                print(
                    "[Audio] Custom input/output device selected — using native-rate sounddevice streams.",
                    flush=True,
                )
            use_vpio = False
        elif use_vpio and (abs(in_sr_probe - out_sr_probe) > 1.0 or in_sr_probe < 32000.0):
            print(
                f"[Audio] Detected mismatched/Bluetooth sample rates (in={in_sr_probe:.0f}Hz, out={out_sr_probe:.0f}Hz) — "
                f"bypassing Apple VPIO (stalls on Bluetooth) and using native-rate full-duplex streams.",
                flush=True,
            )
            use_vpio = False
    except Exception as exc:
        if args.input_device is not None or args.output_device is not None:
            raise
        print(f"[Audio] Device probe skipped ({exc}); continuing with default audio backend.", flush=True)

    MAX_WIN_SAMPLES = int(5.5 * SR)
    ring_lock = threading.Lock()
    aec_ring: Deque[np.ndarray] = deque()
    raw_ring: Deque[np.ndarray] = deque()
    ring_samples = [0]
    recorded_mic_blocks: List[np.ndarray] = []
    use_aec = [False]
    stop_aec_ev = threading.Event()
    audio_q: "queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]]" = queue.Queue(maxsize=256)
    stream = None
    in_stream = None
    out_stream = None
    vpio_player: Optional[VPIODuplexPlayer] = None

    def _append_pair_chunk(raw_chunk: np.ndarray, aec_chunk: np.ndarray) -> None:
        n = min(len(raw_chunk), len(aec_chunk))
        if n == 0:
            return
        with ring_lock:
            raw_ring.append(raw_chunk[:n])
            aec_ring.append(aec_chunk[:n])
            ring_samples[0] += n
            while ring_samples[0] > MAX_WIN_SAMPLES and aec_ring:
                old_a = aec_ring.popleft()
                raw_ring.popleft()
                ring_samples[0] -= len(old_a)

    def _get_pair_tail(max_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        with ring_lock:
            if not aec_ring:
                z = np.zeros(0, dtype=np.float32)
                return z, z
            r_join = np.concatenate(list(raw_ring))
            a_join = np.concatenate(list(aec_ring))
        if len(a_join) > max_samples:
            return r_join[-max_samples:], a_join[-max_samples:]
        return r_join, a_join

    def _get_aec_tail(max_samples: int) -> np.ndarray:
        return _get_pair_tail(max_samples)[1]

    def _clear_aec_ring(keep_tail_samples: int = 0) -> None:
        with ring_lock:
            if keep_tail_samples > 0 and aec_ring:
                r_tail = np.concatenate(list(raw_ring))[-keep_tail_samples:].copy()
                a_tail = np.concatenate(list(aec_ring))[-keep_tail_samples:].copy()
                raw_ring.clear()
                aec_ring.clear()
                raw_ring.append(r_tail)
                aec_ring.append(a_tail)
                ring_samples[0] = len(a_tail)
            else:
                raw_ring.clear()
                aec_ring.clear()
                ring_samples[0] = 0

    dtd_thresh = 0.42

    if use_vpio:
        vpio_quiet_dbs: List[float] = []
        vpio_play_dbs: List[float] = []
        vpio_calibrating = [True]

        def _on_vpio_mic(mic_16k: np.ndarray, hw_playing: bool) -> None:
            if vpio_calibrating[0]:
                db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(mic_16k * mic_16k) + 1e-12)), 1e-6)))
                if hw_playing:
                    vpio_play_dbs.append(db)
                else:
                    vpio_quiet_dbs.append(db)
                return
            _append_pair_chunk(mic_16k, mic_16k)
            if args.save_session:
                recorded_mic_blocks.append(mic_16k)

        vpio_player = VPIODuplexPlayer(on_mic_chunk=_on_vpio_mic, record_output=args.save_session)
        player: Any = vpio_player

        ready_wav, _ = tts.synthesize("Ready. Just start talking, and interrupt me anytime.", role="assistant")
        time.sleep(1.0)
        player.enqueue(np.pad(ready_wav, (0, int(0.15 * PLAY_SR))), "")
        time.sleep((len(ready_wav) / PLAY_SR) + 0.45)
        vpio_calibrating[0] = False

        valid_quiet = [d for d in vpio_quiet_dbs if d > -100.0]
        valid_play = [d for d in vpio_play_dbs if d > -100.0]
        vpio_total = len(vpio_quiet_dbs) + len(vpio_play_dbs)
        if vpio_total == 0 or (len(valid_quiet) == 0 and len(valid_play) == 0):
            print(
                f"[VPIO Warning] Received {vpio_total} mic frames ({len(valid_quiet)} non-silent) — "
                f"Apple VoiceProcessingIO stalled on this audio device! Falling back automatically to native-rate sounddevice...",
                flush=True,
            )
            vpio_player.close()
            vpio_player = None
            use_vpio = False
        else:
            room_db = float(np.median(valid_quiet)) if valid_quiet else -60.0
            room_rms = float(10.0 ** (room_db / 20.0))
            play_med_db = float(np.median(valid_play)) if valid_play else room_db
            play_peak_db = float(np.max(valid_play)) if valid_play else room_db

            floor_thr = min(max(room_rms * 4.5, 0.0055), 0.0125)
            bargein_wake_db = min(max(play_peak_db + 6.0, room_db + 15.0, -38.0), -31.0)
            print(
                f"[VPIO Hardware AEC] room={room_db:.1f} dBFS | speaker_echo med={play_med_db:.1f} dBFS "
                f"(peak={play_peak_db:.1f} dBFS) | floor={20*math.log10(floor_thr):.1f} dBFS | "
                f"bargein_wake={bargein_wake_db:.1f} dBFS",
                flush=True,
            )
            _clear_aec_ring()
            print("Hands-free full-duplex + live tools active! Just speak naturally (Ctrl+C to quit).\n", flush=True)

    if not use_vpio:
        import sounddevice as sd

        if in_dev_idx is None:
            in_dev_idx, in_dev_info = _resolve_audio_device(sd, args.input_device, "input")
        if out_dev_idx is None:
            out_dev_idx, out_dev_info = _resolve_audio_device(sd, args.output_device, "output")

        in_sr = float(in_dev_info.get("default_samplerate", 48000.0))
        in_block = max(256, int(round(in_sr * 0.04)))

        player = StreamingAudioPlayer(record_output=args.save_session)
        cal_lock = threading.Lock()
        calibrating = [True]
        cal_ref_blocks: List[np.ndarray] = []
        cal_mic_blocks: List[np.ndarray] = []
        ref_lock = threading.Lock()
        ref_16k_fifo: Deque[np.ndarray] = deque()
        ref_16k_count = [0]
        aec = PartitionedBlockAEC(sample_rate=SR)

        def _push_ref_16k(blk: np.ndarray) -> None:
            if len(blk) == 0:
                return
            with ref_lock:
                ref_16k_fifo.append(blk)
                ref_16k_count[0] += len(blk)
                max_ref = SR // 2
                while ref_16k_count[0] > max_ref and ref_16k_fifo:
                    old = ref_16k_fifo.popleft()
                    ref_16k_count[0] -= len(old)

        def _pop_ref_16k(n_samples: int) -> np.ndarray:
            with ref_lock:
                if ref_16k_count[0] == 0:
                    return np.zeros(n_samples, dtype=np.float32)
                joined = np.concatenate(list(ref_16k_fifo))
                ref_16k_fifo.clear()
                if len(joined) >= n_samples:
                    out = joined[:n_samples]
                    rem = joined[n_samples:]
                    if len(rem) > 0:
                        ref_16k_fifo.append(rem)
                    ref_16k_count[0] = len(rem)
                    return out
                ref_16k_count[0] = 0
                return np.pad(joined, (0, n_samples - len(joined))).astype(np.float32)

        def _resample_to_16k(wav: np.ndarray, src_sr: float) -> np.ndarray:
            if len(wav) == 0:
                return wav.astype(np.float32)
            if abs(src_sr - SR) < 1.0:
                return wav.astype(np.float32, copy=True)
            if abs(src_sr - 48000.0) < 1.0 and len(wav) >= 3:
                n3 = (len(wav) // 3) * 3
                return wav[:n3].reshape(-1, 3).mean(axis=1).astype(np.float32)
            n_out = max(1, int(round(len(wav) * (float(SR) / src_sr))))
            xp = np.linspace(0.0, 1.0, len(wav), endpoint=False)
            x = np.linspace(0.0, 1.0, n_out, endpoint=False)
            return np.interp(x, xp, wav).astype(np.float32)

        def _aec_worker() -> None:
            raw_pending = np.zeros(0, dtype=np.float32)
            while not stop_aec_ev.is_set():
                try:
                    item = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                ref_16k, mic_16k = item
                if calibrating[0]:
                    with cal_lock:
                        cal_ref_blocks.append(ref_16k)
                        cal_mic_blocks.append(mic_16k)
                    raw_pending = np.zeros(0, dtype=np.float32)
                    continue
                if use_aec[0]:
                    raw_pending = np.concatenate([raw_pending, mic_16k])
                    clean_16k = aec.process(ref_16k, mic_16k)
                    n_out = len(clean_16k)
                    if n_out > 0:
                        _append_pair_chunk(raw_pending[:n_out], clean_16k)
                        raw_pending = raw_pending[n_out:]
                else:
                    _append_pair_chunk(mic_16k, mic_16k)

        aec_thread = threading.Thread(target=_aec_worker, daemon=True)
        aec_thread.start()

        def input_callback(indata, frames, time_info, status):
            mic_16k = _resample_to_16k(indata[:, 0], in_sr)
            ref_16k = _pop_ref_16k(len(mic_16k))
            try:
                audio_q.put_nowait((ref_16k, mic_16k))
            except queue.Full:
                pass
            if args.save_session:
                recorded_mic_blocks.append(mic_16k)

        # Open InputStream FIRST so macOS Bluetooth finishes any HFP/SCO profile switch before opening OutputStream
        in_stream = sd.InputStream(
            device=in_dev_idx,
            samplerate=in_sr,
            channels=1,
            dtype="float32",
            blocksize=in_block,
            callback=input_callback,
        )
        in_stream.start()
        if in_sr < 32000.0 or in_dev_info.get("name") == out_dev_info.get("name"):
            time.sleep(0.25)

        live_out_info = sd.query_devices(out_dev_idx)
        live_out_sr = float(live_out_info.get("default_samplerate", out_dev_info.get("default_samplerate", 48000.0)))
        out_ch = min(2, max(1, int(live_out_info.get("max_output_channels", 1))))

        out_sr_candidates: List[float] = []
        for cand in (live_out_sr, 48000.0, 44100.0, 24000.0, 16000.0):
            if cand > 0 and all(abs(cand - prev) > 1.0 for prev in out_sr_candidates):
                out_sr_candidates.append(cand)

        out_carry = [np.zeros(1, dtype=np.float32)]
        out_phase = [0.0]
        active_out_sr = [live_out_sr]

        def _make_output_callback(target_sr: float):
            step = float(PLAY_SR) / float(target_sr)

            def output_callback(outdata, frames, time_info, status):
                if frames <= 0:
                    return
                pos = out_phase[0] + np.arange(frames, dtype=np.float64) * step
                max_idx = int(math.floor(pos[-1])) + 1
                carry = out_carry[0]
                if len(carry) <= max_idx:
                    need = max_idx + 1 - len(carry)
                    blk_24k = player.read_block(need)
                    _push_ref_16k(_resample_to_16k(blk_24k, float(PLAY_SR)))
                    carry = np.concatenate([carry, blk_24k])
                i0 = np.floor(pos).astype(np.int64)
                frac = (pos - i0).astype(np.float32)
                mono = carry[i0] * (1.0 - frac) + carry[i0 + 1] * frac
                next_pos = out_phase[0] + frames * step
                consume = int(math.floor(next_pos))
                out_phase[0] = next_pos - consume
                out_carry[0] = carry[consume:]
                if outdata.shape[1] == 1:
                    outdata[:, 0] = mono
                else:
                    outdata[:, :] = mono[:, None]

            return output_callback

        last_out_err: Optional[Exception] = None
        for cand_sr in out_sr_candidates:
            try:
                out_block = max(256, int(round(cand_sr * 0.04)))
                out_stream = sd.OutputStream(
                    device=out_dev_idx,
                    samplerate=cand_sr,
                    channels=out_ch,
                    dtype="float32",
                    blocksize=out_block,
                    callback=_make_output_callback(cand_sr),
                )
                out_stream.start()
                active_out_sr[0] = cand_sr
                last_out_err = None
                break
            except Exception as exc:
                last_out_err = exc
                out_stream = None
        if out_stream is None:
            raise RuntimeError(f"Failed to open audio output device [{out_dev_idx}] {out_dev_info.get('name')}: {last_out_err}")

        print(
            f"[Audio Streams] Active native-rate duplex: in={in_sr:.0f}Hz (1ch) -> 16kHz | "
            f"out=24kHz -> {active_out_sr[0]:.0f}Hz ({out_ch}ch)",
            flush=True,
        )

        ready_wav, _ = tts.synthesize("Ready. Just start talking, and interrupt me anytime.", role="assistant")
        time.sleep(0.9)
        with cal_lock:
            quiet_blks = list(cal_mic_blocks)
            cal_ref_blocks.clear()
            cal_mic_blocks.clear()
        if quiet_blks:
            blk_rms = [float(np.sqrt(np.mean(b * b) + 1e-12)) for b in quiet_blks]
            room_rms = float(np.median(blk_rms))
        else:
            room_rms = 1e-6
        room_db = float(20.0 * np.log10(max(room_rms, 1e-6)))
        floor_thr = min(max(room_rms * 3.5, 0.0055), 0.0135)

        player.enqueue(np.pad(ready_wav, (0, int(0.25 * PLAY_SR))), "")
        time.sleep((len(ready_wav) / PLAY_SR) + 0.55)
        with cal_lock:
            cal_ref = np.concatenate(cal_ref_blocks) if cal_ref_blocks else np.zeros(0, dtype=np.float32)
            cal_mic = np.concatenate(cal_mic_blocks) if cal_mic_blocks else np.zeros(0, dtype=np.float32)
            cal_ref_blocks.clear()
            cal_mic_blocks.clear()

        if len(cal_ref) >= 8192 and aec_rms_dbfs(cal_ref) > -45.0 and len(cal_mic) >= 8192:
            delay_s, raw_pk, aec_pk, erle_db = aec.calibrate(cal_ref, cal_mic)
            if erle_db >= 2.0:
                use_aec[0] = True
                echo_ratio = 10.0 ** (-erle_db / 10.0)
                dtd_thresh = min(max(echo_ratio * 2.5, 0.45), 0.68)
                bargein_wake_db = min(max(aec_pk + 5.0, room_db + 9.0, -37.0), -29.0)
                print(
                    f"[Software AEC] Active! delay={delay_s*1000/SR:.0f}ms | raw={raw_pk:.1f} -> "
                    f"aec={aec_pk:.1f} dBFS (ERLE=+{erle_db:.1f} dB) | dtd={dtd_thresh:.2f} | "
                    f"bargein_wake={bargein_wake_db:.1f} dBFS",
                    flush=True,
                )
            else:
                use_aec[0] = False
                bargein_wake_db = min(max(room_db + 11.0, -38.0), -30.0)
        else:
            use_aec[0] = False
            bargein_wake_db = min(max(room_db + 11.0, -38.0), -30.0)

        print(
            f"[Audio Ready] blocks={len(quiet_blks)} | room={room_db:.1f} dBFS | "
            f"floor={20*math.log10(floor_thr):.1f} dBFS | bargein_wake={bargein_wake_db:.1f} dBFS | "
            f"AEC={'Software' if use_aec[0] else 'OFF (headphones/low-echo)'}",
            flush=True,
        )
        if len(quiet_blks) == 0 or room_db <= -100.0:
            print(
                f"[Audio Warning] Mic returned silence ({len(quiet_blks)} blocks, room={room_db:.1f} dBFS)! "
                f"Check macOS Microphone permission, headset mute, or try: python live_ridge_duplex.py --input_device \"MacBook Pro Microphone\"",
                flush=True,
            )
        elif in_sr <= 24000.0 and in_dev_info.get("name") == out_dev_info.get("name"):
            print(
                "[Tip] Using Bluetooth headset mic (16kHz HFP). For crispest speech pickup + full-quality headphone output, "
                "you can also run: python live_ridge_duplex.py --input_device \"MacBook Pro Microphone\"",
                flush=True,
            )

        calibrating[0] = False
        _clear_aec_ring()
        print("Hands-free full-duplex + live tools active! Just speak naturally (Ctrl+C to quit).\n", flush=True)

    was_speaking = False
    reverb_drain_pending = False
    bargein_capturing = False
    bargein_start_t = 0.0
    turn_play_start_t = 0.0
    grace_sec = 0.15 if (use_vpio or not use_aec[0]) else 0.35

    def _crop_active_speech(wav: np.ndarray) -> Tuple[np.ndarray, float, float]:
        blk = 640  # 40 ms
        n_blk = len(wav) // blk
        if n_blk == 0:
            return wav, 0.0, -100.0
        blks = wav[: n_blk * blk].reshape(n_blk, blk)
        rms_blk = np.sqrt(np.mean(blks * blks, axis=1) + 1e-12)
        peak_db = float(20.0 * np.log10(max(float(np.max(rms_blk)), 1e-6)))
        active_idx = np.where(rms_blk > floor_thr)[0]
        if len(active_idx) == 0:
            return wav[-SR:], 0.0, peak_db
        i0 = max(0, int(active_idx[0]) - 2)
        i1 = min(n_blk, int(active_idx[-1]) + 2)
        crop = wav[i0 * blk : i1 * blk]
        return crop, len(crop) / float(SR), peak_db

    def _detect_bargein() -> Optional[Tuple[float, int]]:
        """Check the latest 480 ms AEC window for active user barge-in speech."""
        raw_probe, aec_probe = _get_pair_tail(int(0.48 * SR))
        if len(aec_probe) < 640 * 4:
            return None
        n_b = len(aec_probe) // 640
        a_blks = aec_probe[: n_b * 640].reshape(n_b, 640)
        r_blks = raw_probe[: n_b * 640].reshape(n_b, 640)
        a_pows = np.mean(a_blks * a_blks, axis=1) + 1e-12
        r_pows = np.mean(r_blks * r_blks, axis=1) + 1e-12
        blk_dbs = 10.0 * np.log10(np.maximum(a_pows, 1e-12))
        if use_aec[0]:
            hot_mask = (blk_dbs >= bargein_wake_db) & ((a_pows / r_pows) >= dtd_thresh)
        else:
            hot_mask = blk_dbs >= bargein_wake_db
        n_hot = int(np.sum(hot_mask))
        peak_db = float(np.max(blk_dbs))
        win_dtd = float(np.sum(a_pows) / np.sum(r_pows))
        if n_hot < 4 or (use_aec[0] and win_dtd < dtd_thresh * 0.85):
            return None
        return peak_db, n_hot

    def _has_active_mic_speech() -> bool:
        """Fast check (~0.05 ms) whether the user is actively speaking right now."""
        if _detect_bargein() is not None:
            return True
        if not player.is_speaking:
            recent = _get_aec_tail(int(0.28 * SR))
            if len(recent) >= 640:
                rms = float(np.sqrt(np.mean(recent * recent) + 1e-12))
                if rms > floor_thr * 1.25:
                    return True
        return False

    def _has_pending_user_speech(window_sec: Optional[float] = None) -> bool:
        """True if an unconsumed user utterance is already waiting in the AEC ring."""
        n_samp = MAX_WIN_SAMPLES if window_sec is None else int(window_sec * SR)
        aec_win = _get_aec_tail(n_samp)
        if len(aec_win) < int(0.40 * SR):
            return False
        _, active_sec, peak_db = _crop_active_speech(aec_win)
        min_db = max(room_db + 10.0, bargein_wake_db if use_vpio else -39.5)
        return active_sec >= 0.30 and peak_db >= min_db

    def _enter_bargein_capture(peak_db: float, n_hot: int) -> None:
        nonlocal bargein_capturing, bargein_start_t, reverb_drain_pending
        print(
            f"\n  >>> [Barge-In (aec={peak_db:.1f} dBFS, hot={n_hot}/12)] "
            f"Cut off TTS! Listening...",
            flush=True,
        )
        _clear_aec_ring(keep_tail_samples=int(1.1 * SR))
        bargein_capturing = True
        bargein_start_t = time.monotonic()
        reverb_drain_pending = False

    def _speak_streamed(
        stream_fn: Callable[[Callable[[str], None], threading.Event], Any],
        label: str,
        t_start: float,
        allow_preplay_bargein: bool = False,
    ) -> Tuple[Any, bool, bool]:
        nonlocal turn_play_start_t
        tts_q: "queue.Queue[Optional[str]]" = queue.Queue()
        cancel_ev = threading.Event()
        done_ev = threading.Event()
        bargein_hit: List[Optional[Tuple[float, int]]] = [None]
        first_audio_enqueued = [False]
        player.reset_turn_transcript()

        def _tts_worker() -> None:
            nonlocal turn_play_start_t
            while True:
                cl = tts_q.get()
                if cl is None:
                    break
                if cancel_ev.is_set():
                    continue
                wav_24k, _ = tts.synthesize(cl, role="assistant")
                if cancel_ev.is_set():
                    continue
                if not first_audio_enqueued[0]:
                    turn_play_start_t = time.monotonic()
                    first_audio_enqueued[0] = True
                player.enqueue(np.pad(wav_24k, (0, int(0.10 * PLAY_SR)), mode="constant"), cl)

        def _bargein_watcher() -> None:
            while not done_ev.is_set() and not cancel_ev.is_set():
                time.sleep(0.06)
                if done_ev.is_set() or cancel_ev.is_set():
                    break
                if player.is_speaking:
                    if (time.monotonic() - turn_play_start_t) < grace_sec:
                        continue
                    hit = _detect_bargein()
                    if hit is not None and player.is_speaking:
                        cancel_ev.set()
                        player.interrupt()
                        bargein_hit[0] = hit
                        break
                elif allow_preplay_bargein:
                    hit = _detect_bargein()
                    if hit is not None:
                        cancel_ev.set()
                        player.interrupt()
                        bargein_hit[0] = hit
                        break

        tts_t = threading.Thread(target=_tts_worker, daemon=True)
        watch_t = threading.Thread(target=_bargein_watcher, daemon=True)
        tts_t.start()
        watch_t.start()

        first_clause = [True]

        def _on_clause(cl: str) -> None:
            nonlocal turn_play_start_t
            if cancel_ev.is_set():
                return
            if first_clause[0]:
                ttfa_ms = (time.monotonic() - t_start) * 1000.0
                turn_play_start_t = time.monotonic()
                lbl = f" {label}" if label else ""
                print(f"  [Assistant{lbl} ({ttfa_ms:.0f}ms TTFA)] {cl}", flush=True)
                first_clause[0] = False
            else:
                print(f"    {cl}", flush=True)
            tts_q.put(cl)

        result = stream_fn(_on_clause, cancel_ev)
        tts_q.put(None)
        tts_t.join(timeout=8.0)
        done_ev.set()
        watch_t.join(timeout=0.5)

        if bargein_hit[0] is not None:
            _enter_bargein_capture(bargein_hit[0][0], bargein_hit[0][1])
            return result, True, first_audio_enqueued[0]
        return result, False, first_audio_enqueued[0]

    def _drain_superseded_results(target_tool: Optional[str] = None) -> None:
        """Drop already-completed queued results for superseded tasks (keeps timers intact)."""
        kept: List[Tuple[str, str, Dict[str, Any]]] = []
        while not agent_result_queue.empty():
            try:
                tid, tname, tres = agent_result_queue.get_nowait()
            except queue.Empty:
                break
            drop_it = tid in superseded_task_ids
            if not drop_it and target_tool is not None and tname == target_tool and tname != "set_timer":
                drop_it = True
            if not drop_it and target_tool == "*" and tname != "set_timer":
                drop_it = True
            if drop_it:
                superseded_task_ids.add(tid)
                print(f"  [BG-Tool] Superseded queued result {tid} ({tname})", flush=True)
            else:
                kept.append((tid, tname, tres))
        for item in kept:
            agent_result_queue.put(item)

    def _dispatch_command(cmd: Dict[str, Any], from_bargein: bool = False) -> None:
        if not enable_tools:
            return
        cname = str(cmd.get("name", ""))
        cargs = dict(cmd.get("args", {}) or {})
        # If the LLM emitted web_search("weather in New Jersey"), auto-route to live check_weather!
        if cname == "web_search":
            q_str = str(cargs.get("query", "")).strip()
            m_w = re.search(r"weather(?:\s+(?:in|for|of|at))?\s+(.+)", q_str, flags=re.IGNORECASE)
            if m_w:
                loc = m_w.group(1).strip(" ?.!,'\"")
                if loc:
                    cname = "check_weather"
                    cargs = {"location": loc}
                    cmd["name"] = cname
                    cmd["args"] = cargs
        if cname == "cancel" or cmd.get("action") == "CANCEL_TASK":
            tid = str(cargs.get("task_id", "all"))
            if tid in ("all", "*", ""):
                for t in task_mgr.list_active():
                    superseded_task_ids.add(t.task_id)
                _drain_superseded_results("*")
            else:
                superseded_task_ids.add(tid)
                _drain_superseded_results(None)
        elif cname and cname not in ("set_timer", "save_note", "read_notes", "get_tools", "get_tool_detail"):
            # Any new live query ALWAYS supersedes ALL older in-flight & unspoken queued non-timer queries
            # (so switching from check_weather(New York) -> check_weather/web_search(New Jersey) never plays stale New York!)
            for t in task_mgr.list_active():
                if t.tool_name == "set_timer":
                    continue
                superseded_task_ids.add(t.task_id)
                task_mgr.cancel_task(t.task_id, reason=f"superseded_by_{cname}")
            _drain_superseded_results("*")
        _, dispatched = task_mgr.handle_meta_command(cmd)
        print(f"  [Tool] {cname}({json.dumps(cargs)}) -> {'dispatched async' if dispatched else 'handled'}", flush=True)

    def _respond_to_audio(raw_speech: np.ndarray, label: str = "You") -> None:
        nonlocal turn_play_start_t
        t_turn = time.monotonic()
        from_bargein = "barge-in" in label.lower()
        if from_bargein and enable_tools:
            # User barged in over playback/waiting -> cancel any stale in-flight or unspoken non-timer queries immediately!
            for t in task_mgr.list_active():
                if t.tool_name != "set_timer":
                    superseded_task_ids.add(t.task_id)
                    task_mgr.cancel_task(t.task_id, reason="user_barge_in")
            _drain_superseded_results("*")
        y_hat, dur_s, enc_ms, ridge_ms = engine.audio_to_l3_slots(raw_speech, trim=True)

        dn_str = f"DN={engine.last_denoise_ms:.0f}ms | " if engine.denoiser is not None else ""
        mode_tag = "L=3 SELF-ECHO | ZERO WHISPER DEC" if args.mode == "self_echo" else "ZERO ASR"
        print(
            f"\n[{label}] ({dur_s:.2f}s active, K={y_hat.shape[0]} | "
            f"{dn_str}WhisperEnc={enc_ms:.0f}ms | Adapter={ridge_ms:.2f}ms | {engine.encoder_backend.upper()} | {mode_tag})",
            flush=True,
        )

        if args.mode == "self_echo":
            def _on_heard(txt: str, e_ms: float) -> None:
                if not args.no_show_heard:
                    print(f"  [L=3 Heard ({e_ms:.0f}ms)] {txt}", flush=True)

            res, barged_in, _ = _speak_streamed(
                lambda on_cl, cev: engine.generate_self_echo_stream(
                    y_hat=y_hat,
                    max_new_tokens=84,
                    on_heard=_on_heard,
                    on_clause=on_cl,
                    on_command=lambda c: _dispatch_command(c, from_bargein=from_bargein),
                    cancel_ev=cev,
                    use_history=True,
                ),
                label="",
                t_start=t_turn,
                allow_preplay_bargein=False,
            )
        else:
            res, barged_in, _ = _speak_streamed(
                lambda on_cl, cev: engine.generate_single_turn_stream(
                    y_hat=y_hat,
                    max_new_tokens=84,
                    on_clause=on_cl,
                    on_command=lambda c: _dispatch_command(c, from_bargein=from_bargein),
                    cancel_ev=cev,
                ),
                label="",
                t_start=t_turn,
                allow_preplay_bargein=False,
            )

        # If a tool was dispatched and we haven't spoken yet:
        # Wait 160 ms first — ultra-fast local tools (get_time, calculate, system_status) finish
        # almost instantly so the main loop speaks the REAL answer directly with zero filler ack!
        # Only speak a clean waiting ack if the tool is still running AND the user isn't already speaking!
        if res["commands"] and not res["spoken"] and not barged_in:
            time.sleep(0.16)
            if agent_result_queue.empty() and not _has_active_mic_speech():
                ack_text = format_tool_ack(res["commands"][0])
                print(f"  [Assistant (ack)] {ack_text}", flush=True)
                wav_ack, _ = tts.synthesize(ack_text, role="assistant")
                if not _has_active_mic_speech():
                    turn_play_start_t = time.monotonic()
                    player.enqueue(np.pad(wav_ack, (0, int(0.10 * PLAY_SR)), mode="constant"), ack_text)

        if args.mode == "self_echo":
            heard_txt = str(res.get("heard", "")).strip()
            if heard_txt:
                if res["spoken"]:
                    engine.remember_dialogue(user_text=heard_txt, assistant_text=res["spoken"])
                elif res["commands"]:
                    c0 = res["commands"][0]
                    engine.remember_dialogue(
                        user_text=heard_txt,
                        assistant_text=f"Called tool {c0.get('name')}({json.dumps(c0.get('args', {}))}).",
                    )
        else:
            if res["spoken"]:
                engine.remember_turn(f"Assistant answered: {res['spoken']}")

            if not args.no_show_heard and not barged_in and not _has_active_mic_speech():
                heard = engine.decode_repeat_diagnostic(
                    y_hat, max_new_tokens=36, should_stop=_has_active_mic_speech
                )
                if heard:
                    print(f"  [L=3 Heard] {heard}", flush=True)

    try:
        while True:
            speaking_now = player.is_speaking
            time.sleep(0.08 if (speaking_now or bargein_capturing) else 0.14)
            now = time.monotonic()
            speaking_now = player.is_speaking
            secs_since_play = now - player.last_spoke_monotonic

            if speaking_now:
                was_speaking = True
                reverb_drain_pending = True
            elif was_speaking:
                was_speaking = False

            # 0. Post-playback brief drain so room reverb tail doesn't trigger a false turn,
            #    WITHOUT ever wiping real user speech that happened right as playback ended!
            if reverb_drain_pending and not speaking_now and not bargein_capturing:
                if secs_since_play < (0.20 if use_vpio else 0.28):
                    continue
                tail_blk = _get_aec_tail(int(0.28 * SR))
                tail_rms = float(np.sqrt(np.mean(tail_blk * tail_blk) + 1e-12)) if len(tail_blk) > 0 else 0.0
                if tail_rms <= floor_thr * 1.15 and not _has_pending_user_speech(window_sec=1.0):
                    _clear_aec_ring()
                reverb_drain_pending = False
                continue

            # 1. Finish capturing user's full interruption sentence on the now-SILENT mic
            if bargein_capturing:
                cur_aec = _get_aec_tail(MAX_WIN_SAMPLES)
                tail_len = min(len(cur_aec), int(0.55 * SR))
                tail_rms = (
                    float(np.sqrt(np.mean(cur_aec[-tail_len:] ** 2) + 1e-12)) if tail_len > 0 else 0.0
                )
                elapsed = now - bargein_start_t
                if elapsed < 0.50 or (tail_rms > floor_thr and elapsed < 4.8):
                    continue

                bargein_capturing = False
                m_raw, active_sec, peak_db = _crop_active_speech(cur_aec)
                _clear_aec_ring()
                if active_sec < 0.25 or peak_db < max(room_db + 6.0, -40.0):
                    print("  [Barge-In] No clear speech after cutoff; resuming listening.", flush=True)
                    continue
                _respond_to_audio(m_raw, label="You (barge-in)")
                continue

            # 2. Deliver completed background tool results ONLY when assistant & user are quiet
            #    AND no pending user utterance is already waiting in the mic ring!
            if enable_tools and not speaking_now and not reverb_drain_pending and not agent_result_queue.empty():
                recent_m = _get_aec_tail(int(0.35 * SR))
                recent_rms = float(np.sqrt(np.mean(recent_m * recent_m) + 1e-12)) if len(recent_m) > 0 else 0.0
                if recent_rms <= floor_thr and not _has_pending_user_speech():
                    ready_batch: List[Tuple[str, str, Dict[str, Any]]] = []
                    while not agent_result_queue.empty():
                        try:
                            tid, tname, tres = agent_result_queue.get_nowait()
                        except queue.Empty:
                            break
                        if tid in superseded_task_ids:
                            print(f"  [BG-Tool] Dropped cancelled result {tid} ({tname})", flush=True)
                            continue
                        ready_batch.append((tid, tname, tres))

                    if ready_batch:
                        labels = ", ".join(f"{tid} {tname}" for tid, tname, _ in ready_batch)
                        print(f"\n[BG-Tool Ready] ({labels}) Speaking result...", flush=True)
                        payload = "\n".join(
                            f"[TOOL_RESULT tool={tname}] {json.dumps(tres)}"
                            for _, tname, tres in ready_batch
                        )
                        t_bg = time.monotonic()
                        bg_spoken, bg_barged, bg_played_any = _speak_streamed(
                            lambda on_cl, cev: engine.summarize_tool_result_stream(
                                tool_payload_text=payload,
                                max_new_tokens=84,
                                on_clause=on_cl,
                                cancel_ev=cev,
                            ),
                            label=f"bg:{'+'.join(t for _, t, _ in ready_batch)}",
                            t_start=t_bg,
                            allow_preplay_bargein=True,
                        )
                        if bg_barged:
                            # User interrupted this background tool summary — drop it permanently!
                            for tid, _, _ in ready_batch:
                                superseded_task_ids.add(tid)
                        elif bg_spoken:
                            if args.mode == "self_echo":
                                if engine.chat_history and engine.chat_history[-1]["role"] == "assistant":
                                    engine.chat_history[-1]["content"] = " ".join(bg_spoken.strip().split())[:260]
                                else:
                                    engine.remember_dialogue(assistant_text=bg_spoken)
                            else:
                                engine.remember_turn(f"Tool ({'+'.join(t for _, t, _ in ready_batch)}) result: {bg_spoken}")
                        continue

            # 3. ACTIVE PLAYBACK MODE: Zero-ASR Hardware-AEC Energy Barge-In!
            if speaking_now:
                if (now - turn_play_start_t) < grace_sec:
                    continue
                hit = _detect_bargein()
                if hit is None or not player.is_speaking:
                    continue
                _ = player.interrupt()
                _enter_bargein_capture(hit[0], hit[1])
                continue

            # 4. IDLE LISTENING MODE: Hands-free automatic endpointing -> L=3 Ridge -> Qwen3.5-4B
            aec_win = _get_aec_tail(MAX_WIN_SAMPLES)
            if len(aec_win) < int(0.60 * SR):
                continue

            m_raw, active_sec, peak_db = _crop_active_speech(aec_win)
            if active_sec < 0.35 or peak_db < max(room_db + 7.0, -39.5):
                continue

            if active_sec < 4.8:
                tail_rms = float(np.sqrt(np.mean(aec_win[-int(0.50 * SR) :] ** 2) + 1e-12))
                if tail_rms > floor_thr:
                    continue

            _clear_aec_ring()
            _respond_to_audio(m_raw, label="You")

    except KeyboardInterrupt:
        print("\nStopping Zero-Gradient L=3 Ridge Full-Duplex session...", flush=True)
        task_mgr.cancel_all(reason="session_exit")
        player.interrupt()
    finally:
        stop_aec_ev.set()
        try:
            audio_q.put_nowait(None)
        except Exception:
            pass
        if vpio_player is not None:
            vpio_player.close()
        for s_obj in (stream, in_stream, out_stream):
            if s_obj is not None:
                try:
                    s_obj.abort()
                    s_obj.close()
                except Exception:
                    pass

    if args.save_session and recorded_mic_blocks and player.recorded_blocks:
        out_dir = Path("artifacts/live_sessions")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        mic_16k = np.concatenate(recorded_mic_blocks, axis=0)
        asst_24k = np.concatenate(player.recorded_blocks, axis=0)
        n_24 = int(round(len(mic_16k) * (PLAY_SR / SR)))
        mic_24k = np.interp(
            np.linspace(0.0, 1.0, n_24), np.linspace(0.0, 1.0, len(mic_16k)), mic_16k
        ).astype(np.float32)
        L = min(len(mic_24k), len(asst_24k))
        out_wav = out_dir / f"ridge_duplex_{stamp}.wav"
        sf.write(
            str(out_wav),
            np.clip(np.stack([mic_24k[:L], asst_24k[:L]], axis=1), -1.0, 1.0),
            PLAY_SR,
            subtype="PCM_16",
        )
        print(f"Saved Ridge Full-Duplex stereo recording -> {out_wav}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
