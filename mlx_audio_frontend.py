"""Pure-MLX Whisper-large-v3-turbo ENCODER ONLY + Phase 1+3 Sequence-Residual Adapter.

ZERO Whisper text decoder is loaded or called.
ZERO PyTorch / MPS runtime is imported or initialized during inference.

Loads ONLY `model.encoder.*` weights directly from the local HuggingFace
`openai/whisper-large-v3-turbo` `model.safetensors` into MLX FP16 (~1.27 GB),
returning exact `L24` (`hidden_states[24]`) and `L32` (`last_hidden_state`)
features with fused Metal `mx.fast.scaled_dot_product_attention`, plus a pure-MLX
implementation of the Phase 1+3 `5120-d` Closed-Form Ridge + Position-Free
`ResConv1d` / `ResConvAttnNoPos` adapter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _trim_and_normalize_speech(
    wav: np.ndarray,
    sr: int = 16000,
    pad_sec: float = 0.12,
    rel_thresh: float = 0.08,
    min_abs_rms: float = 0.008,
    target_rms: float = 0.08,
) -> np.ndarray:
    """Trim leading/trailing silence and RMS-normalize to match training speech."""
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


def _pool_to_k_bins(seq: np.ndarray, k: int) -> np.ndarray:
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


def _build_mid_last_win3(mid_seq: np.ndarray, last_seq: np.ndarray, k: int) -> np.ndarray:
    m_mid = _pool_to_k_bins(mid_seq.astype(np.float32), k)
    m_last = _pool_to_k_bins(last_seq.astype(np.float32), k)
    prev_m = np.vstack([m_last[:1], m_last[:-1]])
    next_m = np.vstack([m_last[1:], m_last[-1:]])
    return np.concatenate([m_mid, prev_m, m_last, next_m], axis=-1).astype(np.float32)


trim_and_normalize_speech = _trim_and_normalize_speech
build_mid_last_win3 = _build_mid_last_win3

SR = 16000


def _resolve_whisper_safetensors(model_id: str = "openai/whisper-large-v3-turbo") -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=model_id, filename="model.safetensors"))


class MLXWhisperEncoderLayer(nn.Module):
    """Single Whisper encoder transformer block using fused Metal SDPA."""

    def __init__(self, d_model: int = 1280, n_heads: int = 20, ffn_dim: int = 5120) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        B, T, D = x.shape
        h = self.self_attn_layer_norm(x)
        q = self.q_proj(h).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.out_proj(attn)

        h2 = self.final_layer_norm(x)
        x = x + self.fc2(nn.gelu(self.fc1(h2)))
        return x


class MLXWhisperEncoder(nn.Module):
    """Pure-MLX Whisper-large-v3-turbo ENCODER ONLY (decoder weights never loaded!)."""

    def __init__(
        self,
        n_mels: int = 128,
        d_model: int = 1280,
        n_heads: int = 20,
        ffn_dim: int = 5120,
        n_layers: int = 32,
        max_source_positions: int = 1500,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = mx.zeros((max_source_positions, d_model), dtype=mx.float16)
        self.layers = [MLXWhisperEncoderLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)]
        self.layer_norm = nn.LayerNorm(d_model)

    def __call__(
        self,
        mel_bmt: mx.array,
        mid_layer: int = 24,
        return_mid: bool = True,
    ) -> Tuple[Optional[mx.array], mx.array]:
        """Forward pass on `[B, 128, 3000]` mel spectrogram -> `(L_mid [B, 1500, 1280], L_last [B, 1500, 1280])`."""
        # MLX Conv1d operates on NLC: [B, T, C]
        x = mel_bmt.transpose(0, 2, 1)
        x = nn.gelu(self.conv1(x))
        x = nn.gelu(self.conv2(x))
        x = x + self.embed_positions[: x.shape[1], :]

        mid_out: Optional[mx.array] = None
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if return_mid and (idx + 1) == mid_layer:
                mid_out = x
        last_out = self.layer_norm(x)
        return mid_out, last_out

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "openai/whisper-large-v3-turbo",
        dtype: mx.Dtype = mx.float16,
        quantize_bits: Optional[int] = 8,
    ) -> Tuple["MLXWhisperEncoder", Any]:
        """Load ONLY encoder tensors directly from safetensors into MLX (+ optional 8-bit Linear quantization)."""
        from safetensors import safe_open
        from transformers import WhisperFeatureExtractor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        fe = WhisperFeatureExtractor.from_pretrained(model_id)
        sf_path = _resolve_whisper_safetensors(model_id)

        enc = cls()

        def _arr(f, key: str, transpose_conv: bool = False) -> mx.array:
            np_w = f.get_tensor(key)
            if transpose_conv:
                # PyTorch Conv1d [C_out, C_in, K] -> MLX Conv1d [C_out, K, C_in]
                np_w = np.transpose(np_w, (0, 2, 1))
            return mx.array(np_w).astype(dtype)

        with safe_open(str(sf_path), framework="numpy") as f:
            enc.conv1.weight = _arr(f, "model.encoder.conv1.weight", transpose_conv=True)
            enc.conv1.bias = _arr(f, "model.encoder.conv1.bias")
            enc.conv2.weight = _arr(f, "model.encoder.conv2.weight", transpose_conv=True)
            enc.conv2.bias = _arr(f, "model.encoder.conv2.bias")
            enc.embed_positions = _arr(f, "model.encoder.embed_positions.weight")
            enc.layer_norm.weight = _arr(f, "model.encoder.layer_norm.weight")
            enc.layer_norm.bias = _arr(f, "model.encoder.layer_norm.bias")

            for i, layer in enumerate(enc.layers):
                pfx = f"model.encoder.layers.{i}"
                layer.self_attn_layer_norm.weight = _arr(f, f"{pfx}.self_attn_layer_norm.weight")
                layer.self_attn_layer_norm.bias = _arr(f, f"{pfx}.self_attn_layer_norm.bias")
                layer.q_proj.weight = _arr(f, f"{pfx}.self_attn.q_proj.weight")
                layer.q_proj.bias = _arr(f, f"{pfx}.self_attn.q_proj.bias")
                layer.k_proj.weight = _arr(f, f"{pfx}.self_attn.k_proj.weight")
                layer.v_proj.weight = _arr(f, f"{pfx}.self_attn.v_proj.weight")
                layer.v_proj.bias = _arr(f, f"{pfx}.self_attn.v_proj.bias")
                layer.out_proj.weight = _arr(f, f"{pfx}.self_attn.out_proj.weight")
                layer.out_proj.bias = _arr(f, f"{pfx}.self_attn.out_proj.bias")
                layer.final_layer_norm.weight = _arr(f, f"{pfx}.final_layer_norm.weight")
                layer.final_layer_norm.bias = _arr(f, f"{pfx}.final_layer_norm.bias")
                layer.fc1.weight = _arr(f, f"{pfx}.fc1.weight")
                layer.fc1.bias = _arr(f, f"{pfx}.fc1.bias")
                layer.fc2.weight = _arr(f, f"{pfx}.fc2.weight")
                layer.fc2.bias = _arr(f, f"{pfx}.fc2.bias")

        if quantize_bits in (4, 8):
            nn.quantize(
                enc,
                group_size=64,
                bits=int(quantize_bits),
                class_predicate=lambda _p, m: isinstance(m, nn.Linear),
            )
        mx.eval(enc.parameters(), enc.embed_positions)
        mx.clear_cache()
        return enc, fe


# ---------------------------------------------------------------------------
# Pure-MLX Phase 1+3 Sequence-Residual Adapter (Loads .npz with ZERO PyTorch!)
# ---------------------------------------------------------------------------
def _np_layer_norm(x: mx.array, w: mx.array, b: mx.array, eps: float = 1e-5) -> mx.array:
    return mx.fast.layer_norm(x, w, b, eps)


def _mlx_grouped_conv1d(x_btc: mx.array, w_oik: mx.array, b: mx.array, groups: int = 8) -> mx.array:
    """Exact grouped Conv1d matching PyTorch `nn.Conv1d(..., padding=K//2, groups=groups)`."""
    # w_oik from PyTorch has shape [C_out, C_in/groups, K] -> MLX expects [C_out, K, C_in/groups]
    w_oki = mx.transpose(w_oik, (0, 2, 1))
    k = int(w_oki.shape[1])
    pad = k // 2
    y = mx.conv1d(x_btc, w_oki, stride=1, padding=pad, groups=groups)
    return y + b


class MLXPhase13Adapter:
    """Pure-MLX inference for Phase 1+3 5120-d Closed-Form Ridge + ResConv1d / ResConvAttnNoPos."""

    def __init__(self, npz_path: Path, alpha_override: Optional[float] = None) -> None:
        raw = np.load(npz_path, allow_pickle=True)
        self.meta: Dict[str, Any] = json.loads(str(raw["meta_json"][0]))
        self.arch: str = str(self.meta.get("arch", "ridge_only"))
        self.trim_cfg: Dict[str, Any] = dict(
            self.meta.get(
                "trim_cfg",
                {"sr": SR, "pad_sec": 0.08, "rel_thresh": 0.06, "min_abs_rms": 0.006, "target_rms": 0.08},
            )
        )
        self.ref_norm: float = float(raw["ref_norm"][0])
        self.avg_fpt: float = float(raw["avg_fpt"][0])
        self.alpha: float = float(raw["alpha"][0]) if alpha_override is None else float(alpha_override)

        self.W = mx.array(raw["W"].astype(np.float32))
        self.x_mean = mx.array(raw["x_mean"].reshape(1, -1).astype(np.float32))
        self.y_mean = mx.array(raw["y_mean"].reshape(1, -1).astype(np.float32))
        self.has_mix = "W_mix" in raw.files
        if self.has_mix:
            self.W_mix = mx.array(raw["W_mix"].astype(np.float32))
            self.xm_mix = mx.array(raw["xm_mix"].reshape(1, -1).astype(np.float32))
            self.ym_mix = mx.array(raw["ym_mix"].reshape(1, -1).astype(np.float32))
        else:
            self.W_mix, self.xm_mix, self.ym_mix = self.W, self.x_mean, self.y_mean

        self.res: Dict[str, mx.array] = {}
        for k in raw.files:
            if k.startswith("res."):
                self.res[k[4:]] = mx.array(raw[k].astype(np.float32))
        mx.eval(self.W, self.x_mean, self.y_mean, self.W_mix, self.xm_mix, self.ym_mix, self.res)

    def _run_conv_block(self, h: mx.array, prefix: str) -> mx.array:
        r = self.res
        x = _np_layer_norm(h, r[f"{prefix}.norm1.weight"], r[f"{prefix}.norm1.bias"])
        c = _mlx_grouped_conv1d(x, r[f"{prefix}.conv.weight"], r[f"{prefix}.conv.bias"], groups=8)
        c = nn.gelu(c)
        c = c @ r[f"{prefix}.pw.weight"].T + r[f"{prefix}.pw.bias"]
        h = h + c
        x2 = _np_layer_norm(h, r[f"{prefix}.norm2.weight"], r[f"{prefix}.norm2.bias"])
        f = nn.gelu(x2 @ r[f"{prefix}.fc1.weight"].T + r[f"{prefix}.fc1.bias"])
        f = f @ r[f"{prefix}.fc2.weight"].T + r[f"{prefix}.fc2.bias"]
        return h + f

    def _run_transformer_layer(self, h: mx.array, idx: int, n_heads: int = 8) -> mx.array:
        r = self.res
        p = f"encoder.layers.{idx}"
        B, T, D = h.shape
        head_dim = D // n_heads
        x = _np_layer_norm(h, r[f"{p}.norm1.weight"], r[f"{p}.norm1.bias"])
        # PyTorch MultiheadAttention packs Q, K, V into `in_proj_weight` [3*D, D] and `in_proj_bias` [3*D]
        qkv = x @ r[f"{p}.self_attn.in_proj_weight"].T + r[f"{p}.self_attn.in_proj_bias"]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
        attn = attn @ r[f"{p}.self_attn.out_proj.weight"].T + r[f"{p}.self_attn.out_proj.bias"]
        h = h + attn

        x2 = _np_layer_norm(h, r[f"{p}.norm2.weight"], r[f"{p}.norm2.bias"])
        f = nn.gelu(x2 @ r[f"{p}.linear1.weight"].T + r[f"{p}.linear1.bias"])
        f = f @ r[f"{p}.linear2.weight"].T + r[f"{p}.linear2.bias"]
        return h + f

    def predict(self, x_5120: np.ndarray) -> np.ndarray:
        """Map `[K, 5120]` float32 audio slots -> L2-normalized `[K, 2560]` float32 L=3 slots."""
        x = mx.array(x_5120.astype(np.float32))
        base_res = (x - self.x_mean) @ self.W + self.y_mean
        base_mix = (x - self.xm_mix) @ self.W_mix + self.ym_mix

        if self.arch == "ridge_only" or self.alpha <= 0.0 or not self.res:
            y = base_mix
        else:
            r = self.res
            xb = x[None, :, :]
            h = _np_layer_norm(xb, r["in_norm.weight"], r["in_norm.bias"])
            h = nn.gelu(h @ r["in_proj.weight"].T + r["in_proj.bias"])
            if self.arch in ("resconv1d", "resconv1d_mix50"):
                h = self._run_conv_block(h, "block1")
                h = self._run_conv_block(h, "block2")
            elif self.arch in ("resconvattn_nopos", "resconvattn_nopos_mix50"):
                h = self._run_conv_block(h, "local_conv")
                h = self._run_transformer_layer(h, 0, n_heads=8)
                h = self._run_transformer_layer(h, 1, n_heads=8)
            else:
                raise ValueError(f"Unsupported adapter arch: {self.arch}")
            h = _np_layer_norm(h, r["out_norm.weight"], r["out_norm.bias"])
            delta = (h @ r["out_proj.weight"].T + r["out_proj.bias"])[0]
            y_full = base_res + delta
            if self.has_mix:
                y_mix_n = base_mix * (self.ref_norm / mx.sqrt(mx.sum(base_mix * base_mix, axis=-1, keepdims=True) + 1e-12))
                y_full_n = y_full * (self.ref_norm / mx.sqrt(mx.sum(y_full * y_full, axis=-1, keepdims=True) + 1e-12))
                y = (1.0 - self.alpha) * y_mix_n + self.alpha * y_full_n
            else:
                y = base_res + self.alpha * delta

        # Exact L2 norm restoration to match frozen Qwen3.5 L=3 hidden-state manifold
        norms = mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True) + 1e-12)
        y = y * (self.ref_norm / norms)
        mx.eval(y)
        return np.array(y, dtype=np.float32)

    def trim_audio(self, raw_wav: np.ndarray) -> np.ndarray:
        return trim_and_normalize_speech(raw_wav, **self.trim_cfg)

    def compute_k(self, n_frames: int, fpt_override: Optional[float] = None, k_min: int = 2) -> int:
        fpt = self.avg_fpt if fpt_override is None else float(fpt_override)
        return int(np.clip(round(n_frames / max(4.0, fpt)), k_min, 40))

    def features_to_l3(
        self,
        hm: np.ndarray,
        hl: np.ndarray,
        fpt_override: Optional[float] = None,
        k_min: int = 2,
    ) -> np.ndarray:
        k = self.compute_k(hl.shape[0], fpt_override=fpt_override, k_min=k_min)
        x_5120 = build_mid_last_win3(hm.astype(np.float32), hl.astype(np.float32), k)
        return self.predict(x_5120)


class MLXStage2Bridge:
    """Pure-MLX inference for Stage-2 12.5 Hz Boundary-Free Conv+Transformer L=3 Bridge (~46 MB FP16)."""

    def __init__(self, npz_path: Path) -> None:
        raw = np.load(npz_path, allow_pickle=True)
        self.meta: Dict[str, Any] = json.loads(str(raw["meta_json"][0]))
        self.patch_layer: int = int(self.meta.get("patch_layer", 3))
        self.n_layers: int = int(self.meta.get("n_layers", 2))
        self.n_heads: int = int(self.meta.get("n_heads", 8))
        self.use_ridge_skip: bool = bool(self.meta.get("use_ridge_skip", True))
        self.target_norm: float = float(np.clip(math.exp(float(raw["log_norm_scale"][0])), 0.2, 20.0))
        self.trim_cfg: Dict[str, Any] = {
            "sr": SR,
            "pad_sec": 0.08,
            "rel_thresh": 0.06,
            "min_abs_rms": 0.006,
            "target_rms": 0.08,
        }
        self.W_ridge = mx.array(raw["W_ridge"].astype(np.float32))
        self.x_mean = mx.array(raw["x_mean"].reshape(1, -1).astype(np.float32))
        self.y_mean = mx.array(raw["y_mean"].reshape(1, -1).astype(np.float32))
        self.w: Dict[str, mx.array] = {
            k[2:]: mx.array(raw[k].astype(np.float32)) for k in raw.files if k.startswith("w.")
        }
        mx.eval(self.W_ridge, self.x_mean, self.y_mean, self.w)

    def _strided_conv1d(self, x_btc: mx.array, w_oik: mx.array, b: mx.array, stride: int = 2, groups: int = 8) -> mx.array:
        w_oki = mx.transpose(w_oik, (0, 2, 1))
        pad = int(w_oki.shape[1]) // 2
        return mx.conv1d(x_btc, w_oki, stride=stride, padding=pad, groups=groups) + b

    def _tf_layer(self, h: mx.array, idx: int) -> mx.array:
        r = self.w
        p = f"encoder.layers.{idx}"
        B, T, D = h.shape
        hd = D // self.n_heads
        x = _np_layer_norm(h, r[f"{p}.norm1.weight"], r[f"{p}.norm1.bias"])
        qkv = x @ r[f"{p}.self_attn.in_proj_weight"].T + r[f"{p}.self_attn.in_proj_bias"]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, self.n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_heads, hd).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
        h = h + (attn @ r[f"{p}.self_attn.out_proj.weight"].T + r[f"{p}.self_attn.out_proj.bias"])
        x2 = _np_layer_norm(h, r[f"{p}.norm2.weight"], r[f"{p}.norm2.bias"])
        f = nn.gelu(x2 @ r[f"{p}.linear1.weight"].T + r[f"{p}.linear1.bias"])
        return h + (f @ r[f"{p}.linear2.weight"].T + r[f"{p}.linear2.bias"])

    def trim_audio(self, raw_wav: np.ndarray) -> np.ndarray:
        return trim_and_normalize_speech(raw_wav, **self.trim_cfg)

    def features_to_l3(
        self,
        hm: np.ndarray,
        hl: np.ndarray,
        fpt_override: Optional[float] = None,
        k_min: int = 2,
    ) -> np.ndarray:
        x_np = np.concatenate([hm.astype(np.float32), hl.astype(np.float32)], axis=-1)
        T, D = x_np.shape
        pad_rem = (4 - (T % 4)) % 4
        if pad_rem > 0:
            x_np = np.pad(x_np, ((0, pad_rem), (0, 0)), mode="constant")
        K = x_np.shape[0] // 4
        x = mx.array(x_np)[None, :, :]  # [1, T_pad, 2560]

        r = self.w
        h = _np_layer_norm(x, r["in_norm.weight"], r["in_norm.bias"])
        h = nn.gelu(h @ r["in_proj.weight"].T + r["in_proj.bias"])
        h = self._strided_conv1d(h, r["ds1.weight"], r["ds1.bias"], stride=2, groups=8)
        h = _np_layer_norm(nn.gelu(h @ r["ds1_pw.weight"].T + r["ds1_pw.bias"]), r["ds1_ln.weight"], r["ds1_ln.bias"])
        h = self._strided_conv1d(h, r["ds2.weight"], r["ds2.bias"], stride=2, groups=8)
        h = _np_layer_norm(nn.gelu(h @ r["ds2_pw.weight"].T + r["ds2_pw.bias"]), r["ds2_ln.weight"], r["ds2_ln.bias"])
        for i in range(self.n_layers):
            h = self._tf_layer(h, i)
        h = _np_layer_norm(h, r["out_norm.weight"], r["out_norm.bias"])
        delta = (h @ r["out_proj.weight"].T + r["out_proj.bias"])[0]

        if self.use_ridge_skip:
            x_p4 = x.reshape(1, K, 4, D).mean(axis=2)[0]
            base = (x_p4 - self.x_mean) @ self.W_ridge + self.y_mean
            y = base + delta
        else:
            y = delta

        norms = mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True) + 1e-12)
        y = y * (self.target_norm / norms)
        mx.eval(y)
        return np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------------
# Optional Input-Side Speech Denoiser: fast-dpdfnet (2.73 MB INT8 ONNX, CPU)
# ---------------------------------------------------------------------------
class FastDPDFNetDenoiser:
    """Real-time 16 kHz causal speech denoiser powered by fast-dpdfnet (Ceva-IP/DPDFNet ONNX).

    Runtime dependencies: ONLY `numpy` + `onnxruntime` (~2.73 MB INT8, ~50x real-time on CPU).
    Best enabled (`--denoise`) in loud environments with competing background voices, TV, or traffic.
    """

    def __init__(
        self,
        onnx_path: Path = Path("artifacts/fast_dpdfnet/baseline_t1_qint8.onnx"),
        intra_op_threads: int = 2,
        wet_mix: float = 1.0,
    ) -> None:
        import onnxruntime as ort
        from fast_dpdfnet.dsp import make_vorbis_window

        self.onnx_path = Path(onnx_path)
        self.wet_mix = float(np.clip(wet_mix, 0.0, 1.0))
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_op_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.onnx_path), so, providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.state_size = int(meta["state_size"])
        self.erb_init = np.array([float(x) for x in meta["erb_norm_init"].split(",")], dtype=np.float32)
        self.spec_init = np.array([float(x) for x in meta["spec_norm_init"].split(",")], dtype=np.float32)
        self.vorbis_win = make_vorbis_window(320)

    def denoise(self, wav_16k: np.ndarray) -> np.ndarray:
        """Denoise a 1D float32 16 kHz speech segment with exact lookahead delay compensation."""
        x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        orig_len = len(x)
        if orig_len < 320 or self.wet_mix <= 0.0:
            return x
        padded = np.pad(x, (160, 480), mode="reflect")
        n_frames = (len(padded) - 160) // 160
        state = np.zeros((self.state_size,), dtype=np.float32)
        state[: len(self.erb_init)] = self.erb_init
        state[len(self.erb_init) : len(self.erb_init) + len(self.spec_init)] = self.spec_init
        ola = np.zeros(((n_frames + 1) * 160,), dtype=np.float32)
        for idx in range(n_frames):
            frame = padded[idx * 160 : idx * 160 + 320] * self.vorbis_win
            c = np.fft.rfft(frame, n=320)
            spec = np.stack([c.real.astype(np.float32), c.imag.astype(np.float32)], axis=-1)[None, None, :, :]
            spec_e, state = self.sess.run(None, {"spec": spec, "state_in": state})
            ce = spec_e[0, 0, :, 0] + 1j * spec_e[0, 0, :, 1]
            td = np.fft.irfft(ce, n=320).astype(np.float32) * self.vorbis_win
            ola[idx * 160 : idx * 160 + 320] += td
        clean = ola[320 : 320 + orig_len]
        if self.wet_mix < 1.0:
            clean = (self.wet_mix * clean + (1.0 - self.wet_mix) * x).astype(np.float32)
        return np.clip(clean, -1.0, 1.0).astype(np.float32)
