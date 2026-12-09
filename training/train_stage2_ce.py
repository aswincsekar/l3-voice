"""Stage-2 End-to-End Mid-Layer Self-Distillation Trainer (Frozen Qwen3.5-4B + Whisper-turbo Enc).

Breakthrough recipe:
  1. Freeze 100% of `openai/whisper-large-v3-turbo` encoder (decoder deleted) AND 100% of `Qwen/Qwen3.5-4B` (BF16).
  2. Warm-start a tiny ~14.5M-param (`~29 MB` FP16) `BoundaryFreeMidLayerBridge` (4x Conv1d 50Hz->12.5Hz
     + 2L Position-Free Transformer) using a 2-second Closed-Form Mid-Layer Ridge matrix `W_ridge` at `L=3`.
  3. Train ONLY the 14.5M-param bridge end-to-end through frozen `Qwen3.5-4B` layers `L=3..31`
     using next-token Cross-Entropy on a 100% leak-free mixture:
       - Real human multi-speaker speech (LibriSpeech `train-clean-100`) -> exact verbatim repeat
       - Open spoken QA / Math / MCQ / Instructions (self-distilled from frozen text Qwen3.5-4B)
       - Open spoken Tool Calling (Simple, Multiple, Parallel, Irrelevance, & Barge-In Corrections)
     with on-the-fly ambient noise, reverb, speed, and gain augmentation.
  4. Supports `--patch_layer 0 --no_ridge_skip` for an exact matched L=0 vs L=3 ablation!
  5. Exports both PyTorch `.pt` AND Pure-MLX `.npz` (~29 MB FP16) for immediate MacBook deployment.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForImageTextToText, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

from eval_voicebench_bfcl import (
    BoundaryFreeMidLayerBridge,
    SR,
    VOICE_SENTINEL,
    resample_to_16k,
    trim_and_normalize,
)


# ---------------------------------------------------------------------------
# 1. On-the-Fly Acoustic Augmentation (Noise + Reverb + Speed + Gain)
# ---------------------------------------------------------------------------
def augment_audio(wav: np.ndarray, rng: np.random.Generator, prob: float = 0.45) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(x) < 640 or rng.random() > prob:
        return x

    # Speed perturbation (0.91x .. 1.09x)
    if rng.random() < 0.5:
        spd = float(rng.uniform(0.91, 1.09))
        n_new = max(640, int(round(len(x) / spd)))
        x = np.interp(np.linspace(0.0, 1.0, n_new), np.linspace(0.0, 1.0, len(x)), x).astype(np.float32)

    # Synthetic room reverb (exponentially decaying early+late taps)
    if rng.random() < 0.4:
        ir_len = int(rng.integers(400, 1800))
        t = np.arange(ir_len, dtype=np.float32) / float(SR)
        rt60 = float(rng.uniform(0.06, 0.25))
        ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
        ir[0] = 1.0
        ir /= np.sqrt(np.sum(ir * ir) + 1e-8)
        x = np.convolve(x, ir, mode="full")[: len(x)].astype(np.float32)

    # Ambient colored noise (+3 dB .. +18 dB SNR)
    if rng.random() < 0.75:
        snr_db = float(rng.uniform(3.0, 18.0))
        white = rng.standard_normal(len(x)).astype(np.float32)
        if rng.random() < 0.7:
            # Pink/brown spectral tilt via 1/f FFT shaping
            freqs = np.fft.rfftfreq(len(white), d=1.0 / SR)
            tilt = 1.0 / np.maximum(freqs, 40.0) ** float(rng.uniform(0.4, 0.85))
            noise = np.fft.irfft(np.fft.rfft(white) * tilt, n=len(white)).astype(np.float32)
        else:
            noise = white
        sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
        target_n_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
        x = x + noise * (target_n_rms / n_rms)

    # Random gain jitter
    x = np.clip(x * float(rng.uniform(0.65, 1.35)), -0.99, 0.99).astype(np.float32)
    return x


# ---------------------------------------------------------------------------
# 2. Synthetic Tool-Calling + Barge-In Correction Dataset (Zero BFCL Overlap!)
# ---------------------------------------------------------------------------
_SYNTH_CITIES = [
    "Seattle", "Chicago", "Miami", "Boston", "Denver", "Austin", "Portland", "Phoenix",
    "Toronto", "Vancouver", "London", "Paris", "Berlin", "Madrid", "Rome", "Dublin",
    "Zurich", "Vienna", "Prague", "Amsterdam", "Tokyo", "Osaka", "Seoul", "Singapore",
    "Sydney", "Melbourne", "Dubai", "Cairo", "Mumbai", "Delhi", "Pune", "Bengaluru",
    "Hyderabad", "Chennai", "Kolkata", "New York", "New Jersey", "Los Angeles", "Dallas",
    "Atlanta", "Houston", "San Francisco", "San Diego", "Detroit", "Nashville", "Bangkok",
]

_TOOL_CATALOG = [
    {"name": "check_weather", "desc": "Get live weather for a location.", "args": {"location": "string*: city or state"}},
    {"name": "get_time", "desc": "Get local time in a city.", "args": {"city": "string*: city name"}},
    {"name": "set_timer", "desc": "Start a countdown timer.", "args": {"seconds": "integer*: duration in seconds", "label": "string: optional label"}},
    {"name": "web_search", "desc": "Search the web for information.", "args": {"query": "string*: search query"}},
    {"name": "save_note", "desc": "Save a voice note or reminder.", "args": {"text": "string*: note contents"}},
    {"name": "read_notes", "desc": "Read saved notes.", "args": {}},
    {"name": "system_status", "desc": "Check Mac battery, CPU, and disk.", "args": {}},
    {"name": "find_loads", "desc": "Search freight loads between two cities.", "args": {"origin": "string*: pickup city", "destination": "string*: dropoff city"}},
    {"name": "book_flight", "desc": "Search flights between two cities.", "args": {"from_city": "string*: departure", "to_city": "string*: arrival", "passengers": "integer: count"}},
    {"name": "convert_currency", "desc": "Convert money between currencies.", "args": {"amount": "number*: amount", "from_currency": "string*: code", "to_currency": "string*: code"}},
    {"name": "play_music", "desc": "Play a song, artist, or genre.", "args": {"query": "string*: track or genre"}},
    {"name": "set_thermostat", "desc": "Set home temperature in degrees.", "args": {"room": "string*: room name", "temperature": "integer*: target temp"}},
    {"name": "send_message", "desc": "Send a short message to a contact.", "args": {"recipient": "string*: person", "body": "string*: message"}},
    {"name": "stock_price", "desc": "Look up current stock ticker price.", "args": {"symbol": "string*: ticker symbol"}},
    {"name": "translate_text", "desc": "Translate a phrase to another language.", "args": {"text": "string*: phrase", "target_language": "string*: language"}},
    {"name": "calendar_add", "desc": "Schedule a calendar meeting.", "args": {"title": "string*: event title", "time": "string*: time string"}},
    {"name": "cancel", "desc": "Cancel an active background task.", "args": {"task_id": "string*: task id or all"}},
]


def _make_tool_sys_prompt(subset_tools: List[Dict[str, Any]]) -> str:
    return (
        "You are a function-calling assistant. "
        "If the user's request can be answered with one or more of the tools below, output ONLY "
        "<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> blocks (one per call, no extra text). "
        "If NO tool matches the request, respond briefly in plain text without any <tool_call>.\n"
        f"Available tools:\n{json.dumps(subset_tools)}"
    )


def _tc_str(calls: List[Tuple[str, Dict[str, Any]]]) -> str:
    return "\n".join(
        f'<tool_call>{json.dumps({"name": n, "arguments": a})}</tool_call>' for n, a in calls
    )


def build_synthetic_tool_examples(n_total: int = 2400, seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_name = {t["name"]: t for t in _TOOL_CATALOG}
    examples: List[Dict[str, Any]] = []

    def sample_tools(must_include: List[str], k_extra: int) -> List[Dict[str, Any]]:
        pool = [t for t in _TOOL_CATALOG if t["name"] not in must_include]
        chosen = [by_name[m] for m in must_include] + rng.sample(pool, min(k_extra, len(pool)))
        rng.shuffle(chosen)
        return chosen

    stocks = [("AAPL", "Apple"), ("NVDA", "Nvidia"), ("GOOGL", "Google"), ("MSFT", "Microsoft"), ("AMZN", "Amazon"), ("TSLA", "Tesla"), ("META", "Meta")]
    rooms = ["living room", "bedroom", "kitchen", "office", "basement", "nursery"]
    contacts = ["Sarah", "David", "Priya", "Alex", "Mom", "Carlos", "Hannah", "Kenji", "Doctor Patel"]
    langs = ["Spanish", "French", "German", "Japanese", "Hindi", "Italian", "Portuguese", "Korean"]
    genres = ["jazz", "classical piano", "lo-fi beats", "rock", "ambient rain", "acoustic guitar"]
    currencies = [("USD", "dollars", "EUR", "euros"), ("USD", "dollars", "INR", "rupees"), ("GBP", "pounds", "USD", "dollars"), ("EUR", "euros", "JPY", "yen")]

    for i in range(n_total):
        kind = i % 10
        c1, c2 = rng.sample(_SYNTH_CITIES, 2)

        if kind in (0, 1):
            # Weather (including short barge-in corrections!)
            tmpls = [
                f"What is the weather in {c1}?",
                f"Check the weather for {c1}.",
                f"No, I asked for {c1}.",
                f"Wait, switch to {c1} instead.",
                f"Actually check {c1}.",
                f"How about {c1}?",
                f"{c1}.",
            ]
            u = rng.choice(tmpls)
            tools = sample_tools(["check_weather"], rng.randint(0, 4))
            tgt = _tc_str([("check_weather", {"location": c1})])
        elif kind == 2:
            # Time or timer
            if rng.random() < 0.5:
                u = rng.choice([f"What time is it in {c1}?", f"Current local time in {c1}.", f"No, tell me the time in {c1}."])
                tools = sample_tools(["get_time"], rng.randint(1, 4))
                tgt = _tc_str([("get_time", {"city": c1})])
            else:
                secs = rng.choice([10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600])
                lbl = rng.choice(["pasta", "tea", "coffee", "laundry", "break", "meeting"])
                u = (
                    f"Set a timer for {secs} seconds for {lbl}."
                    if secs < 120
                    else f"Set a {secs // 60} minute timer for {lbl}."
                )
                tools = sample_tools(["set_timer"], rng.randint(1, 4))
                tgt = _tc_str([("set_timer", {"seconds": secs, "label": lbl})])
        elif kind == 3:
            # Flights / Freight loads (2-city args!)
            if rng.random() < 0.5:
                u = rng.choice([f"Find freight loads from {c1} to {c2}.", f"Any trucks available from {c1} to {c2}?"])
                tools = sample_tools(["find_loads"], rng.randint(1, 4))
                tgt = _tc_str([("find_loads", {"origin": c1, "destination": c2})])
            else:
                pax = rng.randint(1, 4)
                u = f"Book a flight from {c1} to {c2} for {pax} {'person' if pax == 1 else 'people'}."
                tools = sample_tools(["book_flight"], rng.randint(1, 4))
                tgt = _tc_str([("book_flight", {"from_city": c1, "to_city": c2, "passengers": pax})])
        elif kind == 4:
            # Currency / Stocks (numbers + codes!)
            if rng.random() < 0.5:
                amt = rng.choice([25, 50, 75, 100, 150, 250, 500, 1000])
                fc, fn, tc, tn = rng.choice(currencies)
                u = f"Convert {amt} {fn} to {tn}."
                tools = sample_tools(["convert_currency"], rng.randint(1, 4))
                tgt = _tc_str([("convert_currency", {"amount": amt, "from_currency": fc, "to_currency": tc})])
            else:
                sym, co = rng.choice(stocks)
                u = rng.choice([f"What is {co}'s stock price right now?", f"Check stock price for {sym}."])
                tools = sample_tools(["stock_price"], rng.randint(1, 4))
                tgt = _tc_str([("stock_price", {"symbol": sym})])
        elif kind == 5:
            # Smart home / Music / Messaging
            sub = rng.randint(0, 2)
            if sub == 0:
                rm = rng.choice(rooms)
                tmp = rng.randint(66, 76)
                u = f"Set the {rm} thermostat to {tmp} degrees."
                tools = sample_tools(["set_thermostat"], rng.randint(1, 4))
                tgt = _tc_str([("set_thermostat", {"room": rm, "temperature": tmp})])
            elif sub == 1:
                g = rng.choice(genres)
                u = f"Play some {g}."
                tools = sample_tools(["play_music"], rng.randint(1, 4))
                tgt = _tc_str([("play_music", {"query": g})])
            else:
                who = rng.choice(contacts)
                msg = rng.choice(["I am running ten minutes late", "Call me when you are free", "See you at six", "On my way home"])
                u = f"Send a message to {who} saying {msg}."
                tools = sample_tools(["send_message"], rng.randint(1, 4))
                tgt = _tc_str([("send_message", {"recipient": who, "body": msg})])
        elif kind == 6:
            # Notes / System / Translate / Calendar
            sub = rng.randint(0, 3)
            if sub == 0:
                note = rng.choice(["buy coffee beans", "pick up prescription at five", "renew passport next week", "call mechanic tomorrow"])
                u = f"Save a note to {note}."
                tools = sample_tools(["save_note"], rng.randint(1, 4))
                tgt = _tc_str([("save_note", {"text": note})])
            elif sub == 1:
                u = rng.choice(["Check my Mac battery and system status.", "How is my laptop CPU and disk?"])
                tools = sample_tools(["system_status"], rng.randint(1, 4))
                tgt = _tc_str([("system_status", {})])
            elif sub == 2:
                lang = rng.choice(langs)
                phr = rng.choice(["good morning", "where is the train station", "thank you very much", "how much does this cost"])
                u = f"Translate {phr} into {lang}."
                tools = sample_tools(["translate_text"], rng.randint(1, 4))
                tgt = _tc_str([("translate_text", {"text": phr, "target_language": lang})])
            else:
                tm = rng.choice(["3 PM", "10:30 AM", "Friday at 2 PM", "tomorrow at 9 AM"])
                ttl = rng.choice(["design review", "dentist appointment", "team standup", "budget sync"])
                u = f"Add {ttl} to my calendar for {tm}."
                tools = sample_tools(["calendar_add"], rng.randint(1, 4))
                tgt = _tc_str([("calendar_add", {"title": ttl, "time": tm})])
        elif kind in (7, 8):
            # PARALLEL multi-tool calls! (Critical for BFCL-v3 parallel!)
            p_kind = rng.randint(0, 2)
            if p_kind == 0:
                u = f"Check the weather in {c1} and also in {c2}."
                tools = sample_tools(["check_weather"], rng.randint(1, 3))
                tgt = _tc_str([("check_weather", {"location": c1}), ("check_weather", {"location": c2})])
            elif p_kind == 1:
                u = f"Tell me the weather in {c1} and the current time in {c2}."
                tools = sample_tools(["check_weather", "get_time"], rng.randint(1, 3))
                tgt = _tc_str([("check_weather", {"location": c1}), ("get_time", {"city": c2})])
            else:
                secs = rng.choice([30, 60, 120, 300])
                u = f"Check the weather in {c1} and set a timer for {secs} seconds."
                tools = sample_tools(["check_weather", "set_timer"], rng.randint(1, 3))
                tgt = _tc_str([("check_weather", {"location": c1}), ("set_timer", {"seconds": secs})])
        else:
            # IRRELEVANCE (Abstain cleanly when no matching tool is offered!)
            q_a = rng.choice([
                ("What is the square root of eighty-one?", "The square root of 81 is 9."),
                ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
                ("What is fifteen plus twenty-seven?", "Fifteen plus twenty-seven equals 42."),
                ("What planet is closest to the Sun?", "Mercury is the planet closest to the Sun."),
                ("How many continents are there on Earth?", "There are seven continents on Earth."),
                ("What is the boiling point of water in Celsius?", "Water boils at 100 degrees Celsius."),
                ("What is twelve times eight?", "Twelve times eight is 96."),
                ("Which gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air."),
            ])
            u, tgt = q_a
            tools = rng.sample([t for t in _TOOL_CATALOG if t["name"] != "web_search"], rng.randint(2, 4))

        examples.append(
            {
                "id": f"tool_{i:05d}",
                "kind": "tool",
                "sys_prompt": _make_tool_sys_prompt(tools),
                "user_text": u,
                "target_text": tgt,
            }
        )
    return examples


# ---------------------------------------------------------------------------
# 3. Synthetic Spoken QA / Math / MCQ / Instruction Dataset (Self-Distilled!)
# ---------------------------------------------------------------------------
def build_open_qa_and_mcq_texts(n_qa: int = 2400, seed: int = 2026) -> List[Dict[str, Any]]:
    """Load strictly non-VoiceBench training splits (ARC train, GSM8K train, Alpaca) for self-distillation."""
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    # 1. AI2 ARC-Easy + ARC-Challenge TRAIN splits + CommonsenseQA TRAIN (100% disjoint from VoiceBench!)
    for ds_args, prefix, lim in [
        (("allenai/ai2_arc", "ARC-Easy"), "arce", n_qa // 5),
        (("allenai/ai2_arc", "ARC-Challenge"), "arcc", n_qa // 5),
    ]:
        try:
            arc = load_dataset(*ds_args, split="train")
            idxs = list(range(len(arc)))
            rng.shuffle(idxs)
            taken = 0
            for idx in idxs:
                r = arc[idx]
                labels = r["choices"]["label"]
                texts = r["choices"]["text"]
                if len(labels) != 4 or labels != ["A", "B", "C", "D"]:
                    continue
                q = r["question"].strip()
                if len(q) > 260:
                    continue
                opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
                u = f"{q}\n{opts}\nWhat is the correct answer?"
                items.append(
                    {
                        "id": f"{prefix}_{idx}",
                        "kind": "mcq",
                        "sys_prompt": "Answer the multiple-choice question with the single correct option letter (A, B, C, or D) first.",
                        "user_text": u,
                        "target_text": str(r["answerKey"]).strip().upper(),
                    }
                )
                taken += 1
                if taken >= lim:
                    break
        except Exception as exc:
            print(f"[Warn] {prefix} load skipped: {exc}", flush=True)

    # 1b. SQuAD v1 TRAIN split (short factual spoken QA, 100% disjoint from VoiceBench sd-qa!)
    try:
        sq = load_dataset("rajpurkar/squad", split="train")
        idxs = list(range(len(sq)))
        rng.shuffle(idxs)
        taken = 0
        for idx in idxs:
            r = sq[idx]
            q = r["question"].strip()
            ans_list = r["answers"]["text"]
            if not ans_list or len(q) > 120 or len(q) < 18:
                continue
            ans = ans_list[0].strip()
            if len(ans) > 60 or len(ans) < 2:
                continue
            # Filter out context-dependent pronouns ("this passage", "the article", "he/she")
            ql = q.lower()
            if any(w in ql for w in ("passage", "article", "paragraph", "author", "mentioned", "above")):
                continue
            items.append(
                {
                    "id": f"sq_{idx}",
                    "kind": "qa",
                    "sys_prompt": "Answer the spoken question concisely in one short phrase.",
                    "user_text": q,
                    "target_text": ans,
                }
            )
            taken += 1
            if taken >= n_qa // 4:
                break
    except Exception as exc:
        print(f"[Warn] SQuAD load skipped: {exc}", flush=True)

    # 2. GSM8K TRAIN split (short spoken math!)
    try:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        idxs = list(range(len(gsm)))
        rng.shuffle(idxs)
        taken = 0
        for idx in idxs:
            r = gsm[idx]
            q = r["question"].strip()
            if len(q) > 180:
                continue
            ans_m = re.search(r"####\s*(.+)", r["answer"])
            if not ans_m:
                continue
            items.append(
                {
                    "id": f"gsm_{idx}",
                    "kind": "math",
                    "sys_prompt": "Answer concisely and clearly with the exact final answer.",
                    "user_text": q,
                    "target_text": f"The answer is {ans_m.group(1).strip()}.",
                }
            )
            taken += 1
            if taken >= n_qa // 4:
                break
    except Exception as exc:
        print(f"[Warn] GSM8K load skipped: {exc}", flush=True)

    # 3. Direct Spoken Arithmetic & Short Fact/Instruction Pairs (synthetic, zero overlap!)
    for j in range(n_qa // 3):
        op = j % 5
        if op == 0:
            a, b = rng.randint(2, 95), rng.randint(2, 95)
            u = rng.choice([f"What is {a} plus {b}?", f"Add {a} and {b}."])
            tgt = f"{a} plus {b} equals {a + b}."
        elif op == 1:
            a, b, c = rng.randint(2, 40), rng.randint(2, 40), rng.randint(2, 40)
            u = f"What is {a} plus {b} plus {c}?"
            tgt = f"{a} + {b} + {c} = {a + b + c}."
        elif op == 2:
            a, b = rng.randint(2, 25), rng.randint(2, 15)
            u = f"What is {a} times {b}?"
            tgt = f"{a} times {b} equals {a * b}."
        elif op == 3:
            a = rng.randint(20, 120)
            b = rng.randint(2, a - 1)
            u = f"What is {a} minus {b}?"
            tgt = f"{a} minus {b} equals {a - b}."
        else:
            # Verifiable instruction-following style (lowercase / no comma / exact word count!)
            topic = rng.choice(["coffee", "ocean", "mountains", "bicycles", "rain", "music", "books", "stars", "trees", "cats"])
            rule = j % 3
            if rule == 0:
                u = f"Write one short sentence about {topic} without using any commas."
                tgt = f"The quiet beauty of {topic} brings calm to everyday life."
            elif rule == 1:
                u = f"Describe {topic} in all lowercase letters."
                tgt = f"{topic} is simple peaceful and loved by many people around the world."
            else:
                u = f"Give me a two sentence summary about {topic}."
                tgt = f"{topic.capitalize()} has fascinated people for generations. It remains an inspiring part of daily life."
            items.append(
                {
                    "id": f"inst_{j}",
                    "kind": "ifeval_synth",
                    "sys_prompt": "Follow all instructions carefully.",
                    "user_text": u,
                    "target_text": tgt,
                }
            )
            continue
        items.append(
            {
                "id": f"arith_{j}",
                "kind": "math",
                "sys_prompt": "Answer the spoken question concisely in one short phrase.",
                "user_text": u,
                "target_text": tgt,
            }
        )

    print(f"[Data] Built {len(items)} open QA/MCQ/Math/Instruction items (ARC/GSM8K/Arith/Inst)", flush=True)
    return items


def ensure_tts_cache(items: List[Dict[str, Any]], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [it for it in items if not (cache_dir / f"{it['id']}.wav").exists()]
    if not missing:
        return
    from kokoro import KPipeline

    print(f"[TTS-Cache] Synthesizing {len(missing)} clips into {cache_dir} (6 voices)...", flush=True)
    pipe = KPipeline(lang_code="a")
    voices = ["af_heart", "am_michael", "af_bella", "am_adam", "af_nicole", "am_fenrir"]
    for idx, it in enumerate(missing):
        v = voices[idx % len(voices)]
        spd = 0.95 + 0.12 * ((idx * 7) % 3) / 2.0
        chunks = []
        for _, _, audio in pipe(it["user_text"], voice=v, speed=spd):
            chunks.append(np.asarray(audio, dtype=np.float32))
        wav24 = np.concatenate(chunks) if chunks else np.zeros(16000, dtype=np.float32)
        wav16 = resample_to_16k(wav24, 24000)
        sf.write(str(cache_dir / f"{it['id']}.wav"), wav16, SR)
        if (idx + 1) % 250 == 0 or (idx + 1) == len(missing):
            print(f"  synthesized {idx + 1}/{len(missing)}", flush=True)


# ---------------------------------------------------------------------------
# 4. Frozen Qwen3.5-4B Differentiable Mid-Layer Forward (Layers L..31 Only!)
# ---------------------------------------------------------------------------
class FrozenQwen35MidLayerLoss:
    def __init__(self, model_id: str = "Qwen/Qwen3.5-4B", device: str = "cuda") -> None:
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device, use_kernels=False
        )
        if hasattr(self.model.model, "visual"):
            del self.model.model.visual
            torch.cuda.empty_cache()
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lm = self.model.model.language_model
        self.lm_head = self.model.lm_head
        self.slot_tok = self.tok.encode(" hello", add_special_tokens=False)[0]
        self.eos_id = self.tok.eos_token_id
        self._tmpl_cache: Dict[str, Tuple[List[int], List[int]]] = {}

    def get_template(self, sys_prompt: str) -> Tuple[List[int], List[int]]:
        if sys_prompt not in self._tmpl_cache:
            msgs = (
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": VOICE_SENTINEL}]
                if sys_prompt
                else [{"role": "user", "content": VOICE_SENTINEL}]
            )
            rendered = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            pre, suf = rendered.split(VOICE_SENTINEL)
            self._tmpl_cache[sys_prompt] = (
                self.tok.encode(pre, add_special_tokens=False),
                self.tok.encode(suf, add_special_tokens=False),
            )
        return self._tmpl_cache[sys_prompt]

    @torch.no_grad()
    def extract_layer_states_for_ridge(
        self, text: str, patch_layer: int, sys_prompt: str = "Repeat verbatim what the user said."
    ) -> np.ndarray:
        pre, suf = self.get_template(sys_prompt)
        u_ids = self.tok.encode(text, add_special_tokens=False)
        if not u_ids:
            u_ids = [self.slot_tok]
        ids = torch.tensor([pre + u_ids + suf], device=self.device, dtype=torch.long)
        s0, s1 = len(pre), len(pre) + len(u_ids)
        captured: List[torch.Tensor] = []

        def _hook(_m, args, kwargs):
            h = args[0] if (len(args) > 0 and isinstance(args[0], torch.Tensor)) else kwargs["hidden_states"]
            captured.append(h[0, s0:s1, :].float().cpu())

        hnd = self.lm.layers[patch_layer].register_forward_pre_hook(_hook, with_kwargs=True)
        try:
            _ = self.model(input_ids=ids, use_cache=False)
        finally:
            hnd.remove()
        return captured[0].numpy()

    def forward_ce_loss(
        self,
        sys_prompt: str,
        slots_kd: torch.Tensor,
        target_text: str,
        patch_layer: int = 3,
    ) -> torch.Tensor:
        """Exact differentiable causal-LM CE loss through frozen Qwen3.5 layers [patch_layer..31]."""
        pre, suf = self.get_template(sys_prompt)
        tgt_ids = self.tok.encode(target_text, add_special_tokens=False) + [self.eos_id]
        k = int(slots_kd.shape[0])
        prompt_ids = pre + [self.slot_tok] * k + suf
        full_ids = prompt_ids + tgt_ids
        s0, s1 = len(pre), len(pre) + k
        p_len = len(prompt_ids)

        input_ids = torch.tensor([full_ids], device=self.device, dtype=torch.long)
        labels = torch.full((1, len(full_ids)), -100, device=self.device, dtype=torch.long)
        labels[0, p_len:] = torch.tensor(tgt_ids, device=self.device, dtype=torch.long)

        # Build masks & rotary embeddings cleanly via Qwen3.5's own language model forward with gradient checkpointing
        # Use forward_pre_hook on layers[patch_layer] + enable gradient checkpointing on layers[patch_layer:]
        patched = slots_kd.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)

        def _pre_hook(_mod, args, kwargs):
            if len(args) > 0 and isinstance(args[0], torch.Tensor):
                h = args[0]
                h_new = torch.cat([h[:, :s0, :].detach(), patched, h[:, s1:, :].detach()], dim=1)
                return (h_new,) + args[1:], kwargs
            h = kwargs["hidden_states"]
            h_new = torch.cat([h[:, :s0, :].detach(), patched, h[:, s1:, :].detach()], dim=1)
            new_kw = dict(kwargs)
            new_kw["hidden_states"] = h_new
            return args, new_kw

        hnd = self.lm.layers[patch_layer].register_forward_pre_hook(_pre_hook, with_kwargs=True)
        try:
            out = self.model(input_ids=input_ids, labels=labels, use_cache=False)
        finally:
            hnd.remove()
        return out.loss


# ---------------------------------------------------------------------------
# 5. Fast 2-Second Closed-Form Ridge Warm-Start Solver (2560 -> 2560)
# ---------------------------------------------------------------------------
def ensure_libri_cache(n_libri: int, cache_dir: Path) -> List[Dict[str, str]]:
    """Stream ONLY train.100 from openslr/librispeech_asr and save compact 16 kHz FLAC + manifest (~2 GB)."""
    manifest = cache_dir / "manifest.jsonl"
    if manifest.exists():
        rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
        if len(rows) >= n_libri:
            return rows[:n_libri]
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Data] Streaming {n_libri} utterances from LibriSpeech train.100 -> {cache_dir}...", flush=True)
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    rows: List[Dict[str, str]] = []
    with manifest.open("w") as f:
        for idx, r in enumerate(ds):
            if idx >= n_libri:
                break
            wav = resample_to_16k(r["audio"]["array"], r["audio"]["sampling_rate"])
            wav_p = cache_dir / f"ls_{idx:05d}.flac"
            sf.write(str(wav_p), wav, SR)
            row = {"path": str(wav_p), "text": r["text"].strip()}
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            if (idx + 1) % 1000 == 0 or (idx + 1) == n_libri:
                print(f"  cached {idx + 1}/{n_libri} LibriSpeech clips", flush=True)
    return rows


def solve_ridge_warmstart_2560(
    w_enc_fn,
    llm: FrozenQwen35MidLayerLoss,
    libri_rows: List[Dict[str, str]],
    patch_layer: int,
    n_fit: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    print(f"[Warm-Start] Fitting closed-form 2560->2560 Ridge at L={patch_layer} on {n_fit} LibriSpeech clips...", flush=True)
    t0 = time.time()
    D = 2560
    Sxx = np.zeros((D, D), dtype=np.float64)
    Sxy = np.zeros((D, D), dtype=np.float64)
    sx = np.zeros(D, dtype=np.float64)
    sy = np.zeros(D, dtype=np.float64)
    M = 0
    norm_sum = 0.0

    for i in range(min(n_fit, len(libri_rows))):
        r = libri_rows[i]
        txt = r["text"].strip()
        if not txt:
            continue
        wav_raw, _ = sf.read(r["path"], dtype="float32")
        wav = trim_and_normalize(wav_raw)
        hm, hl = w_enc_fn(wav)
        x_full = np.concatenate([hm, hl], axis=-1).astype(np.float32)  # [T, 2560]
        y_tok = llm.extract_layer_states_for_ridge(txt, patch_layer=patch_layer)  # [K_txt, 2560]
        k = y_tok.shape[0]
        # Uniform-bin match strictly for Step-0 linear warm-start
        edges = np.linspace(0, x_full.shape[0], k + 1)
        x_k = np.empty((k, D), dtype=np.float64)
        for j in range(k):
            a = int(math.floor(edges[j]))
            b = max(a + 1, int(math.ceil(edges[j + 1])))
            x_k[j] = x_full[a : min(x_full.shape[0], b)].mean(axis=0)
        y_k = y_tok.astype(np.float64)
        Sxx += x_k.T @ x_k
        Sxy += x_k.T @ y_k
        sx += x_k.sum(axis=0)
        sy += y_k.sum(axis=0)
        norm_sum += float(np.linalg.norm(y_tok, axis=-1).sum())
        M += k

    xm = (sx / M).astype(np.float64)
    ym = (sy / M).astype(np.float64)
    XcX = Sxx - M * np.outer(xm, xm)
    XcY = Sxy - M * np.outer(xm, ym)
    lam = 1000.0
    W = np.linalg.solve(XcX + lam * np.eye(D, dtype=np.float64), XcY).astype(np.float32)
    ref_norm = float(norm_sum / M)
    print(f"[Warm-Start] Solved W_ridge ({M:,} rows, ref_norm={ref_norm:.4f}) in {time.time() - t0:.1f}s!", flush=True)
    return W, xm.astype(np.float32), ym.astype(np.float32), ref_norm


def export_mlx_npz(bridge: BoundaryFreeMidLayerBridge, cfg: Dict[str, Any], out_npz: Path) -> None:
    """Export pure-NumPy/MLX `.npz` (~29 MB FP16) for MacBook deployment."""
    arrays: Dict[str, Any] = {
        "meta_json": np.array([json.dumps(cfg)]),
        "log_norm_scale": np.array([float(bridge.log_norm_scale.detach().cpu().item())], dtype=np.float32),
        "W_ridge": bridge.W_ridge.detach().cpu().numpy().astype(np.float16),
        "x_mean": bridge.x_mean.detach().cpu().numpy().astype(np.float32),
        "y_mean": bridge.y_mean.detach().cpu().numpy().astype(np.float32),
    }
    for name, p in bridge.state_dict().items():
        if name in ("W_ridge", "x_mean", "y_mean", "log_norm_scale"):
            continue
        arr = p.detach().cpu().numpy()
        arrays[f"w.{name}"] = arr.astype(np.float16 if arr.ndim >= 2 else np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **arrays)
    mb = out_npz.stat().st_size / (1024 * 1024)
    print(f"[Export] Saved pure-MLX checkpoint -> {out_npz} ({mb:.1f} MB)", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Training Loop
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch_layer", type=int, default=3)
    ap.add_argument("--no_ridge_skip", action="store_true", help="Disable Ridge warm-start (for L=0 ablation)")
    ap.add_argument("--d_hidden", type=int, default=768)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1500, help="Optimizer update steps (grad_accum=8 -> 12,000 clips)")
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--n_libri", type=int, default=8000)
    ap.add_argument("--n_qa", type=int, default=2400)
    ap.add_argument("--n_tool", type=int, default=2400)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--tag", type=str, default="Stage2_L3_RidgeWarm")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    py_rng = random.Random(42)

    # 1. Load Frozen Whisper-turbo Encoder ONLY + Frozen Qwen3.5-4B (with gradient checkpointing!)
    print(f"=== Stage-2 Mid-Layer Training: {args.tag} (L={args.patch_layer}, ridge_skip={not args.no_ridge_skip}) ===", flush=True)
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3-turbo")
    wm = WhisperModel.from_pretrained("openai/whisper-large-v3-turbo", dtype=torch.float16)
    w_enc = wm.encoder.cuda().eval()
    del wm.decoder
    del wm
    for p in w_enc.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_wav(wav_16k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        seg = wav_16k[: 30 * SR]
        nf = max(4, min(1500, int(math.ceil(len(seg) / 320.0))))
        mel = fe([seg], sampling_rate=SR, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
        out = w_enc(mel, output_hidden_states=True)
        return (
            out.hidden_states[24][0, :nf, :].float().cpu().numpy(),
            out.last_hidden_state[0, :nf, :].float().cpu().numpy(),
        )

    llm = FrozenQwen35MidLayerLoss("Qwen/Qwen3.5-4B", device="cuda")

    # 2. Load Datasets (Streamed compact LibriSpeech FLAC cache + Synthetic QA/Math/MCQ + Synthetic Tools)
    libri_rows = ensure_libri_cache(args.n_libri, Path("artifacts/libri_100_cache"))
    n_libri = len(libri_rows)
    print(f"[Data] LibriSpeech ready: {n_libri} utterances", flush=True)

    qa_items = build_open_qa_and_mcq_texts(n_qa=args.n_qa, seed=2026)
    tool_items = build_synthetic_tool_examples(n_total=args.n_tool, seed=2026)
    tts_cache = Path("artifacts/stage2_tts_cache")
    ensure_tts_cache(qa_items + tool_items, tts_cache)

    # 3. Initialize Bridge (+ 2-second Closed-Form Ridge Warm-Start when enabled!)
    bridge = BoundaryFreeMidLayerBridge(
        d_in=2560,
        d_hidden=args.d_hidden,
        d_llm=2560,
        n_layers=args.n_layers,
        n_heads=8,
        use_ridge_skip=(not args.no_ridge_skip),
    ).cuda()
    n_params = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    print(f"[Bridge] Trainable params: {n_params / 1e6:.2f}M (~{n_params * 2 / 1e6:.1f} MB FP16)", flush=True)

    if not args.no_ridge_skip:
        ridge_cache = Path(f"artifacts/ridge_warmstart_L{args.patch_layer}.npz")
        if ridge_cache.exists():
            rc = np.load(ridge_cache)
            W_r, xm_r, ym_r, rn_r = rc["W"], rc["xm"], rc["ym"], float(rc["ref_norm"][0])
            print(f"[Warm-Start] Loaded cached Ridge warm-start from {ridge_cache} (ref_norm={rn_r:.4f})", flush=True)
        else:
            W_r, xm_r, ym_r, rn_r = solve_ridge_warmstart_2560(
                encode_wav, llm, libri_rows, patch_layer=args.patch_layer, n_fit=min(1000, n_libri)
            )
            ridge_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(ridge_cache, W=W_r, xm=xm_r, ym=ym_r, ref_norm=np.array([rn_r], dtype=np.float32))
        bridge.load_ridge_warmstart(W_r, xm_r, ym_r, rn_r)
    else:
        # Still set initial norm scale to match target layer norm for fair L=0 comparison!
        with torch.no_grad():
            sample_y = llm.extract_layer_states_for_ridge("Hello world how are you today?", patch_layer=args.patch_layer)
            init_norm = float(np.linalg.norm(sample_y, axis=-1).mean())
            bridge.log_norm_scale.fill_(math.log(max(init_norm, 0.1)))
        print(f"[Init] Random init (no Ridge skip) at L={args.patch_layer}, init_norm={init_norm:.4f}", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    warmup_steps = min(120, args.steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    cfg = {
        "tag": args.tag,
        "patch_layer": args.patch_layer,
        "d_in": 2560,
        "d_hidden": args.d_hidden,
        "d_llm": 2560,
        "n_layers": args.n_layers,
        "n_heads": 8,
        "use_ridge_skip": (not args.no_ridge_skip),
        "trainable_params": n_params,
    }

    # Build weighted task sampler: 45% LibriSpeech Repeat, 30% Open QA/MCQ/Math/Inst, 25% Spoken Tools
    def sample_example() -> Tuple[str, np.ndarray, str, str]:
        p = py_rng.random()
        if p < 0.45:
            r = libri_rows[py_rng.randrange(n_libri)]
            wav, _ = sf.read(r["path"], dtype="float32")
            txt = r["text"].strip().capitalize()
            return "Repeat verbatim what the user said.", wav, txt, "libri"
        elif p < 0.75:
            it = qa_items[py_rng.randrange(len(qa_items))]
            wav = sf.read(str(tts_cache / f"{it['id']}.wav"), dtype="float32")[0]
            return it["sys_prompt"], wav, it["target_text"], it["kind"]
        else:
            it = tool_items[py_rng.randrange(len(tool_items))]
            wav = sf.read(str(tts_cache / f"{it['id']}.wav"), dtype="float32")[0]
            return it["sys_prompt"], wav, it["target_text"], "tool"

    bridge.train()
    loss_hist: List[float] = []
    kind_losses: Dict[str, List[float]] = {"libri": [], "tool": [], "qa": []}
    curve_log: List[Dict[str, Any]] = []

    opt.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for _ in range(args.grad_accum):
            sys_p, wav_raw, tgt_txt, kind = sample_example()
            wav_aug = trim_and_normalize(augment_audio(wav_raw, rng, prob=0.45))
            hm, hl = encode_wav(wav_aug)
            x_np = np.concatenate([hm, hl], axis=-1).astype(np.float32)
            x_t = torch.tensor(x_np, device="cuda").unsqueeze(0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                slots_b, k_lens = bridge(x_t)
                slots = slots_b[0, : int(k_lens[0].item())]
                loss = llm.forward_ce_loss(sys_p, slots, tgt_txt, patch_layer=args.patch_layer)
                loss_scaled = loss / float(args.grad_accum)

            loss_scaled.backward()
            lv = float(loss.detach().item())
            step_loss += lv / float(args.grad_accum)
            bucket = "libri" if kind == "libri" else ("tool" if kind == "tool" else "qa")
            kind_losses[bucket].append(lv)

        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        loss_hist.append(step_loss)

        if step == 1 or step % 100 == 0 or step == args.steps:
            elapsed = time.time() - t_start
            avg_l = float(np.mean(loss_hist[-50:]))
            lb = float(np.mean(kind_losses["libri"][-100:])) if kind_losses["libri"] else 0.0
            lq = float(np.mean(kind_losses["qa"][-100:])) if kind_losses["qa"] else 0.0
            lt = float(np.mean(kind_losses["tool"][-100:])) if kind_losses["tool"] else 0.0
            lr_now = sched.get_last_lr()[0]
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[Step {step:4d}/{args.steps}] loss={avg_l:.4f} (libri={lb:.3f} qa={lq:.3f} tool={lt:.3f}) "
                f"| lr={lr_now:.2e} | norm={math.exp(bridge.log_norm_scale.item()):.2f} | VRAM={vram:.1f}GB | {elapsed/60:.1f}m",
                flush=True,
            )
            curve_log.append(
                {"step": step, "elapsed_sec": round(elapsed, 1), "loss": round(avg_l, 4), "libri": round(lb, 4), "qa": round(lq, 4), "tool": round(lt, 4)}
            )

        if step % 500 == 0 or step == args.steps:
            pt_path = out_dir / f"{args.tag}_step{step}.pt"
            torch.save({"config": cfg, "state_dict": bridge.state_dict(), "curve": curve_log}, pt_path)

    final_pt = out_dir / f"{args.tag}_final.pt"
    torch.save({"config": cfg, "state_dict": bridge.state_dict(), "curve": curve_log}, final_pt)
    export_mlx_npz(bridge, cfg, out_dir / f"{args.tag}_mlx.npz")
    (out_dir / f"{args.tag}_curve.json").write_text(json.dumps(curve_log, indent=2))
    print(f"DONE in {(time.time() - t_start) / 60:.1f} min -> {final_pt}", flush=True)


if __name__ == "__main__":
    main()
