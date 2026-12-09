# L3Voice-4B — Local Full-Duplex Mid-Layer (`L=3`) Voice Agent

> **Hugging Face Weights (46 MB MLX / 92 MB PyTorch):** [`aswincsekar/L3Voice-4B`](https://huggingface.co/aswincsekar/L3Voice-4B)  
> **Paper PDF (arXiv-ready, 13 pages):** [Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents](paper/main.pdf) (`paper/arxiv_submission.tar.gz`)

**L3Voice-4B** is a **3.15 GB MLX** local, hands-free full-duplex tool-using voice agent for Apple Silicon Macs. Instead of projecting speech into the LLM's discrete input embeddings (`L=0`), it injects frozen `openai/whisper-large-v3-turbo` **encoder-only** features directly into **Layer 3 (`L=3`)** of frozen 4-bit `Qwen3.5-4B` via a **46 MB (`17.68M`-param)** bridge — with **zero Whisper text decoder in memory**, native macOS **`VoiceProcessingIO`** bare-speaker hardware AEC, automatic Bluetooth headset support, and async `<tool_call>` live tools.

---

## Benchmarks (Spoken BFCL-v3 & Official `hlt-lab/voicebench`)

All local rows use identical frozen `Qwen/Qwen3.5-4B` weights and greedy decoding (zero prompt leakage).

| System | Total / Bridge Params | RAM / VRAM | Speech Data | L4 Latency | **BFCL Pass@1** | **BFCL Func** | **BFCL Arg** | **VoiceBench 6-Sub** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle Text (`Qwen3.5-4B`) | 4B / — | 8 GB | — | 590 ms | 62.5% | 76.7% | 72.1% | 62.8% |
| Cascaded `Whisper-turbo` → LLM | 4.8B / — | 10 GB | 680k hrs | 966 ms | 55.8% | 75.8% | 68.9% | 60.6% |
| NVIDIA NemotronLabs-VoiceChat-11B *(pub.)*\* | 11B | ≥80 GB H100 | 550k hrs | ~450 ms (H100) | 33.0% | — | 44.2% | 55.1\* |
| `L=0` KL Ablation (identical bridge) | 4.6B / 17.7M | 3.15 GB MLX | ~35 hrs | 1,734 ms | 2.5% | 34.6% | 17.2% | 13.3% |
| `L=3` Hard CE (Run 1) | 4.6B / 17.7M | 3.15 GB MLX | ~35 hrs | 591 ms | 36.3% | 65.8% | 58.7% | 28.7% |
| **L3Voice-4B — Direct `L=3` (Ours)** | **4.6B / 17.7M (46 MB)** | **3.15 GB MLX** | **~35 hrs** | **597 ms** | **52.5%** *(Simple 70.0%)* | **77.1%** *(Simple 98.3%)* | **70.2%** *(Simple 86.1%)* | 28.5% |
| **L3Voice-4B — `L=3` Self-Echo (Ours)** | **4.6B / 17.7M (46 MB)** | **3.15 GB MLX** | **~35 hrs** | — | — | — | — | **51.3%** *(Adv 100%, OBQA 60%, IFEval 52%)* |

*\*VoiceChat-11B reports 10-subset VoiceBench with native speech output on H100; our local suite evaluates 6 VoiceBench subsets and 240 Spoken BFCL-v3 items.*

### Why It Matters
- **Mid-layer (`L=3`) beats `L=0` by +50.0 pp Spoken BFCL Pass@1** (5.7× lower KL) under the exact same 17.68M bridge and ~\$2 single-L4 training budget.
- **Beats a full `Whisper-turbo` ASR cascade on tool accuracy** (`77.1%` Func / `70.2%` Arg) while running **369 ms faster** with the Whisper decoder deleted.
- **Zero-Whisper-decoder `L=3` Self-Echo** jumps 6-subset VoiceBench by **+22.8 pp** to **51.3%** (`100%` AdvBench) and unlocks clean 3-turn memory and negation handling.
- **Kernel Hardware AEC beats neural mid-layer AEC** on bare MacBook speakers (`100%` barge-in recall vs. `0%` for a neural `L=4` AEC projector under a 145 ms room IR).

---

## Quick Start (Apple Silicon Mac)

### 1. Install
```bash
git clone https://github.com/aswincsekar/l3-voice
cd l3-voice
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
*(Requires Xcode Command Line Tools (`swiftc`) for bare-speaker `VoiceProcessingIO` hardware AEC.)*

### 2. Dry-Run Verification (No Microphone Required!)
`l3voice_4b_mlx.npz` (46 MB) is auto-downloaded from [`aswincsekar/L3Voice-4B`](https://huggingface.co/aswincsekar/L3Voice-4B) if not already in `checkpoints/`:

```bash
# Instant CPU-only sanity check (<1 s)
python dry_run.py --quick

# Full Apple Silicon Pure-MLX dry-run (QA + Multi-Turn + Tool Calling + Negation Safety)
python dry_run.py

# Unit tests
python -m pytest tests/ -v
```

### 3. Run the Hands-Free Full-Duplex Voice Agent
```bash
# Default: L=3 Self-Echo mode (3-turn memory, negation-safe, zero Whisper decoder, 3.15 GB MLX)
python l3voice_live.py

# Ultra-low-latency 1-pass Direct L=3 mode (~440 ms Mac E2E TTFA)
python l3voice_live.py --mode direct

# Optional: while wearing Bluetooth headphones, use MacBook mic + full-quality A2DP headphone output
python l3voice_live.py --input_device "MacBook Pro Microphone"
```

---

## Repository Structure

| Path | Role |
|---|---|
| `l3voice_live.py` | Live hands-free full-duplex voice agent (Pure MLX INT8 Whisper encoder + 46 MB `L3Voice-4B` bridge + 4-bit `Qwen3.5-4B` + async tools + Kokoro-82M) |
| `dry_run.py` | 1-command dry-run & verification script (`--quick` CPU check or full MLX end-to-end test) |
| `mlx_audio_frontend.py` | 100% standalone Pure-MLX Whisper encoder (encoder-only) + `L3Voice-4B` 12.5 Hz bridge |
| `audio/vpio_duplex.swift`, `audio/vpio_client.py` | Native macOS CoreAudio `VoiceProcessingIO` hardware AEC bridge (`ch=9 -> ch0`, `<20 ms` mute) |
| `audio/runtime_utils.py`, `audio/aec.py` | Self-contained TTS wrapper, streaming barge-in player, trimming/pooling helpers, and software AEC |
| `agents/background_worker.py`, `agents/real_tools.py` | Async parallel tool runner + 10 zero-API-key live tools (weather, clock, web, wiki, timer, notes, Mac status, loads) |
| `training/` | Single-L4 training & evaluation scripts (`train_stage2_ce.py`, `train_stage2_kl.py`, `eval_voicebench_bfcl.py`) |
| `paper/` | arXiv paper (`main.tex`, `main.pdf`, `references.bib`, `generate_figures.py`, `figures/*.pdf`, `arxiv_submission.tar.gz`) |
| `tests/test_l3voice.py` | Automated unit test suite |

---

## Training & Reproducibility (1× NVIDIA L4 24GB, ~\$2)
```bash
# Run 1: Stage-2 Hard CE warm-start
python training/train_stage2_ce.py

# Run 2: Stage-2 Text-Teacher Logit KL Distillation (produces l3voice_4b_mlx.npz & l3voice_4b_pt.pt)
python training/train_stage2_kl.py

# Official VoiceBench + Spoken BFCL-v3 evaluation
python training/eval_voicebench_bfcl.py --mode stage2_pt --ckpt <checkpoint.pt>
```

## Citation
```bibtex
@article{chandrasekaran2026l3voice,
  title={Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents},
  author={Chandrasekaran, Aswin},
  year={2026},
  url={https://github.com/aswincsekar/l3-voice}
}
```

## License
MIT — see [LICENSE](LICENSE).
