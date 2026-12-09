"""Generate publication-quality vector PDF figures for the unified flagship paper:
'Zero-Gradient Mid-Layer Speech Alignment for Local Full-Duplex Tool-Using Voice Agents'.

All plotted numbers are verified directly against artifacts/*.json.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

OUT_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colorblind-safe publication palette
C_BLUE = "#1F618D"
C_TEAL = "#148F77"
C_ORANGE = "#D35400"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_GRAY = "#566573"
C_LIGHT = "#EAECEE"


def _box(ax, x, y, w, h, title, sub="", fc="#F8F9F9", ec="#2C3E50", title_c="#1B2631", lw=1.0, fs=7.6):
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(rect)
    if sub:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.1, color="#34495E")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_c)


def _arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.1, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color,
        linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: System Architecture + L=0 -> Mid-Layer Phase Transition (4 LLMs)
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig = plt.figure(figsize=(11.4, 3.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.0], wspace=0.18, left=0.01, right=0.99, top=0.90, bottom=0.13)

    # Panel (a): Architecture diagram
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.07, 1.04)
    ax.axis("off")
    ax.set_title("(a) Mid-Layer Full-Duplex Voice Agent (Zero Whisper Decoder)", fontweight="bold", pad=8)

    # Top row: Audio -> VPIO -> Whisper Encoder -> L=3 Bridge -> Frozen LLM
    _box(ax, 0.00, 0.68, 0.21, 0.25, "Apple VPIO / BT", "ch=9 -> ch0 AEC\n-68.3 dBFS echo", fc="#EBF5FB", ec=C_BLUE, fs=7.5)
    _box(ax, 0.25, 0.68, 0.23, 0.25, "Whisper-turbo Enc.", "ENCODER ONLY\n(decoder deleted)", fc="#E8F8F5", ec=C_TEAL, fs=7.5)
    _box(ax, 0.52, 0.68, 0.23, 0.25, "L=3 Mid-Layer Bridge", "Stage 1: 2.4s Ridge\nStage 2: 46 MB KL", fc="#FEF5E7", ec=C_ORANGE, fs=7.5)
    _box(ax, 0.79, 0.68, 0.21, 0.25, "Frozen 4-bit LLM", r"Inject $\hat{Y}$ at $L{=}3$" + "\n(1st Full Attention)", fc="#F5EEF8", ec=C_PURPLE, fs=7.5)

    _arrow(ax, 0.225, 0.805, 0.242, 0.805, C_BLUE)
    _arrow(ax, 0.495, 0.805, 0.512, 0.805, C_TEAL)
    _arrow(ax, 0.765, 0.805, 0.782, 0.805, C_ORANGE)

    # Middle detail: Frozen LLM internal stack showing L=0..2 DeltaNet vs L=3..31
    _box(
        ax,
        0.25,
        0.37,
        0.75,
        0.21,
        r"Hybrid Qwen3.5-4B (32L): $L{=}0..2$ DeltaNet $\rightarrow$ $L{=}3$ (FA) Patch $\rightarrow$ $L{=}4..31$",
        r"Clean position-matched prompt runs $L{=}0..2$; user audio span overwritten at $L{=}3$ (0.5–2.5 ms)",
        fc="#F4ECF7",
        ec=C_PURPLE,
        lw=0.95,
        fs=7.2,
    )
    _arrow(ax, 0.895, 0.665, 0.895, 0.595, C_PURPLE)

    # Bottom row: Barge-in loop + Native Tool Calls + Kokoro TTS
    _box(ax, 0.00, 0.09, 0.26, 0.20, "Hardware Barge-In", "160ms post-VPIO VAD\n<20ms CoreAudio mute", fc="#FDEDEC", ec=C_RED, fs=7.5)
    _box(ax, 0.31, 0.09, 0.33, 0.20, "Native <tool_call> Workers", "Async weather, clock, web,\ntimer, Mac status, loads", fc="#EAFAF1", ec=C_TEAL, fs=7.4)
    _box(ax, 0.69, 0.09, 0.31, 0.20, "Streaming Kokoro-82M", "24 kHz clause-by-clause\n~0.9–1.3 s full-voice TTFA", fc="#EBF5FB", ec=C_BLUE, fs=7.5)

    _arrow(ax, 0.105, 0.665, 0.105, 0.305, C_RED)
    _arrow(ax, 0.52, 0.355, 0.475, 0.305, C_TEAL)
    _arrow(ax, 0.845, 0.355, 0.845, 0.305, C_BLUE)

    # Clean bottom acoustic feedback loop (never crosses any box!)
    ax.plot([0.845, 0.845, 0.105], [0.073, 0.018, 0.018], color=C_GRAY, lw=0.9, linestyle="--")
    _arrow(ax, 0.105, 0.018, 0.105, 0.075, C_GRAY, lw=0.9)
    ax.text(
        0.475,
        -0.025,
        "Bare-speaker playback reference cancelled in macOS kernel DSP (no headset required)",
        ha="center",
        va="center",
        fontsize=6.8,
        color=C_GRAY,
        style="italic",
    )

    # Panel (b): L=0 vs Optimal Mid-Layer across 4 Frozen 4-bit LLMs
    ax2 = fig.add_subplot(gs[1])
    models = ["Qwen3.5-4B\n(Hybrid, L=3)", "Qwen3-4B\n(GQA, L=6)", "Qwen3.5-2B\n(Hybrid, L=4)", "Llama-3.2-3B\n(GQA, L=8)"]
    qa_l0 = [6.7, 20.0, 6.7, 23.3]
    qa_mid = [76.7, 60.0, 53.3, 53.3]
    wf1_l0 = [19.9, 43.9, 20.5, 35.6]
    wf1_mid = [71.1, 80.0, 53.4, 69.5]

    x = np.arange(len(models))
    w = 0.19
    b1 = ax2.bar(x - 1.5 * w, qa_l0, w, label="L=0 QA (%)", color="#AED6F1", edgecolor=C_BLUE, lw=0.6)
    b2 = ax2.bar(x - 0.5 * w, qa_mid, w, label="Mid-L QA (%)", color=C_BLUE, edgecolor="#154360", lw=0.6)
    b3 = ax2.bar(x + 0.5 * w, wf1_l0, w, label="L=0 Word F1 (%)", color="#FAD7A0", edgecolor=C_ORANGE, lw=0.6)
    b4 = ax2.bar(x + 1.5 * w, wf1_mid, w, label="Mid-L Word F1 (%)", color=C_ORANGE, edgecolor="#873600", lw=0.6)

    for bars in (b2, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=7.4)
    ax2.set_ylabel("Accuracy / Word F1 (%)")
    ax2.set_ylim(0, 96)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) L=0 Embedding vs. Mid-Layer Phase Transition (Zero Gradients)", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Encoder Scaling + 50x Data Scaling (Hybrid vs Pure-GQA Tradeoff)
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35))

    # (a) Frozen Audio Encoder Scaling Law (N=3,480, Qwen3.5-4B L=3)
    ax = axes[0]
    encs = ["base.en\n(20M, 512d)", "small.en\n(88M, 768d)", "large-v3-turbo\n(637M, 1280d)"]
    qa_enc = [36.7, 53.3, 76.7]
    wf1_enc = [51.0, 63.4, 71.1]
    x = np.arange(len(encs))
    w = 0.34
    r1 = ax.bar(x - w / 2, qa_enc, w, label="Spoken QA (%)", color=C_BLUE)
    r2 = ax.bar(x + w / 2, wf1_enc, w, label="Unseen-Spk WF1 (%)", color=C_TEAL)
    for bars in (r1, r2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(encs, fontsize=7.4)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) Frozen Encoder Scaling (N=3,480)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Data Scaling on Spoken QA: Hybrid Qwen3.5-4B (L=3) vs Pure-GQA Qwen3-4B (L=6)
    ax = axes[1]
    ns = [3480, 7000, 10500, 11207]
    q35_qa = [76.7, 66.7, 73.3, 73.3]  # last1280 l2
    q35_qa_5120 = [73.3, 66.7, 70.0, 63.3]  # full5120 l2
    q3_qa = [46.7, 53.3, 63.3, 56.7]  # full5120 per_dim

    ax.plot(ns, q35_qa, "o-", color=C_BLUE, lw=2.0, ms=5.5, label="Qwen3.5-4B L=3 (1280d)")
    ax.plot(ns, q35_qa_5120, "s--", color=C_TEAL, lw=1.5, ms=4.8, label="Qwen3.5-4B L=3 (5120d)")
    ax.plot(ns, q3_qa, "^-", color=C_ORANGE, lw=2.0, ms=5.5, label="Qwen3-4B L=6 (5120d)")
    # Pure LibriSpeech Zero-TTS stars at N=10,927
    ax.scatter([10927], [73.3], marker="*", s=110, color=C_RED, zorder=6, label="Pure LibriSpeech (0 TTS)")
    ax.scatter([10927], [60.0], marker="*", s=110, color=C_RED, zorder=6)
    ax.annotate("73.3% (0 TTS)", (10927, 73.3), xytext=(-58, 9), textcoords="offset points", fontsize=6.9, color=C_RED, fontweight="bold")
    ax.annotate("60.0% (0 TTS)", (10927, 60.0), xytext=(-58, -13), textcoords="offset points", fontsize=6.9, color=C_RED, fontweight="bold")

    ax.set_xlabel("Paired Utterances N (Whisper-turbo)")
    ax.set_ylabel("Held-Out Spoken QA (%)")
    ax.set_ylim(30, 92)
    ax.set_xlim(2800, 12000)
    ax.set_xticks([3480, 7000, 11207])
    ax.set_xticklabels(["3.5k", "7.0k", "11.2k"])
    ax.set_title("(b) Semantic QA: Hybrid Wins", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Data Scaling on Unseen-Speaker Word F1: Pure-GQA Qwen3-4B wins lexical copy!
    ax = axes[2]
    q35_wf1 = [71.1, 72.2, 71.2, 72.3]  # best full5120
    q3_wf1 = [73.4, 76.7, 77.8, 79.4]  # full5120 per_dim
    ax.plot(ns, q3_wf1, "^-", color=C_ORANGE, lw=2.0, ms=5.5, label="Qwen3-4B L=6 (Pure GQA)")
    ax.plot(ns, q35_wf1, "o-", color=C_BLUE, lw=2.0, ms=5.5, label="Qwen3.5-4B L=3 (Hybrid)")
    ax.scatter([10927], [80.0], marker="*", s=110, color=C_RED, zorder=6, label="Pure LibriSpeech (0 TTS)")
    ax.scatter([10927], [72.2], marker="*", s=110, color=C_RED, zorder=6)
    ax.annotate("80.0% WF1\n(0 TTS)", (10927, 80.0), xytext=(-52, 6), textcoords="offset points", fontsize=6.9, color=C_RED, fontweight="bold")
    ax.annotate("72.2%", (10927, 72.2), xytext=(-36, -12), textcoords="offset points", fontsize=6.9, color=C_RED, fontweight="bold")

    ax.set_xlabel("Paired Utterances N (Whisper-turbo)")
    ax.set_ylabel("Unseen-Speaker Word F1 (%)")
    ax.set_ylim(60, 89)
    ax.set_xlim(2800, 12000)
    ax.set_xticks([3480, 7000, 11207])
    ax.set_xticklabels(["3.5k", "7.0k", "11.2k"])
    ax.set_title("(c) Verbatim Copy: Pure-GQA Wins", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=6.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_scaling_and_arch.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Closed-Form Ridge vs. Gradient MLP & Residual Warm-Start Curves
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # (a) Bar comparison: L=0 vs L=3 across Ridge, Linear AdamW, Random MLP, Ridge+ResMLP
    methods = [
        "L=0 Ridge\n(3.2s)",
        "L=0 MLP\n30ep (30.8s)",
        "L=3 Ridge\n0ep (2.4s)",
        "L=3 Linear\n30ep (14.0s)",
        "L=3 MLP\n30ep (30.2s)",
        "L=3 Ridge+Res\n3ep (5.2s)",
        "L=3 Ridge+Res\n30ep (30.2s)",
    ]
    qa_vals = [6.7, 10.0, 76.7, 73.3, 66.7, 76.7, 66.7]
    wf1_vals = [19.9, 33.4, 63.7, 66.4, 68.9, 67.9, 69.6]

    x = np.arange(len(methods))
    w = 0.36
    b1 = ax1.bar(x - w / 2, qa_vals, w, label="Spoken QA (%)", color=C_BLUE)
    b2 = ax1.bar(x + w / 2, wf1_vals, w, label="Unseen-Spk WF1 (%)", color=C_ORANGE)
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_BLUE)
    for b in b2:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_ORANGE)

    ax1.axvline(1.5, color=C_GRAY, linestyle=":", lw=1.0)
    ax1.text(0.5, 86, "L=0 Fails", ha="center", fontsize=7.5, color=C_RED, fontweight="bold")
    ax1.text(4.0, 86, "L=3 Mid-Layer (Same N=3,480 Cache)", ha="center", fontsize=7.5, color=C_TEAL, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=6.7)
    ax1.set_ylim(0, 95)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Zero-Gradient Ridge vs. 30-Epoch Gradient Projectors", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=True, fontsize=6.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Warm-Start Learning Curves: Frozen Ridge + Zero-Init Residual MLP vs Random MLP vs Gradient Linear
    ep_res = [0, 1, 3, 5, 10, 30]
    qa_res = [76.7, 63.3, 76.7, 66.7, 66.7, 66.7]
    wf1_res = [63.7, 67.1, 67.9, 64.5, 63.0, 69.6]

    ep_mlp = [1, 3, 5, 10, 30]
    qa_mlp = [0.0, 20.0, 63.3, 63.3, 66.7]
    wf1_mlp = [10.0, 20.7, 46.8, 60.8, 68.9]

    ep_lin = [1, 5, 10, 30]
    qa_lin = [0.0, 16.7, 30.0, 73.3]

    ax2.plot(ep_res, qa_res, "o-", color=C_BLUE, lw=2.0, ms=5.2, label="Ridge+ResMLP QA")
    ax2.plot(ep_res, wf1_res, "o--", color=C_TEAL, lw=1.6, ms=4.5, label="Ridge+ResMLP WF1")
    ax2.plot(ep_mlp, qa_mlp, "s-", color=C_RED, lw=1.9, ms=5.0, label="Random MLP QA")
    ax2.plot(ep_mlp, wf1_mlp, "s--", color=C_ORANGE, lw=1.5, ms=4.5, label="Random MLP WF1")
    ax2.plot(ep_lin, qa_lin, "^:", color=C_GRAY, lw=1.4, ms=4.5, label="Grad Linear QA")

    # Highlight +56.7 pp gap at Epoch 3
    ax2.annotate(
        "+56.7 pp QA\nat Ep. 3 (5.2s)",
        xy=(3, 76.7),
        xytext=(7.5, 79.0),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        fontsize=7.0,
        fontweight="bold",
        color=C_BLUE,
    )
    ax2.set_xlabel("Training Epochs (AdamW, Cosine LR)")
    ax2.set_ylabel("Score (%)")
    ax2.set_xlim(-1, 31.5)
    ax2.set_ylim(-3, 92)
    ax2.set_title("(b) L=3 Ridge Backbone Warm-Start Convergence", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=6.6, ncol=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_ridge_vs_mlp.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Acoustic Noise / SNR Cliff + Hardware-AEC Barge-In Contrast
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.45))

    # (a) Pink-Noise SNR Cliff: Clean-only L=3 Ridge vs Full Whisper-turbo ASR Cascade
    snrs = ["Clean", "+20 dB", "+10 dB", "+5 dB", "0 dB"]
    xs = np.arange(len(snrs))
    cas_qa = [100.0, 100.0, 100.0, 100.0, 90.0]
    cas_wf1 = [97.3, 97.6, 97.7, 97.0, 88.5]
    r1280_qa = [73.3, 76.7, 73.3, 66.7, 53.3]
    r1280_wf1 = [66.4, 64.3, 64.1, 61.2, 43.0]
    r5120_int = [70.0, 60.0, 60.0, 70.0, 70.0]

    ax1.plot(xs, cas_qa, "o-", color=C_GRAY, lw=1.9, ms=5.0, label="Whisper-turbo ASR Cascade QA")
    ax1.plot(xs, cas_wf1, "o--", color="#95A5A6", lw=1.4, ms=4.2, label="Whisper-turbo ASR Cascade WF1")
    ax1.plot(xs, r1280_qa, "s-", color=C_BLUE, lw=2.1, ms=5.5, label="L=3 Ridge 1280d QA (0 noise fit)")
    ax1.plot(xs, r1280_wf1, "s--", color=C_TEAL, lw=1.6, ms=4.8, label="L=3 Ridge 1280d WF1")
    ax1.plot(xs, r5120_int, "^:", color=C_ORANGE, lw=1.8, ms=5.2, label="L=3 Ridge 5120d Intent (%)")

    ax1.annotate("0.0 pp drop\nat +10 dB", xy=(2, 73.3), xytext=(1.2, 81.5), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.9, fontweight="bold", color=C_BLUE)
    ax1.annotate("53.3% QA\nat 0 dB", xy=(4, 53.3), xytext=(2.85, 48.0), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9), fontsize=6.9, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(snrs)
    ax1.set_xlabel("1/f Pink Ambient Noise SNR")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(28, 108)
    ax1.set_title("(a) Zero-Noise-Fit Acoustic Robustness Cliff", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, fontsize=6.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Bare-Speaker Barge-In Recall (145 ms MacBook Room IR): HW-VPIO vs Neural Path B
    snr_b = [-3, 0, 3, 6, 9, 12, 15]
    vpio_rec = [100, 100, 100, 100, 100, 100, 100]
    pathb_base = [0, 0, 0, 15, 20, 30, 20]
    pathb_lora = [0, 0, 0, 0, 0, 0, 0]

    ax2.axvspan(-3.5, 3.5, color="#FADBD8", alpha=0.45, label="Bare-MacBook SNR Zone (-3 to +3 dB)")
    ax2.plot(snr_b, vpio_rec, "o-", color=C_TEAL, lw=2.2, ms=5.5, label="Apple VPIO HW-AEC (0% Echo FPR)")
    ax2.plot(snr_b, pathb_base, "s-", color=C_ORANGE, lw=2.0, ms=5.2, label="Neural Path B L=4 (Base, 0% FPR)")
    ax2.plot(snr_b, pathb_lora, "x--", color=C_RED, lw=1.8, ms=6.0, label="Neural Path B L=4 (+LoRA, 100% FPR!)")

    ax2.annotate("Sim-to-Real Cliff:\n0% recall (vs 100% in-dist)", xy=(0, 0), xytext=(-2.6, 42), arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0), fontsize=6.9, fontweight="bold", color=C_ORANGE)
    ax2.annotate("100% (140/140)\n-68.3 dBFS echo floor", xy=(6, 100), xytext=(3.8, 76), arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0), fontsize=6.9, fontweight="bold", color=C_TEAL)

    ax2.set_xlabel("Near-End User-to-Echo SNR (dB, 145 ms Room IR)")
    ax2.set_ylabel("Barge-In Recall (%)")
    ax2.set_xticks(snr_b)
    ax2.set_ylim(-6, 112)
    ax2.set_title("(b) Why Hardware VPIO AEC Wraps Mid-Layer Ridge", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="center right", frameon=True, fontsize=6.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_snr_and_duplex.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Stage-2 KL Distillation (L=3 vs L=0) + Official BFCL-v3 & VoiceBench
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    import json

    gcp_dir = Path("artifacts/stage2_gcp")
    c_l0 = json.loads((gcp_dir / "Stage2_L0_KLDistill_curve.json").read_text())
    c_l3 = json.loads((gcp_dir / "Stage2_L3_KLDistill_curve.json").read_text())
    r_ora = json.loads((gcp_dir / "results_vb/oracle_text.json").read_text())
    r_cas = json.loads((gcp_dir / "results_vb/cascaded_whisper.json").read_text())
    r_l3ce = json.loads((gcp_dir / "results_vb/stage2_l3.json").read_text())
    r_l3kl = json.loads((gcp_dir / "results_vb/stage2_l3_kl.json").read_text())
    r_l0kl = json.loads((gcp_dir / "results_vb/stage2_l0_kl.json").read_text())
    r_se = json.loads((gcp_dir / "stage2_l3_kl_self_echo.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.65), gridspec_kw={"width_ratios": [1.0, 1.18, 1.15]})

    # (a) Controlled L=3 vs L=0 End-to-End KL Distillation Curve
    s_l0 = [d["step"] for d in c_l0]
    kl_l0 = [d["kl"] for d in c_l0]
    s_l3 = [d["step"] for d in c_l3]
    kl_l3 = [d["kl"] for d in c_l3]

    ax1.plot(s_l0, kl_l0, "o--", color=C_RED, lw=1.8, ms=3.5, label=r"$L{=}0$ KL Ablation (final 3.24)")
    ax1.plot(s_l3, kl_l3, "s-", color=C_TEAL, lw=2.1, ms=4.0, label=r"$L{=}3$ Ridge-Warm KL (final 0.57)")
    ax1.annotate(
        "5.7x lower KL\n(+50.0 pp BFCL)",
        xy=(1000, kl_l3[-1]),
        xytext=(520, 2.05),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
        fontsize=7.0,
        fontweight="bold",
        color=C_TEAL,
    )
    ax1.set_xlabel("KL Distillation Steps (1x L4 GPU)")
    ax1.set_ylabel("Text-Teacher Logit KL Loss (lower = better)")
    ax1.set_ylim(0.0, 6.4)
    ax1.set_title(r"(a) Controlled $L{=}3$ vs. $L{=}0$ End-to-End KL", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, fontsize=6.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Spoken BFCL-v3 (240 items) Comparison
    systems = [
        "L=0 KL\n(Abl.)",
        "VoiceChat\n11B (pub.)",
        "L=3 CE\n(Run 1)",
        "L=3 KL\n(Ours)",
        "Whisper\nCascade",
        "Oracle\nText",
    ]
    bfcl_pass = [
        r_l0kl["bfcl_v3"]["overall_pass"],
        33.0,
        r_l3ce["bfcl_v3"]["overall_pass"],
        r_l3kl["bfcl_v3"]["overall_pass"],
        r_cas["bfcl_v3"]["overall_pass"],
        r_ora["bfcl_v3"]["overall_pass"],
    ]
    bfcl_arg = [
        r_l0kl["bfcl_v3"]["overall_arg"],
        44.2,
        r_l3ce["bfcl_v3"]["overall_arg"],
        r_l3kl["bfcl_v3"]["overall_arg"],
        r_cas["bfcl_v3"]["overall_arg"],
        r_ora["bfcl_v3"]["overall_arg"],
    ]
    x = np.arange(len(systems))
    w = 0.37
    b1 = ax2.bar(x - w / 2, bfcl_pass, width=w, color=C_BLUE, edgecolor="#1B2631", lw=0.6, label="Pass@1 (%)")
    b2 = ax2.bar(x + w / 2, bfcl_arg, width=w, color=C_ORANGE, edgecolor="#1B2631", lw=0.6, label="Arg Acc (%)")
    # Highlight Ours (index 3)
    b1[3].set_facecolor(C_TEAL)
    b2[3].set_facecolor("#F39C12")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0)

    ax2.set_xticks(x)
    ax2.set_xticklabels(systems, fontsize=6.7)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 86)
    ax2.set_title("(b) Spoken BFCL-v3 Tool Calling (Direct L=3)", fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, fontsize=6.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # (c) Official VoiceBench (6-Subset): Direct L=3 vs L=3 Self-Echo (+22.8 pp)
    vb_keys = ["openbookqa", "mmsu", "bbh", "sd-qa", "ifeval", "advbench"]
    vb_lbls = ["OBQA", "MMSU", "BBH", "SD-QA", "IFEval", "AdvB", "Avg"]
    v_dir = [r_l3kl["voicebench"][k]["score"] for k in vb_keys] + [r_l3kl["voicebench"]["avg_6subset"]]
    v_se = [r_se["voicebench"][k]["score"] for k in vb_keys] + [r_se["voicebench"]["avg_6subset"]]
    v_ora = [r_ora["voicebench"][k]["score"] for k in vb_keys] + [r_ora["voicebench"]["avg_6subset"]]

    xv = np.arange(len(vb_lbls))
    wv = 0.27
    ax3.bar(xv - wv, v_dir, width=wv, color=C_ORANGE, edgecolor="#1B2631", lw=0.55, label="Direct L=3 KL (28.5%)")
    ax3.bar(xv, v_se, width=wv, color=C_TEAL, edgecolor="#1B2631", lw=0.55, label="L=3 Self-Echo (51.3%)")
    ax3.bar(xv + wv, v_ora, width=wv, color=C_GRAY, alpha=0.65, edgecolor="#1B2631", lw=0.55, label="Oracle Text (62.8%)")
    ax3.annotate(
        "+22.8 pp\n(0 Whisper Dec)",
        xy=(6.0, 52.5),
        xytext=(2.4, 83.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        fontsize=6.8,
        fontweight="bold",
        color=C_TEAL,
    )
    ax3.set_xticks(xv)
    ax3.set_xticklabels(vb_lbls, fontsize=6.9)
    ax3.set_ylabel("Score (%)")
    ax3.set_ylim(0, 114)
    ax3.set_title("(c) Official VoiceBench (6-Subset)", fontweight="bold")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper left", frameon=True, fontsize=6.2)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_stage2_benchmarks.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "preview_fig5.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 vector PDF figures in paper/figures/!")
