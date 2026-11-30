#!/usr/bin/env python3
"""Generate OpenAI-keynote-style 1080p FireWeb promo videos in RU, EN, and ZH.

Features:
- Deep obsidian + soft ambient glow aesthetic with rounded glass cards & pill badges
- Animated rounded-cap bar charts (smooth ease-out grow + generous hold time)
- Authentic FireWeb desktop UI showcase with rounded sliders & live streaming
- Smooth 0.6s fade transitions (ffmpeg xfade)
- Stereo 44.1kHz AAC audio: Multilingual neural voiceover + subtle -27 dB ambient pad + soft transitions
"""
from __future__ import annotations

import asyncio
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
WORK = ROOT / "video" / "build"
WORK.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 30
SR = 44100

FONT_BOLD_LATIN = str(ASSETS / "Montserrat-Bold.ttf")
FONT_REG_LATIN = str(ASSETS / "Montserrat-Regular.ttf")
FONT_CJK = r"C:\Windows\Fonts\msyh.ttc"

# OpenAI Keynote-inspired Dark Obsidian & Luminous Coral/Cyan Palette
BG = (7, 9, 14)            # #07090e
PANEL = (16, 20, 30)       # #10141e
PANEL_HI = (22, 27, 40)    # #161b28
SIDEBAR = (12, 15, 23)     # #0c0f17
BORDER = (40, 48, 66)      # #283042
BORDER_HI = (58, 68, 92)   # #3a445c
FG = (248, 250, 252)       # #f8fafc
MUTED = (148, 163, 184)    # #94a3b8
ACCENT = (255, 107, 61)    # #ff6b3d (Luminous Coral)
ACCENT_SOFT = (255, 146, 89)
ACCENT2 = (56, 189, 248)   # #38bdf8 (Sky Cyan)
GREEN = (52, 211, 153)     # #34d399 (Emerald)
USER_BG = (26, 34, 52)
BOT_BG = (19, 24, 36)


def get_font(lang: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    if lang == "zh":
        return ImageFont.truetype(FONT_CJK, size)
    path = FONT_BOLD_LATIN if bold else FONT_REG_LATIN
    return ImageFont.truetype(path, size)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in para)
        words = list(para) if has_cjk else para.split(" ")
        sep = "" if has_cjk else " "
        cur = ""
        for w in words:
            cand = (cur + sep + w) if cur else w
            bbox = draw.textbbox((0, 0), cand, font=font)
            if bbox[2] - bbox[0] <= max_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def draw_centered(draw: ImageDraw.ImageDraw, y: int, text: str, font: ImageFont.FreeTypeFont, fill: tuple[int, int, int]) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((W - tw) // 2, y), text, font=font, fill=fill)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    text_fill: tuple[int, int, int],
    pad_x: int = 26,
    pad_y: int = 11,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    x0, y0 = cx - bw // 2, cy - bh // 2
    draw.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=bh // 2, fill=fill, outline=outline, width=1)
    draw.text((x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]), text, font=font, fill=text_fill)
    return (x0, y0, x0 + bw, y0 + bh)


def draw_glass_card(
    img: Image.Image,
    box: tuple[int, int, int, int],
    radius: int = 28,
    fill: tuple[int, int, int] = PANEL,
    outline: tuple[int, int, int] = BORDER,
) -> None:
    # Subtle soft shadow underneath
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    x0, y0, x1, y1 = box
    sd.rounded_rectangle([x0 + 2, y0 + 10, x1 + 2, y1 + 14], radius=radius, fill=(0, 0, 0, 120))
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    base = img.convert("RGBA")
    base.alpha_composite(shadow)
    out = base.convert("RGB")
    img.paste(out)

    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=2)


def make_base_bg() -> Image.Image:
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    # Warm coral keynote glow upper-center + cool cyan-slate glow lower-right
    g_warm = np.exp(-((x - 0.46) ** 2 / 0.16 + (y - 0.28) ** 2 / 0.14))
    g_cool = np.exp(-((x - 0.80) ** 2 / 0.18 + (y - 0.78) ** 2 / 0.18))
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(BG[0] + g_warm * 26 + g_cool * 6, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(BG[1] + g_warm * 12 + g_cool * 14, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(BG[2] + g_warm * 12 + g_cool * 28, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


BASE_BG = make_base_bg()


# ---------------------------------------------------------------------------
# Localized Copy & Voiceover Scripts
# ---------------------------------------------------------------------------
CONTENT = {
    "en": {
        "voice": "en-US-AndrewMultilingualNeural",
        "s1_badge": "FIREWEB ENGINE  ·  PURE RUST + CUDA",
        "s1_sub": "Squeezing 100% Out of Budget GPUs.",
        "s1_pills": ["82.3 tok/s  Qwen3-4B", "214.2 tok/s  Ling-MoE", "+74% vs Ollama"],
        "s1_vo": "Meet FireWeb. Built from scratch in Rust and hand-written CUDA to squeeze every drop of speed out of modest GPUs like an RTX 3050.",
        "s2_title": "Engineered at the Kernel Level",
        "s2_cards": [
            ("Pure-Rust + PTX", "Direct nvcuda.dll runtime.\nHand-tuned sm_86 kernels.\nZero Python overhead."),
            ("Ping-Pong CUDA Graphs", "Double-buffered decode.\nZero inter-batch stalls.\nLive token streaming."),
            ("Single-File .fwb + Hybrid", "All weights in one container.\n~2.1s cold model load.\nGPU + AVX2 RAM offload."),
        ],
        "s2_vo": "Instead of wrapping existing runtimes, FireWeb runs hand-tuned PTX kernels, double-buffered CUDA graphs, and a single-file FWB container.",
        "s3_title": "Real Application. Full Control.",
        "s3_vo": "Everything works in a clean desktop app: live streaming chat, agent tools, and smooth sliders for tokens, context, and penalties.",
        "s3_prompt": "Explain how CUDA warps and coalesced memory work in 3 crisp points.",
        "s3_answer": (
            "1. Warps execute 32 threads in lockstep (SIMT) on every SM.\n"
            "2. Coalesced reads align consecutive lanes to 128-byte cache lines.\n"
            "3. Shared memory tiles eliminate redundant global DRAM traffic."
        ),
        "s3_stats": "82.3 tok/s  ·  3.8 GiB VRAM  ·  Qwen3-4B Q4_K_M",
        "s4_title": "Real Chat Decode Speed (RTX 3050 8 GB)",
        "s4_sub": "Q4_K_M  ·  FP16 KV Cache  ·  ctx = 4096",
        "s4_vo": "On an RTX 3050, FireWeb crushes Ollama and llama dot cpp: 82.3 tokens per second on Qwen3 4B, and an insane 214.2 tokens per second in MoE mode.",
        "s5_title": "4096 Long Context · Zero Stalls",
        "s5_sub": "Pre-warmed CUDA Graphs & 4/5/16 Attention Splits · 3.8 GiB VRAM",
        "s5_vo": "Even at 4096 long context with uncompressed FP16 KV cache, pre-warmed CUDA graphs keep decoding smooth in just 3.8 gigabytes of VRAM.",
        "s6_title": "Start in Seconds",
        "s6_sub": "Open Source  ·  MIT License  ·  Native Windows & Linux",
        "s6_vo": "FireWeb is open source on GitHub. Clone, run, and own your local AI speed.",
    },
    "ru": {
        # Multilingual neural voice speaks both Russian AND English tech terms cleanly!
        "voice": "en-US-AndrewMultilingualNeural",
        "s1_badge": "FIREWEB ENGINE  ·  PURE RUST + CUDA",
        "s1_sub": "Выжимаем 100% из старых видеокарт.",
        "s1_pills": ["82.3 ток/с  Qwen3-4B", "214.2 ток/с  Ling-MoE", "+74% к Ollama"],
        "s1_vo": "Встречайте FireWeb. Движок на Rust и ручном CUDA PTX, который выжимает максимум из бюджетных видеокарт вроде RTX 3050.",
        "s2_title": "Оптимизация на уровне ядер",
        "s2_cards": [
            ("Pure-Rust + PTX", "Прямой вызов nvcuda.dll.\nКернелы под sm_86.\nБез лишних обёрток."),
            ("Ping-Pong CUDA Graphs", "Двойная буферизация.\nНоль пауз между батчами.\nЖивой стриминг токенов."),
            ("Формат .fwb + Hybrid", "Веса в одном файле.\nЗагрузка около 2 секунд.\nСвязка GPU и AVX2 RAM."),
        ],
        "s2_vo": "Вместо готовых обёрток FireWeb использует ручные PTX-ядра, конвейерные CUDA-графы и единый формат FWB.",
        "s3_title": "Реальное приложение с полным контролем",
        "s3_vo": "Удобное десктопное приложение: мгновенный стриминг, режим агента и плавные ползунки для контекста, токенов и штрафов.",
        "s3_prompt": "Объясни кратко, как работают варпы и коалесцированный доступ к памяти в CUDA.",
        "s3_answer": (
            "1. Варп исполняет 32 потока синхронно на одном мультипроцессоре.\n"
            "2. Коалесцированное чтение объединяет запросы в одну линию 128 байт.\n"
            "3. Shared memory убирает повторные обращения к медленной VRAM."
        ),
        "s3_stats": "82.3 ток/с  ·  3.8 ГБ VRAM  ·  Qwen3-4B Q4_K_M",
        "s4_title": "Реальная скорость в чате (RTX 3050 8 ГБ)",
        "s4_sub": "Q4_K_M  ·  FP16 KV-кэш  ·  Контекст 4096",
        "s4_vo": "На обычной RTX 3050 FireWeb обходит Ollama и llama.cpp: 82.3 токена в секунду на Qwen3 4B и целых 214.2 в MoE-режиме.",
        "s5_title": "Долгий контекст 4096 без фризов",
        "s5_sub": "Прогретые CUDA-графы и 4/5/16 Attention Splits · 3.8 ГБ VRAM",
        "s5_vo": "Даже на длинном контексте 4096 с полным FP16 KV-кэшем прогретые CUDA-графы держат стабильную скорость и занимают всего 3.8 гигабайта VRAM.",
        "s6_title": "Запуск за пару секунд",
        "s6_sub": "Открытый код  ·  Работает локально без интернета",
        "s6_vo": "FireWeb открыт на GitHub. Скачай, запусти и получи максимум скорости на своей видеокарте.",
    },
    "zh": {
        "voice": "zh-CN-YunxiNeural",
        "s1_badge": "FIREWEB ENGINE  ·  PURE RUST + CUDA",
        "s1_sub": "榨干老旧显卡的每一分算力",
        "s1_pills": ["82.3 tok/s  Qwen3-4B", "214.2 tok/s  Ling-MoE", "超越 Ollama 74%"],
        "s1_vo": "欢迎使用 FireWeb。这是一款使用 Rust 和手写 CUDA PTX 从零打造的本地引擎，专为榨干 RTX 3050 等主流显卡的极限性能而生。",
        "s2_title": "底层内核级深度优化",
        "s2_cards": [
            ("Pure-Rust + PTX", "直连 nvcuda.dll。\n针对 sm_86 手写内核。\n无额外运行开销。"),
            ("双缓冲 CUDA 图", "Ping-Pong 流水线。\n消除批次间等待。\n实时流式输出。"),
            ("单文件 .fwb + 混合调度", "权重与配置一体封装。\n约 2 秒冷启动加载。\n支持 GPU 与 AVX2 协同。"),
        ],
        "s2_vo": "FireWeb 不依赖传统封装，而是通过手写 PTX 内核、双缓冲 CUDA 图以及单文件 FWB 容器实现极致性能。",
        "s3_title": "简洁桌面应用，参数尽在掌控",
        "s3_vo": "配套桌面应用直观易用，支持实时流式对话、智能体工具，以及上下文、最大生成长度与重复惩罚的滑动调节。",
        "s3_prompt": "简述 CUDA 中的 Warp 与合并内存访问的工作原理。",
        "s3_answer": (
            "1. 每个 Warp 由 32 个线程锁步并行执行。\n"
            "2. 合并访存将连续线程的读取对齐到 128 字节缓存行。\n"
            "3. 共享内存分块有效减少全局显存的重复带宽消耗。"
        ),
        "s3_stats": "82.3 tok/s  ·  3.8 GiB 显存  ·  Qwen3-4B Q4_K_M",
        "s4_title": "实测对话解码速度 (RTX 3050 8GB)",
        "s4_sub": "Q4_K_M  ·  FP16 KV 缓存  ·  上下文 4096",
        "s4_vo": "在 RTX 3050 上，FireWeb 全面领先 Ollama 与 llama.cpp：Qwen3 4B 达到每秒 82.3 词元，MoE 模式更是高达每秒 214.2 词元。",
        "s5_title": "4096 长上下文 · 零卡顿",
        "s5_sub": "预热 CUDA 图与 4/5/16 注意力分片 · 仅占 3.8 GiB 显存",
        "s5_vo": "即使在 4096 长上下文与无损 FP16 KV 缓存下，预热的 CUDA 图也能保持丝滑解码，且仅占用 3.8 GB 显存。",
        "s6_title": "几秒钟即可上手",
        "s6_sub": "开源项目  ·  纯本地隐私推理",
        "s6_vo": "FireWeb 已在 GitHub 开源。立即克隆运行，释放本地显卡的全部潜力。",
    },
}


# ---------------------------------------------------------------------------
# Rounded-Bar Chart Renderers (with smooth keynote ease-out grow animation)
# ---------------------------------------------------------------------------
def _draw_rounded_vbar(ax, x_center: float, width: float, height: float, color: str) -> None:
    if height <= 1.0:
        return
    # x span ~2.1, y span ~258 on 15.2x6.6 fig -> ~120 data-y per data-x
    r = min(0.035, width * 0.32, height / 140.0)
    patch = FancyBboxPatch(
        (x_center - width / 2, 0),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={r:.4f}",
        facecolor=color,
        edgecolor="none",
        mutation_aspect=120.0,
    )
    ax.add_patch(patch)


def _render_speed_chart_frame(lang: str, frac: float, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(15.2, 6.6), dpi=110)
    fig.patch.set_facecolor("#10141e")
    ax.set_facecolor("#10141e")

    models = ["Qwen3-4B (Dense)", "Ling-3.0-tiny (MoE)"]
    fw = [82.3 * frac, 214.2 * frac]
    llama = [65.5 * frac, 139.0 * frac]
    oll = [63.0 * frac, 123.4 * frac]

    x = np.arange(len(models))
    w = 0.22

    for i in range(len(models)):
        _draw_rounded_vbar(ax, x[i] - w - 0.02, w, oll[i], "#475569")
        _draw_rounded_vbar(ax, x[i], w, llama[i], "#38bdf8")
        _draw_rounded_vbar(ax, x[i] + w + 0.02, w, fw[i], "#ff6b3d")

    if frac > 0.15:
        alpha_t = min(1.0, (frac - 0.15) / 0.45)
        for i in range(len(models)):
            for dx, h, col in [
                (-w - 0.02, oll[i], "#94a3b8"),
                (0.0, llama[i], "#7dd3fc"),
                (w + 0.02, fw[i], "#ff9259"),
            ]:
                ax.text(
                    x[i] + dx, h + 5.0, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=19, fontweight="bold",
                    color=col, alpha=alpha_t,
                )

    # Legend proxies
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#475569", label="Ollama"),
        Patch(facecolor="#38bdf8", label="llama.cpp"),
        Patch(facecolor="#ff6b3d", label="FireWeb (Ours)"),
    ]
    leg = ax.legend(
        handles=handles, loc="upper left", frameon=True,
        facecolor="#0c0f17", edgecolor="#283042", fontsize=16,
    )
    leg.get_frame().set_boxstyle("round,pad=0.5,rounding_size=0.4")
    for t in leg.get_texts():
        t.set_color("#f8fafc")

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 258)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=20, fontweight="bold", color="#f8fafc")
    ax.set_ylabel("tok / s", fontsize=17, color="#94a3b8", fontweight="bold")
    ax.tick_params(axis="y", colors="#94a3b8", labelsize=15, length=0)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.grid(axis="y", color="#1e293b", linestyle="-", linewidth=1.0, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#283042")

    plt.tight_layout(pad=1.4)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_vram_chart_frame(lang: str, frac: float, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(15.2, 6.2), dpi=110)
    fig.patch.set_facecolor("#10141e")
    ax.set_facecolor("#10141e")

    labels = [
        "Qwen3-4B\nFireWeb (FP16 KV)",
        "Qwen3-4B\nFree VRAM Headroom",
        "Cold Load (.fwb)\n~2.1s Ready",
    ]
    vals = [3.8, 4.2, 2.1]
    colors = ["#ff6b3d", "#34d399", "#38bdf8"]
    units = ["3.8 GiB", "4.2 GiB free", "2.1 sec"]

    y = np.arange(len(labels))[::-1]
    h_bar = 0.50
    for yi, v, col, u in zip(y, vals, colors, units):
        cur_w = max(0.08, v * frac)
        patch = FancyBboxPatch(
            (0, yi - h_bar / 2),
            cur_w,
            h_bar,
            boxstyle="round,pad=0,rounding_size=0.14",
            facecolor=col,
            edgecolor="none",
        )
        ax.add_patch(patch)
        if frac > 0.2:
            ax.text(
                cur_w + 0.16, yi, u,
                va="center", ha="left", fontsize=19, fontweight="bold",
                color=col, alpha=min(1.0, (frac - 0.2) / 0.4),
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=17, fontweight="bold", color="#f8fafc")
    ax.set_xlim(0, 5.8)
    ax.set_ylim(-0.6, 2.6)
    ax.tick_params(axis="x", colors="#94a3b8", labelsize=14, length=0)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.grid(axis="x", color="#1e293b", linestyle="-", linewidth=1.0, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#283042")

    plt.tight_layout(pad=1.4)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Keynote Scene Renderers
# ---------------------------------------------------------------------------
def _paste_rounded(base: Image.Image, fg: Image.Image, pos: tuple[int, int], radius: int = 24) -> None:
    mask = Image.new("L", fg.size, 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, fg.size[0], fg.size[1]], radius=radius, fill=255)
    base.paste(fg, pos, mask)


def render_s1_hero(lang: str, dur: float, out_mp4: Path) -> None:
    c = CONTENT[lang]
    img = BASE_BG.copy()
    d = ImageDraw.Draw(img)

    f_badge = get_font("en", 20, bold=True)
    f_title = get_font("en", 122, bold=True)
    f_sub = get_font(lang, 46, bold=False)
    f_pill = get_font(lang, 24, bold=True)

    draw_pill(d, W // 2, 235, c["s1_badge"], f_badge, PANEL_HI, BORDER_HI, ACCENT_SOFT, pad_x=28, pad_y=12)
    draw_centered(d, 305, "FireWeb", f_title, FG)
    draw_centered(d, 470, c["s1_sub"], f_sub, MUTED)

    # 3 floating rounded stat pills
    pill_xs = [W // 2 - 410, W // 2, W // 2 + 410]
    pill_cols = [ACCENT, ACCENT2, GREEN]
    for px, ptxt, pcol in zip(pill_xs, c["s1_pills"], pill_cols):
        draw_pill(d, px, 645, ptxt, f_pill, PANEL, BORDER_HI, pcol, pad_x=30, pad_y=16)

    p = WORK / f"{lang}_s1.png"
    img.save(p)
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", str(p), "-t", f"{dur:.2f}",
        "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_s2_cards(lang: str, dur: float, out_mp4: Path) -> None:
    c = CONTENT[lang]
    img = BASE_BG.copy()
    d = ImageDraw.Draw(img)
    f_h = get_font(lang, 62, bold=True)
    f_ch = get_font(lang, 33, bold=True)
    f_cb = get_font(lang, 26, bold=False)

    draw_centered(d, 105, c["s2_title"], f_h, FG)

    cw, ch = 500, 480
    gap = 55
    x0 = (W - (cw * 3 + gap * 2)) // 2
    y0 = 285
    accents = [ACCENT, ACCENT2, GREEN]

    for idx, (title, body) in enumerate(c["s2_cards"]):
        cx0 = x0 + idx * (cw + gap)
        draw_glass_card(img, (cx0, y0, cx0 + cw, y0 + ch), radius=30, fill=PANEL, outline=BORDER_HI)
        d = ImageDraw.Draw(img)
        # Soft glowing rounded pill bar
        d.rounded_rectangle([cx0 + 38, y0 + 38, cx0 + 114, y0 + 48], radius=5, fill=accents[idx])
        d.text((cx0 + 38, y0 + 78), title, font=f_ch, fill=FG)
        yy = y0 + 160
        for line in body.split("\n"):
            d.text((cx0 + 38, yy), line, font=f_cb, fill=MUTED)
            yy += 54

    p = WORK / f"{lang}_s2.png"
    img.save(p)
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", str(p), "-t", f"{dur:.2f}",
        "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_s3_gui_demo(lang: str, dur: float, out_mp4: Path) -> None:
    """Animated rounded desktop FireWeb UI demo with sliders & live token streaming."""
    c = CONTENT[lang]
    frames_dir = WORK / f"{lang}_s3_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    f_h = get_font(lang, 50, bold=True)
    f_brand = get_font("en", 32, bold=True)
    f_ui = get_font("en", 22, bold=False)
    f_ui_b = get_font("en", 22, bold=True)
    f_sm = get_font("en", 19, bold=False)
    f_chat = get_font(lang, 24, bold=False)

    n_frames = int(round(dur * FPS))
    wx0, wy0, wx1, wy1 = 150, 140, 1770, 995
    sb_w = 250
    ans_full = c["s3_answer"]

    # Pre-render static window backdrop once for fast frame generation
    bg_win = BASE_BG.copy()
    bd = ImageDraw.Draw(bg_win)
    draw_centered(bd, 46, c["s3_title"], f_h, FG)
    draw_glass_card(bg_win, (wx0, wy0, wx1, wy1), radius=28, fill=(10, 13, 20), outline=BORDER_HI)
    bd = ImageDraw.Draw(bg_win)

    # Sidebar rounded inner panel
    bd.rounded_rectangle([wx0 + 10, wy0 + 10, wx0 + sb_w, wy1 - 10], radius=22, fill=SIDEBAR)
    # Subtle window dots
    for di, dcol in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        bd.ellipse([wx0 + 30 + di * 22, wy0 + 28, wx0 + 42 + di * 22, wy0 + 40], fill=dcol)
    bd.text((wx0 + 30, wy0 + 68), "FireWeb", font=f_brand, fill=ACCENT)

    nav_items = ["Chat", "Agent", "MCP", "Models", "Settings"]
    ny = wy0 + 138
    for ni, name in enumerate(nav_items):
        if ni == 0:
            bd.rounded_rectangle([wx0 + 22, ny, wx0 + sb_w - 18, ny + 44], radius=14, fill=(32, 24, 24), outline=ACCENT, width=1)
            bd.text((wx0 + 40, ny + 9), name, font=f_ui_b, fill=FG)
        else:
            bd.text((wx0 + 40, ny + 9), name, font=f_ui, fill=MUTED)
        ny += 54

    bd.line([wx0 + 26, ny + 10, wx0 + sb_w - 22, ny + 10], fill=BORDER, width=1)
    bd.text((wx0 + 30, ny + 26), "Sessions", font=f_sm, fill=MUTED)
    bd.rounded_rectangle([wx0 + 22, ny + 62, wx0 + sb_w - 18, ny + 104], radius=12, fill=PANEL, outline=BORDER, width=1)
    bd.text((wx0 + 36, ny + 72), "CUDA Warp Q&A", font=f_sm, fill=FG)

    mx0 = wx0 + sb_w + 34
    mx1 = wx1 - 34

    # Rounded parameter slider bar
    py0, py1 = wy0 + 84, wy0 + 178
    bd.rounded_rectangle([mx0, py0, mx1, py1], radius=18, fill=PANEL, outline=BORDER, width=1)
    sliders = [
        ("Max tokens: 512", 0.30),
        ("Context: 4096", 0.45),
        ("Rep penalty: 1.06", 0.22),
        ("N-gram: 0", 0.04),
    ]
    sw = (mx1 - mx0 - 60) // 4
    for si, (slabel, sval) in enumerate(sliders):
        sx = mx0 + 24 + si * (sw + 10)
        bd.text((sx, py0 + 16), slabel, font=f_sm, fill=MUTED)
        tx0, tx1 = sx, sx + sw - 26
        ty_line = py0 + 58
        bd.rounded_rectangle([tx0, ty_line, tx1, ty_line + 7], radius=4, fill=(36, 44, 62))
        knob_x = int(tx0 + (tx1 - tx0) * sval)
        bd.rounded_rectangle([tx0, ty_line, knob_x, ty_line + 7], radius=4, fill=ACCENT)
        bd.ellipse([knob_x - 9, ty_line - 5, knob_x + 9, ty_line + 13], fill=FG, outline=ACCENT, width=2)

    # Bottom input bar
    iy0 = wy1 - 76
    bd.rounded_rectangle([mx0, iy0, mx1 - 122, wy1 - 22], radius=16, fill=PANEL, outline=BORDER, width=1)
    bd.text((mx0 + 20, iy0 + 15), "Message... (Enter send · Shift+Enter newline)", font=f_sm, fill=MUTED)
    bd.rounded_rectangle([mx1 - 108, iy0, mx1, wy1 - 22], radius=16, fill=ACCENT)
    bd.text((mx1 - 80, iy0 + 15), "Send", font=f_sm, fill=(255, 255, 255))

    for fi in range(n_frames):
        t = fi / FPS
        img = bg_win.copy()
        d = ImageDraw.Draw(img)

        # Live tok/s readout
        tps = 0.0
        if t >= 2.2:
            tps = min(82.3, 46.0 + 36.3 * min(1.0, (t - 2.2) / 3.2))
        d.text((mx0, wy0 + 30), "Qwen3-4B-Q4_K_M.compact.fwb", font=f_ui_b, fill=FG)
        d.text((mx0 + 375, wy0 + 30), f"·  {tps:.1f} tok/s" if tps > 0 else "·  ready", font=f_ui_b, fill=ACCENT)

        draw_pill(d, mx1 - 215, wy0 + 42, "Params ▲", f_sm, PANEL_HI, BORDER_HI, FG, pad_x=16, pad_y=8)
        draw_pill(d, mx1 - 105, wy0 + 42, "Clear", f_sm, PANEL, BORDER, MUTED, pad_x=14, pad_y=8)
        draw_pill(d, mx1 - 30, wy0 + 42, ".md", f_sm, PANEL, BORDER, MUTED, pad_x=12, pad_y=8)

        cy = py1 + 32
        if t >= 0.6:
            p_lines = wrap_text(d, c["s3_prompt"], f_chat, 830)
            bh = len(p_lines) * 34 + 30
            bw = 890
            bx0 = mx1 - bw
            d.rounded_rectangle([bx0, cy, mx1, cy + bh], radius=22, fill=USER_BG, outline=BORDER_HI, width=1)
            yy = cy + 15
            for pl in p_lines:
                d.text((bx0 + 24, yy), pl, font=f_chat, fill=FG)
                yy += 34
            cy += bh + 26

        if t >= 1.8:
            prog = min(1.0, (t - 1.8) / 5.8)
            n_chars = max(1, int(len(ans_full) * prog))
            vis_ans = ans_full[:n_chars]
            a_lines = wrap_text(d, vis_ans, f_chat, mx1 - mx0 - 90)
            bh = max(76, len(a_lines) * 38 + 34)
            d.rounded_rectangle([mx0, cy, mx1 - 30, cy + bh], radius=22, fill=BOT_BG, outline=BORDER, width=1)
            yy = cy + 17
            for al in a_lines:
                d.text((mx0 + 24, yy), al, font=f_chat, fill=FG)
                yy += 38
            if prog >= 0.99:
                d.text((mx0 + 8, cy + bh + 16), c["s3_stats"], font=f_sm, fill=ACCENT_SOFT)

        img.save(frames_dir / f"f_{fi:04d}.png")

    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_animated_chart_scene(
    lang: str,
    title: str,
    sub: str,
    chart_fn,
    dur: float,
    out_mp4: Path,
    tag: str,
) -> None:
    """Animate bars smoothly over 1.2s (36 frames), then hold crisp final frame."""
    frames_dir = WORK / f"{lang}_{tag}_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    f_h = get_font(lang, 56, bold=True)
    f_sub = get_font(lang, 28, bold=False)

    base = BASE_BG.copy()
    bd = ImageDraw.Draw(base)
    draw_centered(bd, 56, title, f_h, FG)
    draw_centered(bd, 134, sub, f_sub, MUTED)

    target_w, target_h = 1660, int(6.6 * 110 * (1660 / (15.2 * 110))) if tag == "s4" else int(6.2 * 110 * (1660 / (15.2 * 110)))
    cx0 = (W - target_w) // 2
    cy0 = 205
    draw_glass_card(base, (cx0 - 6, cy0 - 6, cx0 + target_w + 6, cy0 + target_h + 6), radius=28, fill=PANEL, outline=BORDER_HI)

    anim_frames = 36  # 1.2 seconds ease-out bar animation
    chart_tmp = WORK / f"{lang}_{tag}_tmp.png"
    for fi in range(anim_frames):
        u = fi / (anim_frames - 1)
        frac = 1.0 - (1.0 - u) ** 3  # smooth cubic ease-out
        chart_fn(lang, frac, chart_tmp)
        ch = Image.open(chart_tmp).convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        frame = base.copy()
        _paste_rounded(frame, ch, (cx0, cy0), radius=24)
        frame.save(frames_dir / f"f_{fi:04d}.png")

    hold_s = max(1.0, dur - anim_frames / FPS)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "f_%04d.png"),
        "-vf", f"tpad=stop_mode=clone:stop_duration={hold_s:.2f}",
        "-t", f"{dur:.2f}", "-r", str(FPS),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_s6_outro(lang: str, dur: float, out_mp4: Path) -> None:
    c = CONTENT[lang]
    img = BASE_BG.copy()
    d = ImageDraw.Draw(img)
    f_h = get_font(lang, 74, bold=True)
    f_sub = get_font(lang, 32, bold=False)
    f_code = get_font("en", 30, bold=False)
    f_url = get_font("en", 28, bold=True)

    draw_centered(d, 230, c["s6_title"], f_h, FG)
    draw_centered(d, 336, c["s6_sub"], f_sub, MUTED)

    draw_glass_card(img, (380, 440, 1540, 625), radius=28, fill=PANEL, outline=BORDER_HI)
    d = ImageDraw.Draw(img)
    draw_centered(d, 480, "pip install -e python", f_code, ACCENT2)
    draw_centered(d, 542, "fireweb run model.fwb --engine rust", f_code, FG)

    draw_pill(d, W // 2, 725, "github.com/AMOGUStituls230/FireWeb", f_url, PANEL_HI, BORDER_HI, ACCENT_SOFT, pad_x=34, pad_y=16)

    p = WORK / f"{lang}_s6.png"
    img.save(p)
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", str(p), "-t", f"{dur:.2f}",
        "-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------------------
# Stereo Audio Synthesis: Warm Low-Pass Pad + Soft Silk Transitions + Voiceover
# ---------------------------------------------------------------------------
def write_stereo_wav(path: Path, mono_samples: np.ndarray) -> None:
    pcm_m = np.clip(mono_samples * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack([pcm_m, pcm_m]).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(stereo.tobytes())


def synth_ambient_pad(duration_s: float, transition_times: list[float], out_wav: Path) -> None:
    n = int(duration_s * SR)
    t = np.arange(n, dtype=np.float64) / SR

    chords = [
        [130.81, 196.00, 246.94, 293.66],
        [110.00, 164.81, 220.00, 261.63],
        [87.31, 130.81, 174.61, 220.00],
        [98.00, 146.83, 196.00, 246.94],
    ]
    pad = np.zeros(n, dtype=np.float64)
    chord_len = 8.0
    seg_count = int(math.ceil(duration_s / chord_len))
    for si in range(seg_count):
        freqs = chords[si % len(chords)]
        s0 = int(si * chord_len * SR)
        s1 = min(n, int((si + 1) * chord_len * SR))
        if s1 <= s0:
            continue
        ts = t[s0:s1] - si * chord_len
        env = np.sin(np.pi * np.clip(ts / chord_len, 0, 1)) ** 0.45
        chunk = np.zeros_like(ts)
        for f in freqs:
            chunk += 0.25 * np.sin(2 * np.pi * f * ts)
        pad[s0:s1] += chunk * env

    sos = butter(4, 420.0, btype="low", fs=SR, output="sos")
    pad = sosfilt(sos, pad)
    pad = pad / (np.max(np.abs(pad)) + 1e-9) * 0.042  # ~ -27.5 dB subtle ambient pad

    fi = min(n, int(1.5 * SR))
    fo = min(n, int(2.0 * SR))
    pad[:fi] *= np.linspace(0, 1, fi)
    pad[-fo:] *= np.linspace(1, 0, fo)

    sos_bp = butter(2, [220.0, 880.0], btype="band", fs=SR, output="sos")
    rng = np.random.default_rng(42)
    for tt in transition_times:
        c = int(tt * SR)
        w_len = int(0.38 * SR)
        a = max(0, c - w_len // 2)
        b = min(n, a + w_len)
        if b - a < 100:
            continue
        tw = np.linspace(0, 1, b - a)
        env_w = np.sin(np.pi * tw) ** 2
        noise = sosfilt(sos_bp, rng.normal(0, 1, b - a))
        noise = noise / (np.max(np.abs(noise)) + 1e-9)
        shimmer = np.sin(2 * np.pi * 523.25 * (tw * 0.38)) * np.exp(-tw * 5.0) * 0.35
        pad[a:b] += (noise * 0.065 + shimmer * 0.038) * env_w

    write_stereo_wav(out_wav, pad)


async def tts_clip(text: str, voice: str, out_mp3: Path) -> None:
    if out_mp3.exists() and out_mp3.stat().st_size > 1000:
        return
    last_err = None
    for attempt in range(1, 6):
        try:
            comm = edge_tts.Communicate(text, voice)
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 1000:
                return
        except Exception as e:
            last_err = e
        await asyncio.sleep(1.5 * attempt)
    raise RuntimeError(f"TTS failed for {out_mp3.name} ({voice}): {last_err}")


def probe_duration(path: Path) -> float:
    res = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def build_language(lang: str) -> Path:
    print(f"\n=== Building OpenAI-style promo ({lang}) ===")
    c = CONTENT[lang]
    vo_keys = ["s1_vo", "s2_vo", "s3_vo", "s4_vo", "s5_vo", "s6_vo"]
    min_durs = [4.5, 6.2, 11.5, 11.0, 9.0, 4.8]

    vo_mp3s = []
    durs = []
    for i, (k, md) in enumerate(zip(vo_keys, min_durs), 1):
        mp3 = WORK / f"{lang}_vo_{i}.mp3"
        asyncio.run(tts_clip(c[k], c["voice"], mp3))
        vo_d = probe_duration(mp3)
        scene_d = max(md, vo_d + 1.2)
        vo_mp3s.append((mp3, vo_d))
        durs.append(scene_d)
        print(f"  scene {i}: vo={vo_d:.2f}s -> scene={scene_d:.2f}s")

    scenes = [WORK / f"{lang}_scene_{i}.mp4" for i in range(1, 7)]
    render_s1_hero(lang, durs[0], scenes[0])
    render_s2_cards(lang, durs[1], scenes[1])
    render_s3_gui_demo(lang, durs[2], scenes[2])
    render_animated_chart_scene(lang, c["s4_title"], c["s4_sub"], _render_speed_chart_frame, durs[3], scenes[3], "s4")
    render_animated_chart_scene(lang, c["s5_title"], c["s5_sub"], _render_vram_chart_frame, durs[4], scenes[4], "s5")
    render_s6_outro(lang, durs[5], scenes[5])

    xf = 0.6
    inputs: list[str] = []
    for sc in scenes:
        inputs += ["-i", str(sc)]

    fc_parts: list[str] = []
    cur_t = 0.0
    prev = "[0:v]"
    trans_times: list[float] = []
    for i in range(1, 6):
        cur_t += durs[i - 1] - xf
        trans_times.append(cur_t)
        out_lbl = "[v]" if i == 5 else f"[v{i}]"
        fc_parts.append(f"{prev}[{i}:v]xfade=transition=fade:duration={xf:.2f}:offset={cur_t:.2f}{out_lbl}")
        prev = out_lbl
    total_dur = sum(durs) - 5 * xf

    vid_only = WORK / f"{lang}_video.mp4"
    subprocess.run([
        "ffmpeg", "-y", *inputs, "-filter_complex", ";".join(fc_parts),
        "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", str(vid_only)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    pad_wav = WORK / f"{lang}_pad.wav"
    synth_ambient_pad(total_dur, trans_times, pad_wav)

    scene_starts = [0.0]
    for i in range(1, 6):
        scene_starts.append(scene_starts[-1] + durs[i - 1] - xf)

    aud_inputs = ["-i", str(pad_wav)]
    aud_fc = ["[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,volume=1.0[pad]"]
    mix_lbls = ["[pad]"]
    for i, (mp3, _) in enumerate(vo_mp3s):
        aud_inputs += ["-i", str(mp3)]
        delay_ms = int((scene_starts[i] + 0.45) * 1000)
        aud_fc.append(
            f"[{i+2}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"adelay={delay_ms}:all=1,volume=1.15[vo{i}]"
        )
        mix_lbls.append(f"[vo{i}]")
    aud_fc.append(f"{''.join(mix_lbls)}amix=inputs={len(mix_lbls)}:duration=first:normalize=0,alimiter=limit=0.95[aout]")

    final_mp4 = ROOT / f"promo_{lang}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", str(vid_only), *aud_inputs,
        "-filter_complex", ";".join(aud_fc),
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "44100",
        "-movflags", "+faststart", "-shortest", str(final_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  -> {final_mp4} ({total_dur:.2f}s)")
    return final_mp4


def main() -> None:
    resume = "--resume" in sys.argv[1:]
    en_mp4 = ROOT / "promo_en.mp4"
    if not (resume and en_mp4.exists()):
        en_mp4 = build_language("en")
    for lang in ("ru", "zh"):
        p = ROOT / f"promo_{lang}.mp4"
        if not (resume and p.exists()):
            build_language(lang)

    shutil.copy2(en_mp4, ROOT / "promo.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-i", str(en_mp4),
        "-vf", "fps=10,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
        str(ROOT / "promo.gif")
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("\nAll OpenAI-style promos + promo.gif built cleanly!")


if __name__ == "__main__":
    main()
