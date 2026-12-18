"""Готовит рисунки 2.2 и 2.3 для отчёта.

2.2 — кривые обучения шести запусков в Google Colab T4.
2.3 — общее сопоставление локальных, облачных и языковых моделей на gold_test.

Используется только pandas + Pillow, без matplotlib.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "research" / "artifacts" / "stage4_neural_outputs" / "runs"
SUMMARY = ROOT / "research" / "artifacts" / "tables" / "stage_04_final_summary.csv"
OUT_DIR = ROOT / "research" / "artifacts" / "figures"
OUT_22 = OUT_DIR / "fig_2_2_colab_training_curves.png"
OUT_23 = OUT_DIR / "fig_2_3_model_family_comparison.png"
OUT_CSV = ROOT / "research" / "artifacts" / "tables" / "fig_2_3_model_family_comparison.csv"


_FONT_ROOTS: list[Path] = []


def _register_font_roots() -> list[Path]:
    if _FONT_ROOTS:
        return _FONT_ROOTS
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR")
        if windir:
            _FONT_ROOTS.append(Path(windir) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            _FONT_ROOTS.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    else:
        _FONT_ROOTS.extend(
            [
                Path("/usr/share/fonts"),
                Path("/usr/local/share/fonts"),
                Path("/Library/Fonts"),
                Path("/System/Library/Fonts"),
                Path.home() / ".local" / "share" / "fonts",
                Path.home() / ".fonts",
            ]
        )
    try:
        import matplotlib

        _FONT_ROOTS.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    return _FONT_ROOTS


def _font_candidates(bold: bool) -> list[Path]:
    names = (
        ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
    )
    found: list[Path] = []
    for root in _register_font_roots():
        for name in names:
            direct = root / name
            if direct.is_file():
                found.append(direct)
            elif root.exists():
                found.extend(sorted(root.rglob(name))[:1])
    return found


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for path in _font_candidates(bold):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


TEXT = (30, 30, 30)
MUTED = (100, 100, 100)
GRID = (218, 218, 218)
AXIS = (80, 80, 80)
WHITE = (255, 255, 255)

COLOR_MACRO = (31, 78, 121)    # #1F4E79, тёмный синий
COLOR_MICRO = (217, 119, 6)    # #D97706, янтарный
COLOR_LOCAL = (31, 78, 121)
COLOR_CLOUD = (217, 119, 6)
COLOR_LLM = (106, 76, 147)

SERIES = [
    ("bert_small_text_meta", "BERT-small · Text+Meta", (31, 78, 121), "solid", "o"),
    ("bert_small_text_only", "BERT-small · Text-only", (217, 119, 6), "dashed", "s"),
    ("distilbert_text_meta", "DistilBERT · Text+Meta", (42, 157, 143), "solid", "^"),
    ("distilbert_text_only", "DistilBERT · Text-only", (192, 57, 43), "dashed", "v"),
    ("distilroberta_text_meta", "DistilRoBERTa · Text+Meta", (106, 76, 147), "dashdot", "D"),
    ("distilroberta_text_only", "DistilRoBERTa · Text-only", (90, 90, 90), "dotted", "x"),
]

SHORT = {
    "TF-IDF + LogReg | Enriched (Text-only)": "L1 · TF-IDF LogReg · Enriched T-only",
    "TF-IDF + LogReg | Raw (Text-only)": "L1 · TF-IDF LogReg · Raw T-only",
    "TF-IDF + LightGBM | Enriched (Text+Meta)": "L1 · TF-IDF LightGBM · Enriched T+Meta",
    "TF-IDF + LogReg | Raw (Text+Meta)": "L1 · TF-IDF LogReg · Raw T+Meta",
    "TF-IDF + LogReg | Enriched (Text+Meta)": "L1 · TF-IDF LogReg · Enriched T+Meta",
    "TF-IDF + ClassifierChain | Enriched (Text+Meta)": "L1 · TF-IDF ClassifierChain · Enriched T+Meta",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)": "L2A · bge-small + MLP · Enriched T+Meta",
    "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text+Meta)": "L2A · bge-small + LogReg · Enriched T+Meta",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text-only)": "L2A · bge-small + MLP · Enriched T-only",
    "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text-only)": "L2A · bge-small + LogReg · Enriched T-only",
    "BERT-small | Enriched (Text-only)": "L2B · BERT-small · Enriched T-only",
    "BERT-small | Enriched (Text+Meta) → ONNX": "L2B · BERT-small · Enriched T+Meta → ONNX",
    "Colab T4: DistilBERT | Enriched (Text-only)": "Colab T4 · DistilBERT · Enriched T-only",
    "Colab T4: DistilBERT | Enriched (Text+Meta)": "Colab T4 · DistilBERT · Enriched T+Meta",
    "Colab T4: distilroberta-base | Enriched (Text-only)": "Colab T4 · DistilRoBERTa · Enriched T-only",
    "Colab T4: distilroberta-base | Enriched (Text+Meta)": "Colab T4 · DistilRoBERTa · Enriched T+Meta",
    "Colab T4: BERT-small | Enriched (Text-only)": "Colab T4 · BERT-small · Enriched T-only",
    "Colab T4: BERT-small | Enriched (Text+Meta)": "Colab T4 · BERT-small · Enriched T+Meta",
    "DeepSeek Zero-shot (LLM)": "DeepSeek Zero-shot (LLM)",
    "DeepSeek Few-shot (LLM)": "DeepSeek Few-shot (LLM)",
}



def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill: tuple[int, int, int],
    width: int,
    pattern: tuple[int, ...],
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    i = 0
    while pos < length:
        seg = min(pattern[i % len(pattern)], length - pos)
        if i % 2 == 0:
            a = (x1 + ux * pos, y1 + uy * pos)
            b = (x1 + ux * (pos + seg), y1 + uy * (pos + seg))
            draw.line([a, b], fill=fill, width=width)
        pos += seg
        i += 1


def draw_line(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int,
    style: str,
) -> None:
    patterns = {
        "solid": (10_000,),
        "dashed": (18, 10),
        "dashdot": (20, 8, 4, 8),
        "dotted": (3, 9),
    }
    pattern = patterns[style]
    for p1, p2 in zip(points, points[1:]):
        if style == "solid":
            draw.line([p1, p2], fill=color, width=width)
        else:
            draw_dashed_line(draw, p1, p2, color, width, pattern)


def draw_marker(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    kind: str,
    color: tuple[int, int, int],
    size: int = 8,
) -> None:
    halo = WHITE
    if kind == "o":
        draw.ellipse([x - size, y - size, x + size, y + size], fill=color, outline=halo, width=2)
    elif kind == "s":
        draw.rectangle([x - size, y - size, x + size, y + size], fill=color, outline=halo, width=2)
    elif kind == "^":
        draw.polygon([(x, y - size), (x - size, y + size), (x + size, y + size)], fill=color, outline=halo)
    elif kind == "v":
        draw.polygon([(x, y + size), (x - size, y - size), (x + size, y - size)], fill=color, outline=halo)
    elif kind == "D":
        draw.polygon([(x, y - size), (x + size, y), (x, y + size), (x - size, y)], fill=color, outline=halo)
    elif kind == "x":
        draw.line([(x - size, y - size), (x + size, y + size)], fill=color, width=3)
        draw.line([(x - size, y + size), (x + size, y - size)], fill=color, width=3)


def rotated_text(
    img: Image.Image,
    text: str,
    center: tuple[int, int],
    fnt: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = fnt.getbbox(text)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tmp = Image.new("RGBA", (w + 12, h + 12), (255, 255, 255, 0))
    d = ImageDraw.Draw(tmp)
    d.text((6, 6), text, font=fnt, fill=fill)
    tmp = tmp.rotate(90, expand=True)
    img.paste(tmp, (int(center[0] - tmp.width / 2), int(center[1] - tmp.height / 2)), tmp)


def make_training_curves() -> None:
    histories = {}
    for key, label, color, style, marker in SERIES:
        path = RUNS_DIR / key / "training_history.json"
        histories[key] = json.loads(path.read_text(encoding="utf-8"))

    width, height = 3600, 1700
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    f_title = font(27, bold=True)
    f_axis = font(21)
    f_tick = font(18)
    f_legend = font(20)
    f_note = font(16)

    panels = [
        {
            "key": "loss",
            "x0": 180,
            "x1": 1700,
            "title": "а) Потери на обучении (train loss)",
            "ylim": (0.4, 1.2),
            "yticks": [0.4 + i * 0.1 for i in range(9)],
            "ylabel": "Train loss",
            "get": lambda h: [float(r["train_loss"]) for r in h],
        },
        {
            "key": "dev",
            "x0": 1920,
            "x1": 3440,
            "title": "б) Macro-F1 на dev-выборке (gold_dev)",
            "ylim": (0.50, 0.90),
            "yticks": [0.50 + i * 0.05 for i in range(9)],
            "ylabel": "Dev Macro-F1",
            "get": lambda h: [float(r["dev_macro_f1"]) for r in h],
        },
    ]

    top, bottom = 205, 1510
    for panel in panels:
        x0, x1 = panel["x0"], panel["x1"]
        px0, px1 = x0 + 115, x1 - 30
        py0, py1 = top, bottom
        ymin, ymax = panel["ylim"]

        def y_of(v: float) -> float:
            return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

        # Заголовок панели.
        draw.text(((x0 + x1) / 2, 165), panel["title"], font=f_title, fill=TEXT, anchor="ma")

        # Сетка и подписи Y.
        for tick in panel["yticks"]:
            y = y_of(tick)
            draw.line([(px0, y), (px1, y)], fill=GRID, width=1)
            draw.text((px0 - 18, y), f"{tick:.2f}", font=f_tick, fill=TEXT, anchor="rm")

        # Оси.
        draw.line([(px0, py0), (px0, py1)], fill=AXIS, width=2)
        draw.line([(px0, py1), (px1, py1)], fill=AXIS, width=2)

        # Тики X.
        for epoch in [1, 2, 3, 4]:
            x = px0 + (epoch - 1) / 3 * (px1 - px0)
            draw.line([(x, py1), (x, py1 + 10)], fill=AXIS, width=2)
            draw.text((x, py1 + 18), str(epoch), font=f_tick, fill=TEXT, anchor="ma")

        draw.text(((px0 + px1) / 2, py1 + 62), "Эпоха", font=f_axis, fill=TEXT, anchor="ma")
        rotated_text(img, panel["ylabel"], (x0 + 38, (py0 + py1) / 2), f_axis, TEXT)

        # Кривые.
        for key, label, color, style, marker in SERIES:
            values = panel["get"](histories[key])
            points = [
                (
                    px0 + (i) / 3 * (px1 - px0),
                    y_of(v),
                )
                for i, v in enumerate(values)
            ]
            draw_line(draw, points, color, 4, style)
            for x, y in points:
                draw_marker(draw, x, y, marker, color, 7)

    # Общая легенда сверху.
    legend_x = 250
    legend_y = 36
    col_width = 1120
    for i, (_, label, color, style, marker) in enumerate(SERIES):
        col = i % 3
        row = i // 3
        x = legend_x + col * col_width
        y = legend_y + row * 62
        if style == "solid":
            draw.line([(x, y), (x + 68, y)], fill=color, width=4)
        else:
            draw_dashed_line(
                draw,
                (x, y),
                (x + 68, y),
                color,
                4,
                {"dashed": (14, 8), "dashdot": (16, 7, 4, 7), "dotted": (3, 8)}[style],
            )
        draw_marker(draw, x + 34, y, marker, color, 7)
        draw.text((x + 84, y), label, font=f_legend, fill=TEXT, anchor="lm")

    draw.text(
        (30, height - 38),
        "Google Colab T4 · 6 запусков · 4 эпохи · train = silver_labeled (2459), dev = gold_dev (150)",
        font=f_note,
        fill=MUTED,
        anchor="lm",
    )

    OUT_22.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_22, "PNG", optimize=True)
    print(OUT_22)


def make_family_comparison() -> None:
    df = pd.read_csv(SUMMARY)
    df["family"] = df["level"].map(
        lambda x: "local" if str(x) in {"1", "2A", "2B"} else ("cloud" if str(x) == "2B-colab" else "llm")
    )
    df["label"] = df["model"].map(SHORT).fillna(df["model"])

    groups = [
        (
            "ЛОКАЛЬНЫЕ МОДЕЛИ (CPU)",
            df[df["family"] == "local"].sort_values("macro_f1", ascending=False),
            (232, 240, 247),
            COLOR_LOCAL,
        ),
        (
            "ОБЛАЧНЫЕ МОДЕЛИ (GOOGLE COLAB T4)",
            df[df["family"] == "cloud"].sort_values("macro_f1", ascending=False),
            (255, 243, 224),
            COLOR_CLOUD,
        ),
        (
            "ЯЗЫКОВЫЕ МОДЕЛИ (DEEPSEEK API)",
            df[df["family"] == "llm"].sort_values("macro_f1", ascending=False),
            (243, 232, 247),
            COLOR_LLM,
        ),
    ]

    width, height = 3600, 3000
    left, right = 1010, 280
    top, bottom = 170, 230
    plot_w = width - left - right
    row_h = 110
    header_h = 65

    total_rows_h = sum(len(g[1]) for g in groups) * row_h + len(groups) * header_h
    plot_h = total_rows_h

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    f_header = font(25, bold=True)
    f_row = font(21)
    f_value = font(17)
    f_tick = font(18)
    f_axis = font(22)
    f_legend = font(21)
    f_note = font(16)

    # Легенда метрик сверху.
    lx, ly = width - right - 620, 55
    for name, color in (("Macro-F1", COLOR_MACRO), ("Micro-F1", COLOR_MICRO)):
        draw.rectangle([lx, ly, lx + 30, ly + 30], fill=color, outline=(70, 70, 70), width=1)
        draw.text((lx + 44, ly + 15), name, font=f_legend, fill=TEXT, anchor="lm")
        lx += 300

    plot_bottom = top + total_rows_h

    # Сетка рисуется до баров, чтобы не перекрывать их.
    for i in range(11):
        tick = i / 10
        x = left + tick * plot_w
        draw.line(
            [(x, top), (x, plot_bottom)],
            fill=GRID if i not in (0, 10) else AXIS,
            width=1 if i not in (0, 10) else 2,
        )

    y_cursor = top
    for header, rows, header_bg, header_color in groups:
        # Полоса-заголовок группы.
        draw.rectangle([0, y_cursor, width, y_cursor + header_h], fill=header_bg)
        draw.text((34, y_cursor + header_h / 2), header, font=f_header, fill=header_color, anchor="lm")
        y_cursor += header_h

        for _, row in rows.iterrows():
            center = y_cursor + row_h / 2
            macro = float(row["macro_f1"])
            micro = float(row["micro_f1"])
            bar_h = 27
            gap = 6

            for value, dy, color in (
                (macro, -(bar_h + gap), COLOR_MACRO),
                (micro, 0, COLOR_MICRO),
            ):
                x1 = left + value * plot_w
                draw.rectangle(
                    [left, center + dy - bar_h / 2, x1, center + dy + bar_h / 2],
                    fill=color,
                    outline=(70, 70, 70),
                    width=1,
                )
                draw.text((x1 + 10, center + dy), f"{value:.3f}", font=f_value, fill=TEXT, anchor="lm")

            draw.text((left - 24, center), row["label"], font=f_row, fill=TEXT, anchor="rm")
            y_cursor += row_h

    # Подписи оси X.
    for i in range(11):
        tick = i / 10
        x = left + tick * plot_w
        draw.text((x, plot_bottom + 22), f"{tick:.1f}", font=f_tick, fill=TEXT, anchor="ma")

    draw.line([(left, top), (left, plot_bottom)], fill=AXIS, width=2)
    draw.line([(left, plot_bottom), (left + plot_w, plot_bottom)], fill=AXIS, width=2)

    draw.text(
        (left + plot_w / 2, plot_bottom + 78),
        "F1 на gold_test",
        font=f_axis,
        fill=TEXT,
        anchor="ma",
    )

    draw.text(
        (30, height - 45),
        "Macro-F1 и Micro-F1 на gold_test (300 строк). Локальные — CPU; облачные — Google Colab T4; языковые — DeepSeek API (zero/few-shot).",
        font=f_note,
        fill=MUTED,
        anchor="lm",
    )

    # Выгружаем данные, чтобы отчёт был воспроизводимым.
    out_rows = []
    for header, rows, _, _ in groups:
        for _, row in rows.iterrows():
            out_rows.append(
                {
                    "family": header,
                    "level": row["level"],
                    "model": row["model"],
                    "macro_f1": row["macro_f1"],
                    "micro_f1": row["micro_f1"],
                }
            )
    pd.DataFrame(out_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    OUT_23.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_23, "PNG", optimize=True)
    print(OUT_23)


if __name__ == "__main__":
    make_training_curves()
    make_family_comparison()
