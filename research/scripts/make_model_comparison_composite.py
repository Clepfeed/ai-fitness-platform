"""Строит диаграмму сравнения конфигураций по Macro-F1, Micro-F1 и composite.

По умолчанию — все 20 конфигураций; с ``--main-only`` — 7 основных моделей
для презентации; с ``--core-only`` — 5 лучших моделей курсовой без уровней;
с ``--all-named`` — все 20 моделей с названиями без уровней.
Использует только pandas + Pillow, без matplotlib.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "research" / "artifacts" / "tables" / "stage_04_final_summary.csv"
API_COMPOSITE = ROOT / "research" / "artifacts" / "tables" / "stage_04c_llm_composite_api.csv"
OUT_PNG = ROOT / "research" / "artifacts" / "figures" / "model_comparison_f1_composite.png"
OUT_CSV = ROOT / "research" / "artifacts" / "tables" / "stage_04_model_comparison_composite.csv"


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

COLORS = {
    "macro": (46, 134, 171),      # #2E86AB
    "micro": (162, 59, 114),      # #A23B72
    "composite": (241, 143, 1),   # #F18F01
    "grid": (220, 220, 220),
    "axis": (90, 90, 90),
    "text": (35, 35, 35),
    "muted": (110, 110, 110),
    "best_bg": (234, 246, 235),
    "na_bg": (245, 245, 245),
    "alt_bg": (250, 250, 250),
    "bar_outline": None,
}

# Вариант для чёрно-белой печати: три хорошо различимых уровня светлоты.
PRINT_COLORS = {
    "macro": (11, 60, 93),        # #0B3C5D, тёмный синий
    "micro": (217, 119, 6),       # #D97706, янтарный
    "composite": (217, 217, 217), # #D9D9D9, светло-серый
    "grid": (210, 210, 210),
    "axis": (70, 70, 70),
    "text": (25, 25, 25),
    "muted": (95, 95, 95),
    "best_bg": (238, 238, 238),
    "na_bg": (247, 247, 247),
    "alt_bg": (252, 252, 252),
    "bar_outline": (70, 70, 70),
}

MAIN_MODELS = [
    "TF-IDF + LogReg | Enriched (Text-only)",
    "TF-IDF + LogReg | Raw (Text-only)",
    "TF-IDF + LightGBM | Enriched (Text+Meta)",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)",
    "BERT-small | Enriched (Text+Meta) → ONNX",
    "Colab T4: DistilBERT | Enriched (Text-only)",
    "DeepSeek Zero-shot (LLM)",
]

CORE_MODELS = [
    "DeepSeek Zero-shot (LLM)",
    "TF-IDF + LogReg | Enriched (Text-only)",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)",
    "Colab T4: DistilBERT | Enriched (Text-only)",
    "BERT-small | Enriched (Text+Meta) → ONNX",
]

CORE_SHORT = {
    "DeepSeek Zero-shot (LLM)": "DeepSeek V4.1 Flash 1017 (Zero-shot)",
    "TF-IDF + LogReg | Enriched (Text-only)": "TF-IDF + LogReg (Enriched Text-only)",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)": "Frozen bge-small + MLP (Enriched Text+Meta)",
    "Colab T4: DistilBERT | Enriched (Text-only)": "Colab T4: DistilBERT (Enriched Text-only)",
    "BERT-small | Enriched (Text+Meta) → ONNX": "BERT-small (Enriched Text+Meta, ONNX)",
}

ALL_NAMES = {
    "TF-IDF + LogReg | Enriched (Text-only)": "TF-IDF + LogReg (Enriched Text-only)",
    "TF-IDF + LogReg | Raw (Text-only)": "TF-IDF + LogReg (Raw Text-only)",
    "TF-IDF + LightGBM | Enriched (Text+Meta)": "TF-IDF + LightGBM (Enriched Text+Meta)",
    "TF-IDF + LogReg | Raw (Text+Meta)": "TF-IDF + LogReg (Raw Text+Meta)",
    "TF-IDF + LogReg | Enriched (Text+Meta)": "TF-IDF + LogReg (Enriched Text+Meta)",
    "TF-IDF + ClassifierChain | Enriched (Text+Meta)": "TF-IDF + ClassifierChain (Enriched Text+Meta)",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)": "Frozen bge-small + MLP (Enriched Text+Meta)",
    "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text+Meta)": "Frozen bge-small + LogReg (Enriched Text+Meta)",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text-only)": "Frozen bge-small + MLP (Enriched Text-only)",
    "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text-only)": "Frozen bge-small + LogReg (Enriched Text-only)",
    "BERT-small | Enriched (Text-only)": "BERT-small (Enriched Text-only)",
    "BERT-small | Enriched (Text+Meta) → ONNX": "BERT-small (Enriched Text+Meta, ONNX)",
    "Colab T4: DistilBERT | Enriched (Text-only)": "Colab T4: DistilBERT (Enriched Text-only)",
    "Colab T4: DistilBERT | Enriched (Text+Meta)": "Colab T4: DistilBERT (Enriched Text+Meta)",
    "Colab T4: distilroberta-base | Enriched (Text-only)": "Colab T4: DistilRoBERTa (Enriched Text-only)",
    "Colab T4: distilroberta-base | Enriched (Text+Meta)": "Colab T4: DistilRoBERTa (Enriched Text+Meta)",
    "Colab T4: BERT-small | Enriched (Text-only)": "Colab T4: BERT-small (Enriched Text-only)",
    "Colab T4: BERT-small | Enriched (Text+Meta)": "Colab T4: BERT-small (Enriched Text+Meta)",
    "DeepSeek Zero-shot (LLM)": "DeepSeek V4.1 Flash 1017 (Zero-shot)",
    "DeepSeek Few-shot (LLM)": "DeepSeek V4.1 Flash 1017 (Few-shot)",
}

PRODUCTION_MODEL = "TF-IDF + LogReg | Enriched (Text-only)"

SHORT = {
    "TF-IDF + LogReg | Enriched (Text-only)": "L1 · LogReg · Enriched T-only",
    "TF-IDF + LogReg | Raw (Text-only)": "L1 · LogReg · Raw T-only",
    "TF-IDF + LightGBM | Enriched (Text+Meta)": "L1 · LightGBM · Enriched T+Meta",
    "TF-IDF + LogReg | Raw (Text+Meta)": "L1 · LogReg · Raw T+Meta",
    "TF-IDF + LogReg | Enriched (Text+Meta)": "L1 · LogReg · Enriched T+Meta",
    "TF-IDF + ClassifierChain | Enriched (Text+Meta)": "L1 · ClassifierChain · Enriched T+Meta",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text+Meta)": "L2A · bge-small + MLP · Enriched T+Meta",
    "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text+Meta)": "L2A · bge-small + LogReg · Enriched T+Meta",
    "Frozen bge-small-en-v1.5 + MLP | Enriched (Text-only)": "L2A · bge-small + MLP · Enriched T-only",
    "Frozen bge-small-en-v1.5 + LogReg | Enriched (Text-only)": "L2A · bge-small + LogReg · Enriched T-only",
    "BERT-small | Enriched (Text-only)": "L2B · BERT-small · Enriched T-only",
    "BERT-small | Enriched (Text+Meta) → ONNX": "L2B · BERT-small · Enriched T+Meta → ONNX",
    "Colab T4: DistilBERT | Enriched (Text-only)": "L2B-colab · DistilBERT · Enriched T-only",
    "Colab T4: DistilBERT | Enriched (Text+Meta)": "L2B-colab · DistilBERT · Enriched T+Meta",
    "Colab T4: distilroberta-base | Enriched (Text-only)": "L2B-colab · DistilRoBERTa · Enriched T-only",
    "Colab T4: distilroberta-base | Enriched (Text+Meta)": "L2B-colab · DistilRoBERTa · Enriched T+Meta",
    "Colab T4: BERT-small | Enriched (Text-only)": "L2B-colab · BERT-small · Enriched T-only",
    "Colab T4: BERT-small | Enriched (Text+Meta)": "L2B-colab · BERT-small · Enriched T+Meta",
    "DeepSeek Zero-shot (LLM)": "L3 · DeepSeek Zero-shot (LLM)",
    "DeepSeek Few-shot (LLM)": "L3 · DeepSeek Few-shot (LLM)",
}


def load_data() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY)
    api = pd.read_csv(API_COMPOSITE)
    api = api[api["source"] == "official"].copy()

    api_by_model = {
        f"DeepSeek {row['mode']} (LLM)": (
            float(row["latency_single_ms"]),
            float(row["composite"]),
        )
        for _, row in api.iterrows()
    }

    rows = []
    for _, row in summary.iterrows():
        model = str(row["model"])
        macro = float(row["macro_f1"])
        micro = float(row["micro_f1"])

        if model in api_by_model:
            latency, composite = api_by_model[model]
            autonomy = 0.0
        elif pd.notna(row["latency_single_ms"]):
            latency = float(row["latency_single_ms"])
            speed = 1.0 / (1.0 + latency / 10.0)
            composite = 0.6 * macro + 0.3 * speed + 0.1
            autonomy = 1.0
        else:
            latency = float("nan")
            composite = float("nan")
            autonomy = float("nan")

        rows.append(
            {
                "level": str(row["level"]),
                "model": model,
                "label": SHORT.get(model, model),
                "macro_f1": macro,
                "micro_f1": micro,
                "latency_single_ms": latency,
                "autonomy": autonomy,
                "composite": composite,
            }
        )

    df = pd.DataFrame(rows)
    df["_has_comp"] = df["composite"].notna()
    df = df.sort_values(
        ["_has_comp", "composite", "macro_f1"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return df.drop(columns=["_has_comp"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--print",
        action="store_true",
        help="Вариант с палитрой, различимой в чёрно-белой печати",
    )
    parser.add_argument(
        "--main-only",
        action="store_true",
        help="Только основные модели для презентации (7 строк)",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Только 5 лучших моделей курсовой, без уровней",
    )
    parser.add_argument(
        "--all-named",
        action="store_true",
        help="Все модели с названиями без уровней",
    )
    args = parser.parse_args()

    modes = [args.main_only, args.core_only, args.all_named]
    if sum(modes) > 1:
        parser.error("--main-only, --core-only и --all-named взаимоисключающие")

    if args.core_only:
        suffix = "_core"
    elif args.main_only:
        suffix = "_main"
    elif args.all_named:
        suffix = "_all_named"
    else:
        suffix = ""

    if args.print:
        COLORS.update(PRINT_COLORS)
        out_png = OUT_PNG.with_name(f"model_comparison_f1_composite{suffix}_print.png")
    else:
        out_png = OUT_PNG.with_name(f"model_comparison_f1_composite{suffix}.png")
    out_csv = OUT_CSV.with_name(f"stage_04_model_comparison_composite{suffix}.csv")

    df = load_data()
    if args.core_only:
        df = df[df["model"].isin(CORE_MODELS)].copy()
        df["label"] = df["model"].map(CORE_SHORT).fillna(df["label"])
        df = df.sort_values("composite", ascending=False, na_position="last").reset_index(drop=True)
    elif args.main_only:
        df = df[df["model"].isin(MAIN_MODELS)].reset_index(drop=True)
    elif args.all_named:
        df = df.copy()
        df["label"] = df["model"].map(ALL_NAMES).fillna(df["model"])
        df = df.sort_values("composite", ascending=False, na_position="last").reset_index(drop=True)
    out_df = df.drop(columns=["level"]) if (args.core_only or args.all_named) else df
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    if args.core_only:
        width, height = 3600, 1750
    elif args.main_only:
        width, height = 3600, 2100
    else:
        width, height = 3600, 2700

    best_rows = df.index[df["model"] == PRODUCTION_MODEL]
    best_i = int(best_rows[0]) if len(best_rows) else 0
    left, right, top, bottom = 1040, 300, 150, 260
    plot_w = width - left - right
    plot_h = height - top - bottom
    row_h = plot_h / len(df)
    if args.main_only or args.core_only:
        bar_h, gap = 34, 6
    else:
        bar_h, gap = 27, 5

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    compact = args.main_only or args.core_only
    row_size = 28 if compact else 23
    value_size = 20 if compact else 17
    axis_size = 23 if compact else 20
    axis_label_size = 27 if compact else 23
    legend_size = 24 if compact else 21
    note_size = 18 if compact else 16

    font_row = font(row_size)
    font_value = font(value_size)
    font_axis = font(axis_size)
    font_axis_label = font(axis_label_size)
    font_legend = font(legend_size)
    font_note = font(note_size)
    font_bold = font(21, bold=True)
    font_title = font(46, bold=True)
    font_subtitle = font(26)

    if args.main_only or args.core_only or args.all_named:
        if args.core_only:
            title = "Лучшие модели: качество и composite"
        elif args.all_named:
            title = "Все модели: качество и composite"
        else:
            title = "Основные модели: качество и composite"
        draw.text(
            (40, 30),
            title,
            font=font_title,
            fill=COLORS["text"],
            anchor="la",
        )
        draw.text(
            (42, 98),
            "gold_test, 300 упражнений; зелёным выделен production-выбор",
            font=font_subtitle,
            fill=COLORS["muted"],
            anchor="la",
        )

    def x_of(value: float) -> float:
        return left + value * plot_w

    # Фон строк: лучший composite, строки без composite и чередование.
    for i, row in df.iterrows():
        y0 = top + i * row_h
        y1 = y0 + row_h
        if i == best_i:
            fill = COLORS["best_bg"]
        elif pd.isna(row["composite"]):
            fill = COLORS["na_bg"]
        elif i % 2 == 1:
            fill = COLORS["alt_bg"]
        else:
            fill = None
        if fill:
            draw.rectangle([0, y0, width, y1], fill=fill)

    # Сетка.
    for tick in [i / 10 for i in range(11)]:
        x = x_of(tick)
        color = COLORS["axis"] if tick in (0.0, 1.0) else COLORS["grid"]
        draw.line([(x, top), (x, top + plot_h)], fill=color, width=2 if tick in (0.0, 1.0) else 1)

    # Бары и подписи.
    for i, row in df.iterrows():
        center = top + i * row_h + row_h / 2
        y_macro = center - bar_h - gap
        y_micro = center
        y_comp = center + bar_h + gap

        for value, y, color in (
            (row["macro_f1"], y_macro, COLORS["macro"]),
            (row["micro_f1"], y_micro, COLORS["micro"]),
        ):
            x1 = x_of(float(value))
            draw.rectangle(
                [left, y - bar_h / 2, x1, y + bar_h / 2],
                fill=color,
                outline=COLORS["bar_outline"],
                width=2 if COLORS["bar_outline"] else 1,
            )
            draw.text((x1 + 9, y), f"{value:.3f}", font=font_value, fill=COLORS["text"], anchor="lm")

        if pd.notna(row["composite"]):
            value = float(row["composite"])
            x1 = x_of(value)
            draw.rectangle(
                [left, y_comp - bar_h / 2, x1, y_comp + bar_h / 2],
                fill=COLORS["composite"],
                outline=COLORS["bar_outline"],
                width=2 if COLORS["bar_outline"] else 1,
            )
            draw.text((x1 + 9, y_comp), f"{value:.3f}", font=font_value, fill=COLORS["text"], anchor="lm")
        else:
            draw.text((left + 10, y_comp), "n/a", font=font_value, fill=COLORS["muted"], anchor="lm")

        draw.text(
            (left - 24, center),
            row["label"],
            font=font_row,
            fill=COLORS["text"],
            anchor="rm",
        )

    # Ось X.
    for tick in [i / 10 for i in range(11)]:
        x = x_of(tick)
        draw.line([(x, top + plot_h), (x, top + plot_h + 10)], fill=COLORS["axis"], width=2)
        draw.text(
            (x, top + plot_h + 26),
            f"{tick:.1f}",
            font=font_axis,
            fill=COLORS["text"],
            anchor="ma",
        )

    draw.text(
        (left + plot_w / 2, top + plot_h + 82),
        "Значение метрики на gold_test",
        font=font_axis_label,
        fill=COLORS["text"],
        anchor="ma",
    )

    # Легенда сверху справа, без заголовка.
    legend_items = [
        ("Macro-F1", COLORS["macro"]),
        ("Micro-F1", COLORS["micro"]),
        ("Composite", COLORS["composite"]),
    ]
    lx = width - right - 650
    ly = 55
    for name, color in legend_items:
        draw.rectangle(
            [lx, ly, lx + 28, ly + 28],
            fill=color,
            outline=COLORS["bar_outline"],
            width=2 if COLORS["bar_outline"] else 1,
        )
        draw.text((lx + 40, ly + 14), name, font=font_legend, fill=COLORS["text"], anchor="lm")
        lx += 205

    # Сноска.
    note = (
        "Composite = 0.60 × Macro-F1 + 0.30 × 1/(1 + latency_ms/10) + 0.10 × autonomy. "
        "n/a — для Colab-запусков single latency не измерялась."
    )
    show_notes = args.main_only or args.core_only or args.all_named
    note_y = height - 58 if show_notes else height - 45
    draw.text((30, note_y), note, font=font_note, fill=COLORS["muted"], anchor="lm")
    if show_notes:
        draw.text(
            (30, height - 24),
            "DeepSeek V4.1 Flash 1017 — внешний API: latency 2971.8 мс, autonomy = 0; поэтому composite ниже, несмотря на высокий Macro-F1.",
            font=font_note,
            fill=COLORS["muted"],
            anchor="lm",
        )

    # Тонкая рамка вокруг области графика.
    draw.rectangle([left, top, left + plot_w, top + plot_h], outline=COLORS["axis"], width=2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG", optimize=True)
    print(out_png)
    print(out_csv)


if __name__ == "__main__":
    main()
