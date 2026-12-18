#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Валидация и статистический аудит Gold-разметки.

Проверяет `research/data/splits/gold_dev.csv` и `gold_test.csv`:
  * полноту и допустимость значений 14 целевых меток;
  * строки с нулевой суммой меток;
  * потенциальные ошибки разметчика по метаданным;
  * статистику для курсовой (число меток, частоты, has_desc, пары);
  * список всех заполненных annotation_notes.

Артефакты:
  research/reports/stage_01_gold_annotation_stats.md
  research/artifacts/figures/gold_label_distribution.png  (если есть matplotlib)
  research/EXPERIMENT_LOG.md                              (блок с итогами Gold)

Запуск:
    python research/scripts/validate_gold.py
    python research/scripts/validate_gold.py --strict
    python research/scripts/validate_gold.py --no-figure --no-log

Зависимости: pandas. matplotlib/seaborn — опционально.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


# ---------------------------------------------------------------------------
# Пути и константы
# ---------------------------------------------------------------------------

RESEARCH_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = RESEARCH_DIR / "data" / "splits"
DEFAULT_REPORT_PATH = RESEARCH_DIR / "reports" / "stage_01_gold_annotation_stats.md"
DEFAULT_FIGURE_PATH = RESEARCH_DIR / "artifacts" / "figures" / "gold_label_distribution.png"
DEFAULT_LOG_PATH = RESEARCH_DIR / "EXPERIMENT_LOG.md"

SOURCE_FILES: list[tuple[str, str]] = [
    ("gold_dev", "gold_dev.csv"),
    ("gold_test", "gold_test.csv"),
]

LABELS: list[str] = [
    "knee_dominant",
    "hip_dominant",
    "lunge_unilateral",
    "horizontal_push",
    "vertical_push",
    "horizontal_pull",
    "vertical_pull",
    "core_flexion_ext",
    "core_anti_movement",
    "rotation_spiral",
    "carry_locomotion",
    "explosive_plyometric",
    "mobility_stretch",
    "local_isolation",
]

LABEL_RU: dict[str, str] = {
    "knee_dominant": "Коленно-доминантное",
    "hip_dominant": "Тазово-доминантное",
    "lunge_unilateral": "Выпад / односторонняя опора",
    "horizontal_push": "Горизонтальный жим",
    "vertical_push": "Вертикальный жим",
    "horizontal_pull": "Горизонтальная тяга",
    "vertical_pull": "Вертикальная тяга",
    "core_flexion_ext": "Сгибание / разгибание корпуса",
    "core_anti_movement": "Стабилизация кора / изометрия",
    "rotation_spiral": "Вращение / ротация",
    "carry_locomotion": "Перенос груза / локомоция",
    "explosive_plyometric": "Взрывное / плиометрика",
    "mobility_stretch": "Растяжка / мобильность",
    "local_isolation": "Локальная изоляция",
}

LABEL_SHORT: dict[str, str] = {
    "knee_dominant": "Колено",
    "hip_dominant": "Таз",
    "lunge_unilateral": "Выпад",
    "horizontal_push": "Жим",
    "vertical_push": "Жим↑",
    "horizontal_pull": "Тяга",
    "vertical_pull": "Тяга↑",
    "core_flexion_ext": "Кор",
    "core_anti_movement": "Анти",
    "rotation_spiral": "Ротац.",
    "carry_locomotion": "Кэрри",
    "explosive_plyometric": "Взрыв",
    "mobility_stretch": "Моб.",
    "local_isolation": "Изол.",
}

LABEL_GROUP: dict[str, str] = {
    "knee_dominant": "legs",
    "hip_dominant": "legs",
    "lunge_unilateral": "legs",
    "horizontal_push": "upper",
    "vertical_push": "upper",
    "horizontal_pull": "upper",
    "vertical_pull": "upper",
    "core_flexion_ext": "core",
    "core_anti_movement": "core",
    "rotation_spiral": "core",
    "carry_locomotion": "other",
    "explosive_plyometric": "other",
    "mobility_stretch": "other",
    "local_isolation": "other",
}

GROUP_TITLES: dict[str, str] = {
    "legs": "Ноги и таз",
    "upper": "Верх: жимы и тяги",
    "core": "Кор и вращение",
    "other": "Прочие паттерны",
}

GROUP_COLORS: dict[str, str] = {
    "legs": "#2563eb",
    "upper": "#7c3aed",
    "core": "#059669",
    "other": "#d97706",
}

REQUIRED_COLUMNS: list[str] = [
    "row_idx",
    "Title",
    "Desc",
    "has_desc",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
    *LABELS,
    "annotation_notes",
]

TRUE_VALUES = {"1", "1.0", "true", "t", "yes", "y"}
FALSE_VALUES = {"0", "0.0", "false", "f", "no", "n"}

LOG_START = "<!-- GOLD_VALIDATION:START -->"
LOG_END = "<!-- GOLD_VALIDATION:END -->"

ANOMALY_RULES: list[tuple[str, str]] = [
    (
        "stretching_without_mobility",
        "`Type=Stretching`, но `mobility_stretch=0`",
    ),
    (
        "plyometrics_without_explosive",
        "`Type=Plyometrics`, но `explosive_plyometric=0`",
    ),
    (
        "compound_only_isolation",
        "`Is_Compound=1`, но единственная метка — `local_isolation`",
    ),
    (
        "isolation_many_patterns",
        "`Is_Compound=0`, но выбрано ≥3 паттернов",
    ),
    (
        "loaded_mobility_only",
        "`Equipment` = Barbell/Dumbbell и только `mobility_stretch` без других меток",
    ),
]


# ---------------------------------------------------------------------------
# Модель строки и утилиты
# ---------------------------------------------------------------------------

@dataclass
class RowAudit:
    source: str
    csv_index: int
    row_idx: str
    title: str
    labels: dict[str, str]
    missing: list[str]
    invalid: dict[str, str]
    complete: bool
    positive: list[str]
    has_desc: bool
    exercise_type: str
    equipment: str
    is_compound: bool | None
    notes: str

    @property
    def label_count(self) -> int:
        return len(self.positive)


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.casefold() in {"nan", "none", "<na>"}:
        return ""
    return text


def _parse_bool(value: Any) -> bool | None:
    text = _text(value).casefold()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    return None


def _parse_label(value: Any) -> str:
    text = _text(value)
    return text if text in {"0", "1"} else ""


def _fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _pct(count: int, denominator: int, digits: int = 1) -> str:
    if denominator <= 0:
        return "—"
    return f"{count / denominator * 100:.{digits}f}%"


def _label_list_text(row: RowAudit) -> str:
    if not row.positive:
        return "0" if row.complete else "— (неполно)"
    text = ", ".join(row.positive)
    return text if row.complete else f"{text} (неполно)"


def _compound_text(value: bool | None) -> str:
    if value is True:
        return "1"
    if value is False:
        return "0"
    return "—"


def _md_cell(value: Any) -> str:
    text = str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("|", "\\|")
    text = text.replace("\n", "<br>")
    return text


def _md_table(
    headers: Iterable[str],
    rows: Iterable[Iterable[Any]],
    aligns: Iterable[str] | None = None,
) -> str:
    headers = list(headers)
    rows = list(rows)
    if aligns is None:
        aligns = ["---"] * len(headers)
    aligns = list(aligns)
    lines = [
        "| " + " | ".join(_md_cell(header) for header in headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def _display_path(path: Path, base: Path = RESEARCH_DIR) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


# ---------------------------------------------------------------------------
# Загрузка и первичный аудит
# ---------------------------------------------------------------------------

def load_dataframe(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            f"В {path.name} отсутствуют обязательные столбцы: {', '.join(missing_columns)}"
        )
    return df


def audit_file(path: Path) -> list[RowAudit]:
    df = load_dataframe(path)
    records: list[RowAudit] = []

    for position, raw in df.iterrows():
        labels = {label: _parse_label(raw[label]) for label in LABELS}
        invalid = {
            label: _text(raw[label])
            for label in LABELS
            if labels[label] == ""
        }
        missing = list(invalid)
        positive = [label for label in LABELS if labels[label] == "1"]

        records.append(
            RowAudit(
                source=path.name,
                csv_index=int(position),
                row_idx=_text(raw["row_idx"]),
                title=_text(raw["Title"]),
                labels=labels,
                missing=missing,
                invalid=invalid,
                complete=not missing,
                positive=positive,
                has_desc=bool(_parse_bool(raw["has_desc"])),
                exercise_type=_text(raw["Type"]),
                equipment=_text(raw["Equipment"]),
                is_compound=_parse_bool(raw["Is_Compound"]),
                notes=_text(raw["annotation_notes"]),
            )
        )

    return records


def summarize(records: list[RowAudit]) -> dict[str, Any]:
    complete = [row for row in records if row.complete]
    incomplete = [row for row in records if not row.complete]
    zero_label = [row for row in complete if row.label_count == 0]
    return {
        "total": len(records),
        "complete": len(complete),
        "incomplete": len(incomplete),
        "missing_cells": sum(len(row.missing) for row in records),
        "zero_label": zero_label,
        "notes": sum(1 for row in records if row.notes),
    }


# ---------------------------------------------------------------------------
# Аномалии
# ---------------------------------------------------------------------------

def find_anomalies(records: list[RowAudit]) -> dict[str, list[RowAudit]]:
    findings: dict[str, list[RowAudit]] = {rule_id: [] for rule_id, _ in ANOMALY_RULES}

    for row in records:
        if not row.complete:
            continue

        type_key = row.exercise_type.casefold()
        equipment_key = row.equipment.casefold()
        selected = set(row.positive)
        total = row.label_count

        if type_key == "stretching" and row.labels["mobility_stretch"] != "1":
            findings["stretching_without_mobility"].append(row)

        if type_key == "plyometrics" and row.labels["explosive_plyometric"] != "1":
            findings["plyometrics_without_explosive"].append(row)

        if row.is_compound is True and total == 1 and selected == {"local_isolation"}:
            findings["compound_only_isolation"].append(row)

        if row.is_compound is False and total >= 3:
            findings["isolation_many_patterns"].append(row)

        if (
            equipment_key in {"barbell", "dumbbell"}
            and total == 1
            and selected == {"mobility_stretch"}
        ):
            findings["loaded_mobility_only"].append(row)

    return findings


# ---------------------------------------------------------------------------
# Статистика
# ---------------------------------------------------------------------------

def compute_statistics(records: list[RowAudit]) -> dict[str, Any]:
    complete = [row for row in records if row.complete]
    counts = [row.label_count for row in complete]
    n = len(complete)

    if n:
        mean = statistics.fmean(counts)
        median = statistics.median(counts)
        minimum = min(counts)
        maximum = max(counts)
    else:
        mean = median = minimum = maximum = None

    distribution: dict[str, int] = {
        "0": sum(1 for count in counts if count == 0),
        "1": sum(1 for count in counts if count == 1),
        "2": sum(1 for count in counts if count == 2),
        "3": sum(1 for count in counts if count == 3),
        "4+": sum(1 for count in counts if count >= 4),
    }

    desc_subset = {
        True: [row for row in complete if row.has_desc],
        False: [row for row in complete if not row.has_desc],
    }

    label_counts = {
        label: sum(1 for row in complete if row.labels[label] == "1")
        for label in LABELS
    }
    label_counts_desc = {
        desc: {
            label: sum(1 for row in subset if row.labels[label] == "1")
            for label in LABELS
        }
        for desc, subset in desc_subset.items()
    }

    pair_counter: Counter[tuple[str, str]] = Counter()
    for row in complete:
        for first, second in combinations(row.positive, 2):
            pair_counter[tuple(sorted((first, second)))] += 1
    top_pairs = sorted(
        pair_counter.items(),
        key=lambda item: (-item[1], item[0]),
    )[:10]

    return {
        "n": n,
        "n_desc_true": len(desc_subset[True]),
        "n_desc_false": len(desc_subset[False]),
        "mean": mean,
        "median": median,
        "min": minimum,
        "max": maximum,
        "distribution": distribution,
        "label_counts": label_counts,
        "label_counts_desc": label_counts_desc,
        "top_pairs": top_pairs,
    }


# ---------------------------------------------------------------------------
# График
# ---------------------------------------------------------------------------

def build_figure(stats: dict[str, Any], path: Path) -> tuple[bool, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as exc:  # noqa: BLE001 - библиотека опциональна
        return False, f"matplotlib недоступен ({exc.__class__.__name__})"

    if stats["n"] == 0:
        return False, "нет полностью размеченных строк"

    try:
        try:
            import seaborn as sns

            sns.set_theme(style="whitegrid", context="notebook")
        except Exception:
            pass

        plt.rcParams["font.family"] = "DejaVu Sans"
        plt.rcParams["axes.edgecolor"] = "#cbd5e1"
        plt.rcParams["axes.labelcolor"] = "#334155"
        plt.rcParams["xtick.color"] = "#475569"
        plt.rcParams["ytick.color"] = "#0f172a"

        n = stats["n"]
        counts = stats["label_counts"]
        ordered = sorted(LABELS, key=lambda label: (counts[label], label))
        values = [counts[label] for label in ordered]
        colors = [GROUP_COLORS[LABEL_GROUP[label]] for label in ordered]
        y_labels = [f"{label} — {LABEL_SHORT[label]}" for label in ordered]

        fig, ax = plt.subplots(figsize=(11.5, 7.8), dpi=200)
        bars = ax.barh(y_labels, values, color=colors, height=0.68, edgecolor="white", linewidth=0.8)

        max_value = max(values) if values else 0
        offset = max(0.15, max_value * 0.012)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_width() + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{value} ({_pct(value, n)})",
                va="center",
                ha="left",
                fontsize=8.5,
                color="#334155",
                fontweight="medium",
            )

        ax.set_xlim(0, max(1, max_value * 1.18))
        ax.set_xlabel("Количество упражнений", fontsize=10.5)
        ax.set_title(
            "Gold (dev + test): распределение 14 паттернов движения",
            fontsize=15,
            fontweight="bold",
            loc="left",
            pad=14,
            color="#0f172a",
        )
        ax.grid(axis="x", color="#e2e8f0", linestyle="--", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.tick_params(axis="x", length=3, labelsize=8.5)

        handles = [
            Patch(facecolor=GROUP_COLORS[group], label=GROUP_TITLES[group])
            for group in ("legs", "upper", "core", "other")
        ]
        ax.legend(
            handles=handles,
            loc="lower right",
            frameon=False,
            fontsize=8,
            title="Смысловой блок",
            title_fontsize=8.5,
        )

        fig.text(
            0.01,
            0.012,
            f"N = {n} полностью размеченных упражнений; multi-label, "
            "поэтому доли не суммируются в 100%.",
            fontsize=8,
            color="#64748b",
        )
        fig.tight_layout(rect=(0, 0.035, 1, 1))

        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        return True, str(path)
    except Exception as exc:  # noqa: BLE001 - график не должен ронять отчёт
        return False, f"ошибка построения ({exc.__class__.__name__}: {exc})"
    finally:
        try:
            plt.close("all")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Markdown-отчёт
# ---------------------------------------------------------------------------

def build_report(
    timestamp: str,
    data_dir: Path,
    groups: dict[str, list[RowAudit]],
    summaries: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]],
    findings: dict[str, dict[str, list[RowAudit]]],
    figure_status: str,
    report_path: Path,
    log_path: Path,
    max_detail: int,
) -> tuple[str, bool]:
    all_records = groups["gold"]
    gold_summary = summaries["gold"]
    gold_anomalies = sum(len(items) for items in findings["gold"].values())

    ready = (
        gold_summary["total"] > 0
        and gold_summary["incomplete"] == 0
        and len(gold_summary["zero_label"]) == 0
    )

    lines: list[str] = []

    def add(value: str = "") -> None:
        lines.append(value)

    add("# Stage 01 — Gold annotation statistics & audit")
    add()
    add(f"- **Сгенерировано:** `{timestamp}`")
    add(f"- **Каталог данных:** `{data_dir}`")
    add(
        "- **Источники:** `gold_dev.csv`, `gold_test.csv` "
        f"(Gold = {gold_summary['total']} строк)"
    )
    add(
        "- **Критерий полной разметки:** все 14 целевых колонок принимают "
        "строго `0` или `1`, сумма меток ≥ 1."
    )
    add(
        "- **Статус:** "
        + ("**ГОТОВО**" if ready else "**НЕ ГОТОВО**")
        + f" — полностью размечено {gold_summary['complete']} из "
        f"{gold_summary['total']} строк."
    )
    add(f"- **Найдено аномалий:** {gold_anomalies}")
    add(f"- **Строк с annotation_notes:** {gold_summary['notes']}")
    add()

    # ------------------------------------------------------------------
    add("## 1. Полнота и типы")
    add()
    add(
        "Проверялись все 14 целевых колонок. Пустые значения, `NaN` и любые "
        "значения кроме `0`/`1` считаются пропусками; такие строки исключаются "
        "из статистики и аудита аномалий."
    )
    add()
    add("### 1.1 Сводка")
    add()
    summary_rows = []
    for key, title in (("gold_dev", "gold_dev"), ("gold_test", "gold_test"), ("gold", "**Gold**")):
        summary = summaries[key]
        summary_rows.append(
            [
                title,
                summary["total"],
                summary["complete"],
                summary["incomplete"],
                summary["missing_cells"],
                len(summary["zero_label"]),
                summary["notes"],
            ]
        )
    add(
        _md_table(
            [
                "Выборка",
                "Строк",
                "Полностью размечено",
                "Неполных строк",
                "Пропущено ячеек",
                "Строк с 0 меток",
                "С annotation_notes",
            ],
            summary_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        )
    )

    missing_rows = [row for row in all_records if not row.complete]
    add("### 1.2 Пропуски и недопустимые значения")
    add()
    if not missing_rows:
        add("_Пропусков нет: все строки Gold имеют полную разметку 14 меток._")
    else:
        add(
            f"Обнаружено **{len(missing_rows)}** строк с пропусками "
            f"(суммарно **{gold_summary['missing_cells']}** ячеек). "
            "Для полностью пустых строк в колонке «Проблемные значения» указано «все 14»."
        )
        add()
        detail_rows = []
        for row in missing_rows[:max_detail]:
            if len(row.missing) == len(LABELS):
                issues = "все 14"
            else:
                issues_parts = []
                for label in row.missing:
                    raw = row.invalid[label]
                    issues_parts.append(f"`{label}`" + (f"={raw!r}" if raw else ""))
                issues = ", ".join(issues_parts)
            detail_rows.append(
                [
                    row.source,
                    f"`{row.row_idx}`",
                    row.title,
                    len(LABELS) - len(row.missing),
                    len(row.missing),
                    issues,
                ]
            )
        add(
            _md_table(
                ["Файл", "row_idx", "Title", "Заполнено", "Пропущено", "Проблемные значения"],
                detail_rows,
                ["---", "---", "---", "---:", "---:", "---"],
            )
        )
        if len(missing_rows) > max_detail:
            add(
                f"_Показаны первые {max_detail} строк из {len(missing_rows)}; "
                "увеличьте `--max-detail`, чтобы вывести больше._"
            )
    add()

    add("### 1.3 Строки с нулевой суммой меток")
    add()
    zero_rows = gold_summary["zero_label"]
    if not zero_rows:
        add("_Строк с суммой меток `0` среди полностью размеченных нет._")
    else:
        add(
            f"Найдено **{len(zero_rows)}** полностью размеченных строк, "
            "где не выбрана ни одна метка. Это нарушает правило «минимум одна метка»."
        )
        add()
        add(
            _md_table(
                ["Файл", "row_idx", "Title", "Type", "Equipment"],
                [
                    [row.source, f"`{row.row_idx}`", row.title, row.exercise_type, row.equipment]
                    for row in zero_rows[:max_detail]
                ],
                ["---", "---", "---", "---", "---"],
            )
        )
        if len(zero_rows) > max_detail:
            add(f"_Показаны первые {max_detail} строк из {len(zero_rows)}._")
    add()

    # ------------------------------------------------------------------
    add("## 2. Аудит аномалий")
    add()
    add(
        "Аудит выполнен только по полностью размеченным строкам. "
        "Предупреждения не меняют данные — спорные случаи нужно проверить вручную."
    )
    add()
    add("### 2.1 Сводка по правилам")
    add()
    anomaly_summary_rows = []
    for rule_id, description in ANOMALY_RULES:
        anomaly_summary_rows.append(
            [f"`{rule_id}`", description, len(findings["gold"][rule_id])]
        )
    add(
        _md_table(
            ["Правило", "Условие", "Найдено"],
            anomaly_summary_rows,
            ["---", "---", "---:"],
        )
    )

    add("### 2.2 Детали")
    add()
    if gold_anomalies == 0:
        add("_Аномалий по заданным правилам не найдено._")
        add()
    else:
        for rule_id, description in ANOMALY_RULES:
            items = findings["gold"][rule_id]
            if not items:
                continue
            add(f"#### `{rule_id}` — {description}")
            add()
            add(f"Найдено: **{len(items)}**.")
            add()
            detail_rows = []
            for row in items[:max_detail]:
                detail_rows.append(
                    [
                        row.source,
                        f"`{row.row_idx}`",
                        row.title,
                        row.exercise_type or "—",
                        row.equipment or "—",
                        _compound_text(row.is_compound),
                        _label_list_text(row),
                    ]
                )
            add(
                _md_table(
                    ["Файл", "row_idx", "Title", "Type", "Equipment", "Is_Compound", "Метки"],
                    detail_rows,
                    ["---", "---", "---", "---", "---", "---", "---"],
                )
            )
            if len(items) > max_detail:
                add(f"_Показаны первые {max_detail} строк из {len(items)}._")
            add()

    # ------------------------------------------------------------------
    add("## 3. Статистика для курсовой")
    add()
    add(
        "Все метрики рассчитаны по полностью размеченным строкам. "
        "Для Gold объединены `gold_dev` и `gold_test`."
    )
    add()

    add("### 3.1 Число меток на упражнение")
    add()
    stat_rows = [
        ["Всего строк", *[summaries[key]["total"] for key in ("gold_dev", "gold_test", "gold")]],
        ["Полностью размечено", *[stats[key]["n"] for key in ("gold_dev", "gold_test", "gold")]],
        ["Среднее", *[_fmt(stats[key]["mean"]) for key in ("gold_dev", "gold_test", "gold")]],
        ["Медиана", *[_fmt(stats[key]["median"]) for key in ("gold_dev", "gold_test", "gold")]],
        ["Минимум", *[_fmt(stats[key]["min"]) for key in ("gold_dev", "gold_test", "gold")]],
        ["Максимум", *[_fmt(stats[key]["max"]) for key in ("gold_dev", "gold_test", "gold")]],
    ]
    add(
        _md_table(
            ["Показатель", "gold_dev", "gold_test", "Gold"],
            stat_rows,
            ["---", "---:", "---:", "---:"],
        )
    )

    add("### 3.2 Распределение числа меток")
    add()
    distribution_rows = []
    for bucket in ("0", "1", "2", "3", "4+"):
        distribution_rows.append(
            [
                bucket,
                *[
                    f"{stats[key]['distribution'][bucket]} "
                    f"({_pct(stats[key]['distribution'][bucket], stats[key]['n'])})"
                    for key in ("gold_dev", "gold_test", "gold")
                ],
            ]
        )
    add(
        _md_table(
            ["Число меток", "gold_dev", "gold_test", "Gold"],
            distribution_rows,
            ["---", "---:", "---:", "---:"],
        )
    )
    add("_`4+` — четыре и более меток; `0` показан отдельно как нарушение полноты._")
    add()

    add("### 3.3 Частота и доля паттернов")
    add()
    add(
        "Доли считаются от числа полностью размеченных строк. "
        "Разметка multi-label, поэтому сумма долей по 14 меткам может превышать 100%."
    )
    add()
    for key, title in (("gold_dev", "gold_dev"), ("gold_test", "gold_test"), ("gold", "Gold")):
        stat = stats[key]
        add(
            f"#### {title} (N={stat['n']}; "
            f"has_desc=True: {stat['n_desc_true']}, "
            f"has_desc=False: {stat['n_desc_false']})"
        )
        add()
        frequency_rows = []
        for label in LABELS:
            count = stat["label_counts"][label]
            count_true = stat["label_counts_desc"][True][label]
            count_false = stat["label_counts_desc"][False][label]
            frequency_rows.append(
                [
                    f"`{label}` — {LABEL_RU[label]}",
                    count,
                    _pct(count, stat["n"]),
                    count_true,
                    _pct(count_true, stat["n_desc_true"]),
                    count_false,
                    _pct(count_false, stat["n_desc_false"]),
                ]
            )
        add(
            _md_table(
                [
                    "Метка",
                    "Всего",
                    "Доля",
                    "has_desc=True",
                    "Доля True",
                    "has_desc=False",
                    "Доля False",
                ],
                frequency_rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
            )
        )
        add()

    add("### 3.4 Топ-10 пар совместно встречающихся меток")
    add()
    for key, title in (("gold_dev", "gold_dev"), ("gold_test", "gold_test"), ("gold", "Gold")):
        stat = stats[key]
        add(f"#### {title}")
        add()
        if not stat["top_pairs"]:
            add("_Совместных пар не найдено: нет полностью размеченных строк с ≥2 метками._")
            add()
            continue
        pair_rows = []
        for rank, ((first, second), count) in enumerate(stat["top_pairs"], start=1):
            pair_rows.append(
                [
                    rank,
                    f"`{first}` + `{second}`",
                    count,
                    _pct(count, stat["n"]),
                ]
            )
        add(
            _md_table(
                ["#", "Пара меток", "Совместно", "Доля строк"],
                pair_rows,
                ["---:", "---", "---:", "---:"],
            )
        )
        add()

    # ------------------------------------------------------------------
    add("## 4. Заполненные annotation_notes")
    add()
    notes = [row for row in all_records if row.notes]
    dev_notes = sum(1 for row in notes if row.source == "gold_dev.csv")
    test_notes = sum(1 for row in notes if row.source == "gold_test.csv")
    add(
        f"Всего строк с заметками: **{len(notes)}** "
        f"(gold_dev: {dev_notes}, gold_test: {test_notes})."
    )
    add()
    if not notes:
        add("_Колонка `annotation_notes` пока пуста во всех строках Gold._")
        add()
    else:
        note_rows = [
            [
                row.source,
                f"`{row.row_idx}`",
                row.title,
                _label_list_text(row),
                row.notes,
            ]
            for row in sorted(notes, key=lambda item: (item.source, item.csv_index))
        ]
        add(
            _md_table(
                ["Файл", "row_idx", "Title", "Метки", "annotation_notes"],
                note_rows,
                ["---", "---", "---", "---", "---"],
            )
        )
        add()

    # ------------------------------------------------------------------
    add("## 5. Артефакты и воспроизводимость")
    add()
    add(f"- Подробный отчёт: `{report_path}`")
    add(f"- График: {figure_status}")
    add(f"- Журнал эксперимента: `{log_path}`")
    add("- Команда запуска: `python research/scripts/validate_gold.py`")
    add("- Строгий режим (ненулевой код возврата при неполной разметке): "
        "`python research/scripts/validate_gold.py --strict`")
    add()

    # ------------------------------------------------------------------
    add("## 6. Краткий вывод")
    add()
    if ready:
        add(
            "- Полнота: **OK** — все строки Gold размечены, нулевых сумм нет. "
            "Выборку можно использовать как эталон после просмотра аномалий."
        )
    else:
        add(
            f"- Полнота: **не OK** — не хватает разметки в "
            f"{gold_summary['incomplete']} строках; нулевых сумм: "
            f"{len(gold_summary['zero_label'])}. До завершения разметки "
            "статистику Gold нельзя считать финальной."
        )
    add(
        f"- Аномалии: **{gold_anomalies}** находок по 5 правилам; "
        "они требуют ручной проверки, но не блокируют формальную готовность."
    )
    top_labels = sorted(
        LABELS,
        key=lambda label: (-stats["gold"]["label_counts"][label], label),
    )[:3]
    if stats["gold"]["n"]:
        top_text = ", ".join(
            f"`{label}` ({stats['gold']['label_counts'][label]}, "
            f"{_pct(stats['gold']['label_counts'][label], stats['gold']['n'])})"
            for label in top_labels
        )
        add(f"- Топ-3 паттерна Gold: {top_text}.")
    else:
        add("- Топ-3 паттерна Gold: — (нет полностью размеченных строк).")
    add()

    return "\n".join(lines).rstrip() + "\n", ready


# ---------------------------------------------------------------------------
# Обновление EXPERIMENT_LOG.md
# ---------------------------------------------------------------------------

def _log_link(path: Path) -> str:
    display = _display_path(path)
    return f"[`{display}`]({display})"


def update_experiment_log(
    log_path: Path,
    timestamp: str,
    summaries: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]],
    anomaly_counts: dict[str, int],
    report_path: Path,
    figure_ok: bool,
    figure_path: Path,
    figure_message: str,
    ready: bool,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else "# EXPERIMENT LOG\n"

    gold = summaries["gold"]
    gold_stats = stats["gold"]
    top_labels = sorted(
        LABELS,
        key=lambda label: (-gold_stats["label_counts"][label], label),
    )[:5]
    top_text = ", ".join(
        f"`{label}` ({gold_stats['label_counts'][label]})" for label in top_labels
    )
    if not gold_stats["n"]:
        top_text = "—"

    if figure_ok:
        figure_text = _log_link(figure_path)
    elif figure_message.startswith("отключён"):
        figure_text = figure_message
    else:
        figure_text = f"не построен — {figure_message}"

    rows = []
    for key, title in (("gold_dev", "gold_dev"), ("gold_test", "gold_test"), ("gold", "**Gold**")):
        summary = summaries[key]
        rows.append(
            [
                title,
                summary["total"],
                summary["complete"],
                summary["missing_cells"],
                len(summary["zero_label"]),
                anomaly_counts[key],
                summary["notes"],
            ]
        )

    inner = "\n".join(
        [
            f"**Дата проверки:** `{timestamp}`",
            "",
            _md_table(
                [
                    "Выборка",
                    "Строк",
                    "Полностью размечено",
                    "Пропущено ячеек",
                    "Строк с 0 меток",
                    "Аномалий",
                    "Заметок",
                ],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
            ),
            f"- Среднее число меток Gold: **{_fmt(gold_stats['mean'])}**; "
            f"медиана: **{_fmt(gold_stats['median'])}**; "
            f"мин/макс: **{_fmt(gold_stats['min'])}–{_fmt(gold_stats['max'])}**.",
            f"- Топ-5 паттернов Gold: {top_text}.",
            f"- Статус: **{'ГОТОВО' if ready else 'НЕ ГОТОВО'}**.",
            f"- Подробный отчёт: {_log_link(report_path)}",
            f"- График: {figure_text}",
        ]
    ).strip()

    if LOG_START in text and LOG_END in text:
        pattern = re.compile(
            re.escape(LOG_START) + r".*?" + re.escape(LOG_END),
            flags=re.DOTALL,
        )
        text = pattern.sub(
            lambda _match: f"{LOG_START}\n\n{inner}\n\n{LOG_END}",
            text,
            count=1,
        )
    else:
        section = (
            "## Блок 1a. Этап 1 — валидация Gold-разметки\n\n"
            f"{LOG_START}\n\n{inner}\n\n{LOG_END}\n"
        )
        marker = "## Блок 2."
        index = text.find(marker)
        if index == -1:
            prefix = text.rstrip()
            if prefix.endswith("---"):
                prefix = prefix[:-3].rstrip()
            text = prefix + "\n\n---\n\n" + section
        else:
            prefix = text[:index].rstrip()
            if prefix.endswith("---"):
                prefix = prefix[:-3].rstrip()
            text = (
                prefix
                + "\n\n---\n\n"
                + section
                + "\n---\n\n"
                + text[index:]
            )

    log_path.write_text(text.rstrip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_console_summary(
    summaries: dict[str, dict[str, Any]],
    findings: dict[str, dict[str, list[RowAudit]]],
    groups: dict[str, list[RowAudit]],
    ready: bool,
    report_path: Path,
    figure_message: str,
    log_path: Path,
    log_updated: bool,
) -> None:
    print("=" * 74)
    print("Gold annotation validation")
    print("=" * 74)

    for key, title in (("gold_dev", "gold_dev"), ("gold_test", "gold_test"), ("gold", "Gold")):
        summary = summaries[key]
        print(
            f"{title:9s}: {summary['complete']}/{summary['total']} полностью размечено, "
            f"{summary['incomplete']} неполных, "
            f"{summary['missing_cells']} пропущенных ячеек, "
            f"{len(summary['zero_label'])} строк с 0 меток, "
            f"{summary['notes']} заметок"
        )

    missing = [row for row in groups["gold"] if not row.complete]
    if missing:
        print("\n[!] Пропуски в разметке (первые 10):")
        for row in missing[:10]:
            missing_text = (
                "все 14"
                if len(row.missing) == len(LABELS)
                else ", ".join(row.missing)
            )
            print(
                f"    {row.source} row_idx={row.row_idx} | {row.title} | "
                f"нет: {missing_text}"
            )
        if len(missing) > 10:
            print(f"    ... ещё {len(missing) - 10}")

    total_anomalies = 0
    print("\nАудит аномалий:")
    for rule_id, description in ANOMALY_RULES:
        items = findings["gold"][rule_id]
        total_anomalies += len(items)
        if not items:
            print(f"  [ok] {rule_id}: 0")
            continue
        print(f"  [!] {rule_id}: {len(items)} — {description}")
        for row in items[:5]:
            print(
                f"      {row.source} row_idx={row.row_idx} | {row.title} | "
                f"{', '.join(row.positive) or '0'}"
            )
        if len(items) > 5:
            print(f"      ... ещё {len(items) - 5}")

    print()
    print(f"Аномалий всего: {total_anomalies}")
    print(f"Статус: {'ГОТОВО' if ready else 'НЕ ГОТОВО'}")
    print(f"Отчёт: {report_path}")
    print(f"График: {figure_message}")
    if log_updated:
        print(f"Журнал: {log_path}")
    else:
        print("Журнал: не обновлялся")
    print("=" * 74)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Валидация и статистика Gold-разметки gold_dev/gold_test.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"Каталог с gold_dev.csv/gold_test.csv (по умолчанию {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT_PATH),
        help=f"Путь к Markdown-отчёту (по умолчанию {DEFAULT_REPORT_PATH})",
    )
    parser.add_argument(
        "--figure",
        default=str(DEFAULT_FIGURE_PATH),
        help=f"Путь к PNG-графику (по умолчанию {DEFAULT_FIGURE_PATH})",
    )
    parser.add_argument(
        "--log",
        default=str(DEFAULT_LOG_PATH),
        help=f"Путь к EXPERIMENT_LOG.md (по умолчанию {DEFAULT_LOG_PATH})",
    )
    parser.add_argument(
        "--no-figure",
        action="store_true",
        help="Не строить график",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Не обновлять EXPERIMENT_LOG.md",
    )
    parser.add_argument(
        "--max-detail",
        type=int,
        default=500,
        help="Максимум строк в детальных таблицах отчёта (по умолчанию 500)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Вернуть код 1, если разметка Gold неполная или есть строки с 0 меток",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args(argv)
    data_dir = Path(args.data_dir)
    report_path = Path(args.report)
    figure_path = Path(args.figure)
    log_path = Path(args.log)

    try:
        groups: dict[str, list[RowAudit]] = {}
        for key, filename in SOURCE_FILES:
            groups[key] = audit_file(data_dir / filename)
        groups["gold"] = groups["gold_dev"] + groups["gold_test"]
    except (FileNotFoundError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2

    summaries = {key: summarize(records) for key, records in groups.items()}
    stats = {key: compute_statistics(records) for key, records in groups.items()}
    findings = {key: find_anomalies(records) for key, records in groups.items()}
    anomaly_counts = {
        key: sum(len(items) for items in findings[key].values())
        for key in groups
    }

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if args.no_figure:
        figure_ok = False
        figure_message = "отключён (--no-figure)"
        figure_status = figure_message
    else:
        figure_ok, figure_message = build_figure(stats["gold"], figure_path)
        if figure_ok:
            figure_message = f"`{_display_path(figure_path)}`"
            figure_status = figure_message
        else:
            figure_status = f"не построен — {figure_message}"

    report, ready = build_report(
        timestamp=timestamp,
        data_dir=data_dir,
        groups=groups,
        summaries=summaries,
        stats=stats,
        findings=findings,
        figure_status=figure_status,
        report_path=report_path,
        log_path=log_path,
        max_detail=max(1, args.max_detail),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    log_updated = False
    if not args.no_log:
        update_experiment_log(
            log_path=log_path,
            timestamp=timestamp,
            summaries=summaries,
            stats=stats,
            anomaly_counts=anomaly_counts,
            report_path=report_path,
            figure_ok=figure_ok,
            figure_path=figure_path,
            figure_message=figure_message,
            ready=ready,
        )
        log_updated = True

    _print_console_summary(
        summaries=summaries,
        findings=findings,
        groups=groups,
        ready=ready,
        report_path=report_path,
        figure_message=figure_message,
        log_path=log_path,
        log_updated=log_updated,
    )

    if args.strict and not ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
