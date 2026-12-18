"""Этап 1: стратифицированное разбиение датасета упражнений.

Создаёт:
  research/data/splits/gold_dev.csv   (150 строк)
  research/data/splits/gold_test.csv  (300 строк)
  research/data/splits/silver_pool.csv (~2459 строк)
  research/reports/stage_01_data_split_report.md
  обновляет блок «Этап 1» в research/EXPERIMENT_LOG.md

Использует row_idx (0..N-1) как детерминированный идентификатор.
Стратификация реализована вручную (без sklearn.train_test_split), чтобы
редкие страты (Neck, Expert, Strongman) не вызывали ValueError.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42

LABELS = [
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

BASE_COLS = [
    "row_idx",
    "Title",
    "Desc",
    "has_desc",
    "Type",
    "BodyPart",
    "Equipment",
    "Level",
    "Is_Compound",
]

GOLD_TOTAL = 450
GOLD_PER_DESC = 225  # ровно 50/50
DEV_TOTAL = 150
DEV_PER_DESC = 75
TEST_TOTAL = 300
TEST_PER_DESC = 150


def find_dataset() -> Path:
    here = Path(__file__).resolve()
    project_root = here.parents[2]  # research/scripts -> project root
    candidates = [
        project_root / "backend" / "data" / "Dataset_features.csv",
        project_root / "data" / "Dataset_features.csv",
        Path.cwd() / "backend" / "data" / "Dataset_features.csv",
        Path.cwd() / "data" / "Dataset_features.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Dataset_features.csv не найден. Проверены: "
        + ", ".join(str(p) for p in candidates)
    )


def allocate(total: int, counts: dict, min_one: bool = True) -> dict:
    """Пропорциональное распределение total по группам с учётом ёмкости.

    Аналог наибольших остатков. Не падает на редких группах.
    """
    keys = list(counts)
    n = len(keys)
    if total <= 0 or n == 0:
        return {k: 0 for k in keys}

    alloc = {k: 0 for k in keys}
    remaining = total

    if min_one and total >= n:
        for k in keys:
            alloc[k] = 1
        remaining -= n

    if remaining > 0:
        weights = {k: counts[k] for k in keys}
        total_w = sum(weights.values())
        raw = {k: remaining * weights[k] / total_w for k in keys}
        for k in keys:
            alloc[k] += int(math.floor(raw[k]))

        left = total - sum(alloc.values())
        frac = sorted(
            keys,
            key=lambda k: (raw[k] - math.floor(raw[k]), weights[k]),
            reverse=True,
        )
        i = 0
        while left > 0 and frac:
            alloc[frac[i % len(frac)]] += 1
            left -= 1
            i += 1

    # Обрезаем по ёмкости и перераспределяем излишек.
    overflow = 0
    for k in keys:
        if alloc[k] > counts[k]:
            overflow += alloc[k] - counts[k]
            alloc[k] = counts[k]

    while overflow > 0:
        progressed = False
        for k in sorted(keys, key=lambda x: counts[x] - alloc[x], reverse=True):
            if overflow == 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                overflow -= 1
                progressed = True
        if not progressed:
            break

    return alloc


def stratified_sample(
    df: pd.DataFrame, total: int, strat_col: str, rng: np.random.Generator
) -> list[int]:
    """Возвращает индексы стратифицированной выборки размера total."""
    counts = df[strat_col].value_counts().to_dict()
    alloc = allocate(total, counts, min_one=True)

    chosen: list[int] = []
    for key, cnt in alloc.items():
        if cnt <= 0:
            continue
        group_idx = df.index[df[strat_col] == key].to_numpy()
        picked = rng.choice(group_idx, size=cnt, replace=False)
        chosen.extend(int(x) for x in picked)
    return chosen


def ensure_bodypart_coverage(
    df: pd.DataFrame, selected: set[int], rng: np.random.Generator
) -> set[int]:
    """Добавляет отсутствующие BodyPart, сохраняя баланс has_desc."""
    selected = set(selected)
    all_bodyparts = sorted(df["BodyPart"].dropna().unique())

    for bp in all_bodyparts:
        selected_df = df.loc[sorted(selected)]
        if (selected_df["BodyPart"] == bp).any():
            continue

        candidates = df[(df["BodyPart"] == bp) & (~df.index.isin(selected))]
        if candidates.empty:
            continue

        cand_row = int(candidates.sample(1, random_state=int(rng.integers(0, 2**31 - 1))).index[0])
        cand_desc = df.loc[cand_row, "has_desc"]

        selected_df = df.loc[sorted(selected)]
        bp_counts = selected_df["BodyPart"].value_counts()
        drop_pool = selected_df[
            (selected_df["has_desc"] == cand_desc)
            & (selected_df["BodyPart"].map(bp_counts) > 1)
        ]
        if drop_pool.empty:
            continue

        drop_row = int(drop_pool.sample(1, random_state=int(rng.integers(0, 2**31 - 1))).index[0])
        selected.remove(drop_row)
        selected.add(cand_row)

    return selected


def md_dist_table(
    overall: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    col: str,
    title: str,
) -> str:
    order = overall[col].value_counts().index.tolist()
    header = f"| {title} | Исходный | gold_dev | gold_test | silver_pool |"
    sep = "|---|---:|---:|---:|---:|"
    rows = [header, sep]
    for cat in order:
        label = str(cat)
        if isinstance(cat, (bool, np.bool_)):
            label = "True" if cat else "False"
        cells = [label]
        for frame in [overall, splits["gold_dev"], splits["gold_test"], splits["silver_pool"]]:
            cells.append(str(int((frame[col] == cat).sum())))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def build_report(
    dataset_path: Path,
    overall: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    coverage: dict[str, int],
    invariants: list[str],
) -> str:
    n = len(overall)
    lines = [
        "# Stage 01 — Data Split Report",
        "",
        f"- Датасет: `{dataset_path}`",
        f"- Всего строк: **{n}**",
        f"- `RANDOM_SEED = {RANDOM_SEED}`",
        f"- Gold: **{GOLD_TOTAL}** (dev {DEV_TOTAL} + test {TEST_TOTAL}), Silver: **{len(splits['silver_pool'])}**",
        "- Баланс `has_desc`: 50/50 в Gold, 50/50 в dev и test.",
        "",
        "## Размеры выборок",
        "",
        "| Выборка | Строк | Доля |",
        "|---|---:|---:|",
        f"| gold_dev | {len(splits['gold_dev'])} | {len(splits['gold_dev']) / n:.1%} |",
        f"| gold_test | {len(splits['gold_test'])} | {len(splits['gold_test']) / n:.1%} |",
        f"| silver_pool | {len(splits['silver_pool'])} | {len(splits['silver_pool']) / n:.1%} |",
        f"| **Итого** | **{n}** | **100%** |",
        "",
        "## Распределение `has_desc`",
        "",
        md_dist_table(overall, splits, "has_desc", "has_desc"),
        "",
        "## Распределение `Type`",
        "",
        md_dist_table(overall, splits, "Type", "Type"),
        "",
        "## Распределение `BodyPart`",
        "",
        md_dist_table(overall, splits, "BodyPart", "BodyPart"),
        "",
        f"Покрытие `BodyPart`: gold_dev — {coverage['gold_dev']}/17, "
        f"gold_test — {coverage['gold_test']}/17, "
        f"gold (объединение) — {coverage['gold']}/17, "
        f"silver_pool — {coverage['silver_pool']}/17.",
        "",
        "## Распределение `Is_Compound`",
        "",
        md_dist_table(overall, splits, "Is_Compound", "Is_Compound"),
        "",
        "## Распределение `Level`",
        "",
        md_dist_table(overall, splits, "Level", "Level"),
        "",
        "## Проверка инвариантов",
        "",
    ]
    for item in invariants:
        lines.append(f"- [x] {item}")

    lines += [
        "",
        "## Примечания",
        "",
        "- Редкие страты (`Neck`, `Expert`, `Strongman`) обрабатываются без "
        "`train_test_split(stratify=...)`: используется ручное пропорциональное "
        "распределение с минимальной квотой 1 и перераспределением излишка.",
        "- Для `gold_dev` и `gold_test` колонки 14 меток и `annotation_notes` "
        "оставлены пустыми строками для ручной разметки.",
        "- Файлы сохранены в `utf-8-sig` для корректного открытия в Excel.",
    ]
    return "\n".join(lines) + "\n"


def stage1_log_block(
    overall: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    coverage: dict[str, int],
) -> str:
    n = len(overall)
    lines = [
        "### Фактическое разбиение",
        "",
        "| Выборка | Строк | has_desc=True | has_desc=False |",
        "|---|---:|---:|---:|",
    ]
    for name in ["gold_dev", "gold_test", "silver_pool"]:
        d = splits[name]
        lines.append(
            f"| {name} | {len(d)} | {int(d['has_desc'].sum())} | "
            f"{int((~d['has_desc']).sum())} |"
        )
    lines.append(
        f"| **Итого** | **{n}** | **{int(overall['has_desc'].sum())}** | "
        f"**{int((~overall['has_desc']).sum())}** |"
    )
    lines += [
        "",
        "Покрытие `BodyPart`: "
        f"gold_dev — {coverage['gold_dev']}/17, "
        f"gold_test — {coverage['gold_test']}/17, "
        f"gold — {coverage['gold']}/17, "
        f"silver_pool — {coverage['silver_pool']}/17.",
        "",
        "Распределение `Type` по выборкам:",
        "",
        md_dist_table(overall, splits, "Type", "Type"),
        "",
        "Распределение `BodyPart` по выборкам:",
        "",
        md_dist_table(overall, splits, "BodyPart", "BodyPart"),
        "",
        "Распределение `Is_Compound` по выборкам:",
        "",
        md_dist_table(overall, splits, "Is_Compound", "Is_Compound"),
        "",
        "Инварианты (пересечения, сумма, пропуски `row_idx`) проверены: OK.",
    ]
    return "\n".join(lines)


def main() -> None:
    dataset_path = find_dataset()
    research_dir = Path(__file__).resolve().parents[1]
    splits_dir = research_dir / "data" / "splits"
    reports_dir = research_dir / "reports"
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.read_csv(dataset_path)
    original_cols = list(df.columns)
    df = df.reset_index(drop=True)
    df.insert(0, "row_idx", df.index.astype(int))
    df["has_desc"] = df["Desc"].fillna("").astype(str).str.strip().ne("")
    df["Desc"] = df["Desc"].fillna("").astype(str)

    n = len(df)

    # 1. Gold 450: по 225 на каждое значение has_desc, стратификация по Type.
    gold_selected: set[int] = set()
    for has_desc in [True, False]:
        subset = df[df["has_desc"] == has_desc]
        picked = stratified_sample(subset, GOLD_PER_DESC, "Type", rng)
        gold_selected.update(picked)

    # 2. Гарантируем покрытие всех BodyPart в Gold.
    gold_selected = ensure_bodypart_coverage(df, gold_selected, rng)
    assert len(gold_selected) == GOLD_TOTAL, len(gold_selected)

    gold = df.loc[sorted(gold_selected)].copy()

    # 3. dev/test внутри Gold: по 75/150 на каждое has_desc.
    dev_selected: set[int] = set()
    for has_desc in [True, False]:
        subset = gold[gold["has_desc"] == has_desc]
        dev_selected.update(stratified_sample(subset, DEV_PER_DESC, "Type", rng))

    dev = df.loc[sorted(dev_selected)].copy()
    test_selected = gold_selected - dev_selected
    test = df.loc[sorted(test_selected)].copy()
    silver = df.loc[~df.index.isin(gold_selected)].copy()

    # 4. Инварианты.
    dev_idx = set(dev.index)
    test_idx = set(test.index)
    silver_idx = set(silver.index)
    assert not (dev_idx & test_idx)
    assert not (dev_idx & silver_idx)
    assert not (test_idx & silver_idx)
    assert len(dev_idx) + len(test_idx) + len(silver_idx) == n
    assert (dev_idx | test_idx | silver_idx) == set(range(n))
    assert len(dev) == DEV_TOTAL
    assert len(test) == TEST_TOTAL
    assert int(dev["has_desc"].sum()) == DEV_PER_DESC
    assert int(test["has_desc"].sum()) == TEST_PER_DESC
    assert int(gold["has_desc"].sum()) == GOLD_PER_DESC
    assert not set(dev["Title"]) & set(test["Title"])
    assert not set(dev["Title"]) & set(silver["Title"])
    assert not set(test["Title"]) & set(silver["Title"])

    invariants = [
        f"Нет пересечений по `row_idx` между gold_dev, gold_test, silver_pool.",
        f"Сумма строк равна исходной: {n}.",
        f"Все `row_idx` 0..{n - 1} присутствуют без пропусков.",
        f"`has_desc` 50/50: gold — {int(gold['has_desc'].sum())}/{GOLD_TOTAL}, "
        f"dev — {int(dev['has_desc'].sum())}/{DEV_TOTAL}, "
        f"test — {int(test['has_desc'].sum())}/{TEST_TOTAL}.",
        "Нет пересечений по `Title` между выборками.",
    ]

    # 5. Сохранение CSV для разметки.
    def annotate(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[BASE_COLS].copy()
        for label in LABELS:
            out[label] = ""
        out["annotation_notes"] = ""
        return out

    dev_out = annotate(dev)
    test_out = annotate(test)

    silver_cols = ["row_idx", "Title", "Desc", "has_desc"] + [
        c for c in original_cols if c not in ("Title", "Desc")
    ]
    silver_out = silver[silver_cols].copy()

    dev_out.to_csv(splits_dir / "gold_dev.csv", index=False, encoding="utf-8-sig")
    test_out.to_csv(splits_dir / "gold_test.csv", index=False, encoding="utf-8-sig")
    silver_out.to_csv(splits_dir / "silver_pool.csv", index=False, encoding="utf-8-sig")

    # xlsx — только если openpyxl доступен (новые пакеты не ставим).
    try:
        dev_out.to_excel(splits_dir / "gold_dev.xlsx", index=False)
        test_out.to_excel(splits_dir / "gold_test.xlsx", index=False)
        xlsx_note = "Сохранены также `gold_dev.xlsx` и `gold_test.xlsx`."
    except ImportError:
        xlsx_note = "`openpyxl` недоступен — сохранены только CSV (`utf-8-sig`)."

    splits = {
        "gold_dev": dev,
        "gold_test": test,
        "silver_pool": silver,
    }
    coverage = {
        "gold_dev": dev["BodyPart"].nunique(),
        "gold_test": test["BodyPart"].nunique(),
        "gold": gold["BodyPart"].nunique(),
        "silver_pool": silver["BodyPart"].nunique(),
    }

    report = build_report(dataset_path, df, splits, coverage, invariants)
    report += f"\n{xlsx_note}\n"
    (reports_dir / "stage_01_data_split_report.md").write_text(report, encoding="utf-8")

    # 6. Обновляем блок Этапа 1 в журнале.
    log_path = research_dir / "EXPERIMENT_LOG.md"
    log_text = log_path.read_text(encoding="utf-8")
    block = stage1_log_block(df, splits, coverage)
    pattern = re.compile(r"(<!-- STAGE1:START -->)(.*?)(<!-- STAGE1:END -->)", re.DOTALL)
    log_text = pattern.sub(
        lambda m: f"{m.group(1)}\n{block}\n{m.group(3)}",
        log_text,
    )
    log_path.write_text(log_text, encoding="utf-8")

    print("Готово.")
    print(f"  gold_dev:    {len(dev)} (has_desc={int(dev['has_desc'].sum())})")
    print(f"  gold_test:   {len(test)} (has_desc={int(test['has_desc'].sum())})")
    print(f"  silver_pool: {len(silver)} (has_desc={int(silver['has_desc'].sum())})")
    print(f"  coverage BodyPart: {coverage}")
    print(f"  {xlsx_note}")


if __name__ == "__main__":
    main()
