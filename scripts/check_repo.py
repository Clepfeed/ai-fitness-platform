"""Проверка целостности данных и документации репозитория.

Запуск из корня проекта:

    python scripts/check_repo.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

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

SPLITS = {
    "research/data/splits/gold_dev.csv": 150,
    "research/data/splits/gold_test.csv": 300,
    "research/data/splits/silver_labeled.csv": 2459,
    "research/data/processed/all_exercises_labeled.csv": 2909,
}

errors: list[str] = []
checks = 0


def check(condition: bool, message: str) -> None:
    global checks
    checks += 1
    if not condition:
        errors.append(message)


def check_split(path: Path, expected_rows: int) -> pd.DataFrame:
    check(path.exists(), f"Нет файла: {path.relative_to(ROOT)}")
    if not path.exists():
        return pd.DataFrame()

    frame = pd.read_csv(path)
    check(
        len(frame) == expected_rows,
        f"{path.relative_to(ROOT)}: ожидалось {expected_rows} строк, получено {len(frame)}",
    )
    missing = [label for label in LABELS if label not in frame.columns]
    check(not missing, f"{path.relative_to(ROOT)}: нет колонок меток {missing}")

    if not missing:
        label_values = frame[LABELS].apply(pd.to_numeric, errors="coerce").fillna(0)
        check(
            label_values.isin([0, 1]).all().all(),
            f"{path.relative_to(ROOT)}: метки должны быть 0/1",
        )
        check(
            (label_values.sum(axis=1) > 0).all(),
            f"{path.relative_to(ROOT)}: есть строки без меток",
        )
    return frame


def check_json_files() -> None:
    roots = [
        ROOT / "research" / "artifacts" / "models",
        ROOT / "research" / "artifacts" / "tables",
        ROOT / "research" / "reports",
    ]
    json_files = 0
    for base in roots:
        if not base.exists():
            continue
        for path in base.rglob("*.json"):
            json_files += 1
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Битый JSON: {path.relative_to(ROOT)} ({exc})")
    check(json_files > 0, "Не найдено ни одного JSON-артефакта")
    print(f"JSON: {json_files} файлов")


def check_docs_links() -> None:
    docs = [ROOT / "README.md", ROOT / "research" / "README.md"]
    docs.extend((ROOT / "docs").glob("*.md"))
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    checked = 0
    for path in docs:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            target = target.strip()
            if (
                not target
                or target.startswith(("http://", "https://", "mailto:", "#"))
                or target.startswith("{{")
            ):
                continue
            clean = target.split("#", 1)[0]
            if not clean:
                continue
            resolved = (path.parent / clean).resolve()
            checked += 1
            if not resolved.exists():
                errors.append(
                    f"Битая ссылка в {path.relative_to(ROOT)}: {target}"
                )
    print(f"Ссылки в документации: проверено {checked}")


def check_tracked_large_files(limit_mb: int = 50) -> None:
    limit = limit_mb * 1024 * 1024
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    files = [item for item in result.stdout.decode("utf-8").split("\0") if item]
    large = []
    for relative in files:
        path = ROOT / relative
        if path.exists() and path.stat().st_size > limit:
            large.append((relative, path.stat().st_size))
    check(not large, f"В git есть файлы больше {limit_mb} МБ: {large}")
    print(f"Проверено tracked-файлов: {len(files)}")


def main() -> int:
    for relative, expected in SPLITS.items():
        frame = check_split(ROOT / relative, expected)
        if relative.endswith("all_exercises_labeled.csv") and not frame.empty:
            check(
                set(frame["split"]) == {"silver_labeled", "gold_dev", "gold_test"},
                "all_exercises_labeled.csv: неожиданные значения split",
            )

    check_json_files()
    check_docs_links()
    check_tracked_large_files()

    if errors:
        print("\nОШИБКИ:")
        for error in errors:
            print(f"  - {error}")
        print(f"\nПроверок: {checks}, ошибок: {len(errors)}")
        return 1

    print(f"\nOK: {checks} проверок пройдено")
    return 0


if __name__ == "__main__":
    sys.exit(main())
