#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Локальное приложение для ручной multi-label разметки gold_dev / gold_test.

Запуск (в этом проекте зависимости уже стоят в venv бэкенда):
    .\\backend\\venv\\Scripts\\python.exe research/tools/annotator_app.py
    python research/tools/annotator_app.py          # если venv активирован
    python research/tools/annotator_app.py --port 8010 --no-browser

Зависимости: fastapi, uvicorn, pandas (всё остальное — стандартная библиотека).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Пути и константы
# ---------------------------------------------------------------------------

TOOL_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = TOOL_DIR.parent
PROJECT_DIR = RESEARCH_DIR.parent
DATA_DIR = RESEARCH_DIR / "data" / "splits"
CACHE_DIR = RESEARCH_DIR / "data" / "caches"
BACKUP_DIR = CACHE_DIR / "backups"
HINTS_DIR = CACHE_DIR

FILES: dict[str, Path] = {
    "gold_dev": DATA_DIR / "gold_dev.csv",
    "gold_test": DATA_DIR / "gold_test.csv",
}

BATCH_SIZES = (10, 15, 20)
DEFAULT_BATCH_SIZE = 15

LABEL_IDS = [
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

HOTKEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "q", "w", "e", "r"]

LABELS: list[dict[str, Any]] = [
    {
        "id": "knee_dominant",
        "ru": "Коленно-доминантное",
        "short_ru": "Колено",
        "group": "legs",
        "short": "Присед, жим ногами, разгибание ног — акцент на колене.",
        "definition": "Движение, в котором основная нагрузка приходится на активное сгибание/разгибание коленного сустава под нагрузкой.",
        "include": [
            "Приседания: back / front / goblet / box / zercher squat",
            "Жим ногами (leg press), гакк-присед (hack squat)",
            "Разгибания ног (leg extension) — строго knee_dominant + local_isolation",
            "Overhead squat — knee_dominant + core_anti_movement (vertical_push только при активном жиме)",
            "Зашагивания (step-up) — вместе с lunge_unilateral",
        ],
        "exclude": [
            "Становая и румынская тяга — hip_dominant",
            "Выпады и сплит-приседы — lunge_unilateral вместе с knee_dominant",
            "Швунг (push-press) — вспомогательный подсед не считается",
        ],
        "examples": ["Barbell Squat", "Leg Press", "Leg Extension", "Goblet Squat"],
    },
    {
        "id": "hip_dominant",
        "ru": "Тазово-доминантное",
        "short_ru": "Таз",
        "group": "legs",
        "short": "Становая, RDL, hip thrust, leg curl, swing — разгибание бедра.",
        "definition": "Движение с доминирующим разгибанием бедра в тазобедренном суставе при относительно стабильном колене.",
        "include": [
            "Становая тяга (классическая, сумо), румынская тяга",
            "Ягодичный мост, hip thrust, frog pump, ягодичные кики — строго hip_dominant",
            "Сгибания ног (leg curl) — строго hip_dominant + local_isolation",
            "Махи гирей (kettlebell swing) — строго hip_dominant + explosive_plyometric",
            "Гиперэкстензии с акцентом на ягодицы / бицепс бедра",
        ],
        "exclude": [
            "Приседания — knee_dominant",
            "Выпады — lunge_unilateral вместе с knee_dominant / hip_dominant",
            "Отведения и приведения бедра — local_isolation",
        ],
        "examples": ["Deadlift", "Romanian Deadlift", "Hip Thrust", "Leg Curl", "Kettlebell Swing"],
    },
    {
        "id": "lunge_unilateral",
        "ru": "Выпад / односторонняя опора",
        "short_ru": "Выпад",
        "group": "legs",
        "short": "Выпады, сплит-присед, зашагивания, single-leg — асимметрия ног.",
        "definition": "Движение, где вес тела переносится на одну ногу или ноги работают асимметрично (шаг, выпад, сплит).",
        "include": [
            "Выпады вперёд / назад / боковые, болгарские выпады",
            "Сплит-приседы, зашагивания",
            "Пистолетик, single-leg squat, single-leg deadlift",
            "Односторонние жимы ногами",
        ],
        "exclude": [
            "Обычные двусторонние приседания — knee_dominant",
            "Односторонние упражнения рук/корпуса — это не про опору ног",
        ],
        "examples": ["Walking Lunge", "Bulgarian Split Squat", "Step-Up", "Pistol Squat"],
        "note": "Почти всегда сочетается с knee_dominant и/или hip_dominant.",
    },
    {
        "id": "horizontal_push",
        "ru": "Горизонтальный жим",
        "short_ru": "Жим",
        "group": "upper",
        "short": "Жим лёжа, отжимания, сведения — горизонтальный жим.",
        "definition": "Отталкивание / приведение рук в горизонтальной плоскости перед корпусом.",
        "include": [
            "Жим лёжа, жим гантелей лёжа, board press, floor press",
            "Отжимания, брусья с наклоном корпуса",
            "Сведения рук на грудь (dumbbell fly, cable crossover, pec deck) — строго horizontal_push",
            "Жим в тренажёре «грудь» (chest press)",
        ],
        "exclude": [
            "Жимы над головой — vertical_push",
            "Разгибания на трицепс — local_isolation",
            "Разведения в наклоне на заднюю дельту (reverse fly) — local_isolation",
        ],
        "examples": ["Barbell Bench Press", "Push-Up", "Dumbbell Fly", "Board Bench Press"],
    },
    {
        "id": "vertical_push",
        "ru": "Вертикальный жим",
        "short_ru": "Жим↑",
        "group": "upper",
        "short": "Жим над головой, push-press, handstand push-up.",
        "definition": "Жим над головой / отталкивание вверх.",
        "include": [
            "Жим стоя / сидя (overhead press, military press)",
            "Push-press, push-jerk, thruster (+ knee_dominant за счёт приседа)",
            "Жим гантелей над головой, Arnold press",
            "Отжимания в стойке на руках (handstand push-up)",
        ],
        "exclude": [
            "Жим лёжа — horizontal_push",
            "Подъёмы рук в стороны — local_isolation",
            "Швунг / рывок — vertical_push + explosive_plyometric",
        ],
        "examples": ["Overhead Press", "Push-Press", "Thruster", "Handstand Push-Up"],
    },
    {
        "id": "horizontal_pull",
        "ru": "Горизонтальная тяга",
        "short_ru": "Тяга",
        "group": "upper",
        "short": "Тяга в наклоне, seated row, face pull — тяга к корпусу.",
        "definition": "Притягивание рук / груза к корпусу в горизонтальной плоскости.",
        "include": [
            "Тяга штанги в наклоне, тяга гантели в наклоне одной рукой",
            "Тяга к поясу (seated row), T-bar row, inverted row",
            "Face pull — строго horizontal_pull",
        ],
        "exclude": [
            "Подтягивания и тяга верхнего блока — vertical_pull",
            "Разведения в наклоне на заднюю дельту (reverse fly) — строго local_isolation",
            "Сгибания рук на бицепс — local_isolation",
        ],
        "examples": ["Bent-Over Row", "One-Arm Dumbbell Row", "Seated Cable Row", "Face Pull"],
    },
    {
        "id": "vertical_pull",
        "ru": "Вертикальная тяга",
        "short_ru": "Тяга↑",
        "group": "upper",
        "short": "Подтягивания, тяга верхнего блока, пуловер.",
        "definition": "Притягивание корпуса к перекладине или перекладины / рукояти сверху вниз.",
        "include": [
            "Подтягивания (pull-up, chin-up)",
            "Тяга верхнего блока (lat pulldown)",
            "Пуловеры (pullover) с акцентом на широчайшие",
        ],
        "exclude": [
            "Горизонтальные тяги — horizontal_pull",
            "Шраги (shrug) — строго local_isolation",
            "Сгибания рук — local_isolation",
        ],
        "examples": ["Pull-Up", "Chin-Up", "Lat Pulldown", "Dumbbell Pullover"],
    },
    {
        "id": "core_flexion_ext",
        "ru": "Сгибание / разгибание корпуса",
        "short_ru": "Кор",
        "group": "core",
        "short": "Скручивания, sit-up, подъёмы ног, back extension.",
        "definition": "Динамическая работа мышц корпуса, изменяющая угол между тазом и грудной клеткой / разгибающая позвоночник.",
        "include": [
            "Скручивания (crunch), sit-up, обратные скручивания",
            "Подъёмы ног лёжа и в висе (hanging leg raise, knee raise)",
            "Динамические боковые наклоны",
            "Гиперэкстензии (back extension) с выраженным сгибанием/разгибанием спины",
        ],
        "exclude": [
            "Планки и статические удержания — core_anti_movement",
            "Ролик для пресса (ab wheel rollout) — core_anti_movement",
            "Русские скручивания и вращения — rotation_spiral",
        ],
        "examples": ["Crunch", "Sit-Up", "Hanging Leg Raise", "Back Extension"],
    },
    {
        "id": "core_anti_movement",
        "ru": "Стабилизация кора / изометрия",
        "short_ru": "Анти",
        "group": "core",
        "short": "Планка, Pallof press, hollow hold — антидвижение / изометрия.",
        "definition": "Корпус сопротивляется движению (сгибанию, разгибанию, ротации, боковому наклону) или удерживает положение.",
        "include": [
            "Планка, боковая планка, hollow hold",
            "Pallof press (антиротация)",
            "Удержания в переносах (farmer's walk, suitcase carry) — вместе с carry_locomotion",
            "Стабилизация при удержании веса над головой (overhead squat, turkish get-up)",
            "Ролик для пресса (ab wheel rollout) — строго core_anti_movement",
        ],
        "exclude": [
            "Динамические скручивания и подъёмы ног — core_flexion_ext",
            "Динамические вращения — rotation_spiral",
        ],
        "examples": ["Plank", "Side Plank", "Pallof Press", "Hollow Body Hold"],
    },
    {
        "id": "rotation_spiral",
        "ru": "Вращение / ротация",
        "short_ru": "Ротац.",
        "group": "core",
        "short": "Russian twist, woodchopper, rotational throw — ротация.",
        "definition": "Движение с активной ротацией корпуса или конечностей вокруг вертикальной / продольной оси.",
        "include": [
            "Русские скручивания (Russian twist) — строго rotation_spiral",
            "Дровосек (woodchopper), cable rotation",
            "Скручивания с поворотом (bicycle crunch, oblique crunch) — core_flexion_ext + rotation_spiral",
            "Слэмы и броски медбола с поворотом, диагональные удары кувалдой",
        ],
        "exclude": [
            "Чистые сгибания / разгибания — core_flexion_ext",
            "Антиротация (Pallof press) — core_anti_movement",
            "Статические скрученные растяжки — mobility_stretch",
        ],
        "examples": ["Russian Twist", "Woodchopper", "Rotational Slam"],
    },
    {
        "id": "carry_locomotion",
        "ru": "Перенос груза / локомоция",
        "short_ru": "Кэрри",
        "group": "other",
        "short": "Farmer's walk, sled push / drag, бег, переноски.",
        "definition": "Перемещение тела в пространстве с грузом или без, где главная задача — идти / бежать / толкать / тянуть.",
        "include": [
            "Прогулка фермера (farmer's walk), suitcase carry, waiter carry (+ core_anti_movement)",
            "Толкание саней (sled push), тяга саней (sled drag)",
            "Бег, ходьба, спринт, ползания (bear crawl)",
            "Проходки выпадами (walking lunge) — вместе с lunge_unilateral + knee_dominant при акценте на перемещении",
        ],
        "exclude": [
            "Статические удержания — core_anti_movement",
            "Махи и броски на месте — explosive_plyometric / rotation_spiral",
        ],
        "examples": ["Farmer's Walk", "Sled Push", "Sled Drag", "Sprint"],
    },
    {
        "id": "explosive_plyometric",
        "ru": "Взрывное / плиометрика",
        "short_ru": "Взрыв",
        "group": "other",
        "short": "Прыжки, рывок, clean & jerk, слэмы — мощность.",
        "definition": "Движение с максимальной скоростью / ускорением, прыжком, броском или ударом.",
        "include": [
            "Прыжки (box jump, broad jump, jump squat)",
            "Рывок (snatch), толчок (clean & jerk), швунг (jerk), push-press",
            "Слэмы (medicine ball slam), броски мяча",
            "Удары молотом / саней с максимальным усилием",
            "Спринтерские ускорения",
        ],
        "exclude": [
            "Медленные силовые движения без взрывного компонента",
            "Обычные приседания и жимы",
        ],
        "examples": ["Box Jump", "Snatch", "Clean & Jerk", "Medicine Ball Slam"],
        "note": "Дополнительная метка к механическому паттерну: jump squat = knee_dominant + explosive_plyometric.",
    },
    {
        "id": "mobility_stretch",
        "ru": "Растяжка / мобильность",
        "short_ru": "Моб.",
        "group": "other",
        "short": "Стретчинг, мобилизация, МФР, йога — амплитуда.",
        "definition": "Упражнение, цель которого — увеличить амплитуду, подвижность или расслабить ткани, а не развить силу / мощность.",
        "include": [
            "Статический стретчинг (наклоны к ногам, растяжка грудных, квадрицепсов)",
            "Мобилизация суставов (shoulder dislocates, hip circles, cat-cow)",
            "МФР с роллом / мячом (foam roll)",
            "Динамические комплексы мобильности (world's greatest stretch)",
            "Toe Touchers — только если в Desc описан наклон на растяжку, а не скручивания",
        ],
        "exclude": [
            "Силовые движения с полной амплитудой (dumbbell pullover, romanian deadlift)",
            "Скручивания на пресс, ошибочно помеченные Type=Stretching — core_flexion_ext",
        ],
        "examples": ["Hamstring Stretch", "Foam Roll IT Band", "Shoulder Dislocate", "World's Greatest Stretch"],
        "note": "Для статических растяжек и МФР — строго только mobility_stretch.",
    },
    {
        "id": "local_isolation",
        "ru": "Локальная изоляция",
        "short_ru": "Изол.",
        "group": "other",
        "short": "Бицепс, трицепс, икры, дельты, hip abduction — один сустав.",
        "definition": "Изолированная работа одной мелкой группы мышц через один сустав.",
        "include": [
            "Сгибания рук на бицепс (barbell / dumbbell / incline / preacher curl)",
            "Разгибания на трицепс (pushdown, kickback, extension)",
            "Упражнения на предплечья / запястья",
            "Подъёмы на носки (calf raise)",
            "Упражнения на шею",
            "Отведения / приведения бедра (hip abduction / adduction) — строго local_isolation",
            "Шраги (shrug) — строго local_isolation",
            "Изолированные подъёмы / разведения на дельты (lateral raise, front raise, reverse fly)",
        ],
        "exclude": [
            "Грудные сведения (dumbbell fly, cable crossover) — horizontal_push",
            "Ягодичный мост / frog pump — hip_dominant",
            "Многосуставные жимы и тяги",
        ],
        "examples": ["Incline Dumbbell Curl", "Triceps Pushdown", "Calf Raise", "Lateral Raise", "Shrug"],
    },
]

for _label, _hotkey in zip(LABELS, HOTKEYS):
    _label["hotkey"] = _hotkey

LABEL_BY_ID = {label["id"]: label for label in LABELS}

GROUPS: list[dict[str, Any]] = [
    {
        "id": "legs",
        "title": "Ноги и таз",
        "subtitle": "Нижняя кинематическая цепь",
        "label_ids": ["knee_dominant", "hip_dominant", "lunge_unilateral"],
    },
    {
        "id": "upper",
        "title": "Верх: жимы и тяги",
        "subtitle": "Плечевой пояс",
        "label_ids": ["horizontal_push", "vertical_push", "horizontal_pull", "vertical_pull"],
    },
    {
        "id": "core",
        "title": "Кор и вращение",
        "subtitle": "Стабилизация и ротация",
        "label_ids": ["core_flexion_ext", "core_anti_movement", "rotation_spiral"],
    },
    {
        "id": "other",
        "title": "Прочие паттерны",
        "subtitle": "Локомоция, мощность, мобильность, изоляция",
        "label_ids": ["carry_locomotion", "explosive_plyometric", "mobility_stretch", "local_isolation"],
    },
]

GENERAL_RULES: list[dict[str, str]] = [
    {"title": "Минимум одна метка", "text": "Нельзя оставить упражнение без меток. Если движение не подходит ни под одну специфичную метку, используйте local_isolation (односуставные) или core_anti_movement (статические удержания)."},
    {"title": "Максимум 4 метки", "text": "Больше 4 — признак того, что вы описываете мышцы, а не паттерн движения. Выбирайте доминирующие паттерны."},
    {"title": "Движение, а не мышца", "text": "Метка описывает механику (что делает тело), а не целевую мышцу из BodyPart."},
    {"title": "Порядок анализа", "text": "Title → Desc (если есть) → Type, BodyPart, Equipment, Is_Compound. Если Desc пуст, опирайтесь на название и метаданные, а сомнения фиксируйте в annotation_notes."},
    {"title": "Не додумывайте", "text": "Если название допускает разные трактовки, выбирайте наиболее вероятную по метаданным и пишите комментарий."},
    {"title": "Не добавляйте метку «на всякий случай»", "text": "Лучше одна точная метка, чем три приблизительных."},
    {"title": "Растяжки и мобильность важнее всего", "text": "Если упражнение — стретчинг или мобилизация, ставьте mobility_stretch, даже если по форме это «выпад» или «жим»."},
    {"title": "Взрывной характер — дополнительная метка", "text": "Если движение выполняется с максимальным ускорением / прыжком / рывком, добавьте explosive_plyometric к основной механической метке."},
    {"title": "Односторонность ног — дополнительная метка", "text": "Если нагрузка на одну ногу или ноги в разножке, добавьте lunge_unilateral к knee_dominant / hip_dominant."},
    {"title": "Изоляция вместо составного паттерна", "text": "Односуставное движение мелкой группы (бицепс, трицепс, предплечье, икры, шея, отведение / приведение бедра) получает local_isolation, а не horizontal_push / horizontal_pull."},
]

EDGE_CASES: list[dict[str, str]] = [
    {"title": "Push-press", "text": "vertical_push + explosive_plyometric. knee_dominant не ставить: присед — вспомогательная фаза."},
    {"title": "Single-leg depth squat", "text": "knee_dominant + lunge_unilateral."},
    {"title": "Sledgehammer swing", "text": "При диагональном ударе с разворотом корпуса — rotation_spiral + explosive_plyometric. При строго вертикальном ударе без ротации — hip_dominant + explosive_plyometric."},
    {"title": "Dumbbell farmer's walk", "text": "carry_locomotion + core_anti_movement. local_isolation не ставить: хват — сопутствующая нагрузка."},
    {"title": "Sled push", "text": "carry_locomotion; при спринтерском толкании в описании/названии добавить explosive_plyometric."},
    {"title": "Toe Touchers", "text": "Проверьте Desc и BodyPart. Если описаны скручивания на пресс — строго core_flexion_ext и noise: Type=Stretching в notes. Если наклон стоя на растяжку задней поверхности бедра — строго mobility_stretch."},
    {"title": "FYR2 Banded Frog Pump", "text": "Строго hip_dominant, без local_isolation."},
    {"title": "Board bench press", "text": "Строго horizontal_push."},
    {"title": "Incline Dumbbell Curl", "text": "Строго local_isolation, не horizontal_pull."},
    {"title": "Thruster", "text": "knee_dominant + vertical_push; explosive_plyometric — только при явном указании на взрывной темп."},
    {"title": "Turkish Get-Up", "text": "core_anti_movement + lunge_unilateral + vertical_push."},
    {"title": "Kettlebell Swing", "text": "Строго hip_dominant + explosive_plyometric."},
]

REQUIRED_COLUMNS = ["row_idx", *LABEL_IDS, "annotation_notes"]

assert set(LABEL_BY_ID) == set(LABEL_IDS)
assert sum(len(group["label_ids"]) for group in GROUPS) == len(LABEL_IDS)


# ---------------------------------------------------------------------------
# Работа с CSV, резервные копии, атомарная запись
# ---------------------------------------------------------------------------

_lock = threading.RLock()
_write_counts: dict[str, int] = {key: 0 for key in FILES}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def _unique_backup_path(stem: str, suffix: str, tag: str = "") -> Path:
    base = BACKUP_DIR / f"{stem}_{_timestamp()}{tag}{suffix}"
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = BACKUP_DIR / f"{base.stem}_{counter}{base.suffix}"
        counter += 1
    return candidate


def ensure_startup_backups() -> None:
    """Создаёт .bak рядом с CSV (если нет) и таймстампную копию в caches/backups."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for key, path in FILES.items():
        if not path.exists():
            print(f"[backup] пропуск: файл не найден — {path}")
            continue
        bak = path.with_name(path.name + ".bak")
        if not bak.exists():
            shutil.copy2(path, bak)
            print(f"[backup] создан {bak}")
        dest = _unique_backup_path(path.stem, path.suffix, "_startup")
        shutil.copy2(path, dest)
        print(f"[backup] создан {dest}")


def _backup_before_write(key: str) -> None:
    path = FILES[key]
    if not path.exists():
        return
    _write_counts[key] += 1
    count = _write_counts[key]
    bak = path.with_name(path.name + ".bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    if count == 1 or count % 25 == 0:
        dest = _unique_backup_path(path.stem, path.suffix, f"_auto{count:03d}")
        shutil.copy2(path, dest)
        print(f"[backup] {dest}")


def _get_path(key: str) -> Path:
    try:
        return FILES[key]
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Неизвестный файл: {key}") from exc


def _load_df(key: str) -> pd.DataFrame:
    path = _get_path(key)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Файл не найден: {path}")
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 - показываем пользователю причину
        raise HTTPException(status_code=500, detail=f"Не удалось прочитать {path.name}: {exc}") from exc
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"В {path.name} отсутствуют обязательные столбцы: {', '.join(missing)}",
        )
    return df


def _atomic_write(df: pd.DataFrame, key: str) -> None:
    path = _get_path(key)
    _backup_before_write(key)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last_error = exc
                if attempt == 5:
                    raise
                time.sleep(0.15)
        if last_error is not None:
            raise last_error
    except PermissionError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Не удалось перезаписать {path.name}. Закройте файл в Excel и повторите.",
        ) from exc
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _norm_label(value: Any) -> str:
    text = str(value).strip()
    if text in {"1", "1.0", "1.00", "true", "True"}:
        return "1"
    if text in {"0", "0.0", "0.00", "false", "False"}:
        return "0"
    return ""


# ---------------------------------------------------------------------------
# Двухэтапный режим: has_desc, батчи и кэш подсказок LLM
# ---------------------------------------------------------------------------

BATCH_SYSTEM_INSTRUCTION = (
    "Ты — фитнес-тренер и специалист по биомеханике. Я присылаю список упражнений на английском "
    "из базы (название + метаданные: Type, BodyPart, Equipment, Compound/Isolation). Объясни кратко "
    "на русском, ЧТО ЭТО ЗА ДВИЖЕНИЕ физически. Для КАЖДОГО упражнения строго в формате "
    "`[row_idx] Название`: 1) Техника (2–3 предложения): исходное положение, движение в суставах, "
    "плоскость, есть ли прыжок/удержание/перенос; 2) Сверка с базой: совпадает ли техника с BodyPart "
    "и Equipment (если в базе явная ошибка — напиши \"⚠️ возможный шум в метаданных\"); "
    "3) Уверенность: Высокая или Низкая (лучше проверь видео) — не выдумывай технику для редких/"
    "брендовых названий вроде FYR2, при наличии поиска сначала проверь в сети. Отвечай сжато, без вступлений."
)

ROW_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:[-*+]\s+)?(?:\*\*|__)?\s*(?:\d+[.)]\s*)?"
    r"\[\s*(?:row_idx\s*=\s*)?(\d+)\s*\]\s*(?:\*\*|__)?\s*(.*)$",
    re.IGNORECASE,
)


def _row_idx_key(value: Any) -> str:
    text = str(value).strip()
    match = re.fullmatch(r"(\d+)(?:\.0+)?", text)
    return str(int(match.group(1))) if match else text


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "1.0", "true", "yes", "y", "да"}


def _row_has_desc(df: pd.DataFrame, index: int) -> bool:
    if "has_desc" in df.columns:
        return _truthy(df.at[index, "has_desc"])
    return str(df.at[index, "Desc"]).strip() != ""


def _row_is_labeled(df: pd.DataFrame, index: int) -> bool:
    return all(_norm_label(df.at[index, label_id]) in {"0", "1"} for label_id in LABEL_IDS)


def _hints_path(key: str) -> Path:
    _get_path(key)
    return HINTS_DIR / f"llm_hints_{key}.json"


def _load_hints(key: str) -> dict[str, dict[str, Any]]:
    """Читает кэш подсказок LLM. Кэш никогда не влияет на CSV и has_desc."""
    path = _hints_path(key)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # noqa: BLE001 - кэш не должен ломать приложение
        print(f"[hints] не удалось прочитать {path}: {exc}")
        return {}
    raw = data.get("hints", data) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return {}
    hints: dict[str, dict[str, Any]] = {}
    for row_idx, value in raw.items():
        entry = dict(value) if isinstance(value, dict) else {}
        text = str(entry.get("text", value) or "").strip()
        if not text:
            continue
        entry["text"] = text
        hints[_row_idx_key(row_idx)] = entry
    return hints


def _write_hints(key: str, hints: dict[str, dict[str, Any]]) -> None:
    """Атомарно пишет отдельный JSON-кэш; gold_*.csv не трогается."""
    HINTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _hints_path(key)
    payload = {
        "file": key,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "hints": hints,
    }
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _translations_path(key: str) -> Path:
    _get_path(key)
    return HINTS_DIR / f"desc_translations_{key}.json"


def _load_desc_translations(key: str) -> dict[str, str]:
    """Читает переводы Desc из отдельного кэша; CSV не изменяется."""
    path = _translations_path(key)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # noqa: BLE001 - кэш не должен ломать приложение
        print(f"[translations] не удалось прочитать {path}: {exc}")
        return {}
    raw = data.get("translations", data) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        return {}
    translations: dict[str, str] = {}
    for row_idx, value in raw.items():
        if isinstance(value, dict):
            value = value.get("text", "")
        text = str(value or "").strip()
        if text:
            translations[_row_idx_key(row_idx)] = text
    return translations


def _sorted_no_desc_indices(df: pd.DataFrame) -> list[int]:
    """Все строки с has_desc == False, детерминированно по row_idx."""
    indices = [index for index in range(len(df)) if not _row_has_desc(df, index)]

    def sort_key(index: int) -> tuple[Any, ...]:
        raw = str(df.at[index, "row_idx"]).strip()
        if re.fullmatch(r"\d+(?:\.0+)?", raw):
            return (0, int(float(raw)), index)
        return (1, raw, index)

    indices.sort(key=sort_key)
    return indices


def _batch_definitions(df: pd.DataFrame, size: int) -> list[dict[str, Any]]:
    ordered = _sorted_no_desc_indices(df)
    batches: list[dict[str, Any]] = []
    for start in range(0, len(ordered), size):
        rows = ordered[start : start + size]
        labeled = sum(1 for index in rows if _row_is_labeled(df, index))
        batches.append(
            {
                "index": len(batches) + 1,
                "rows": rows,
                "row_count": len(rows),
                "labeled_count": labeled,
                "unlabeled_count": len(rows) - labeled,
            }
        )
    return batches


def _validate_batch_size(size: int) -> int:
    if size not in BATCH_SIZES:
        allowed = ", ".join(str(value) for value in BATCH_SIZES)
        raise HTTPException(status_code=400, detail=f"Размер батча должен быть одним из: {allowed}")
    return size


def _cell_text(df: pd.DataFrame, index: int, column: str) -> str:
    if column not in df.columns:
        return "—"
    text = str(df.at[index, column]).strip()
    return text if text and text.lower() != "nan" else "—"


def _compound_label(df: pd.DataFrame, index: int) -> str:
    raw = _cell_text(df, index, "Is_Compound")
    normalized = raw.strip().lower()
    if normalized in {"1", "1.0", "true", "yes"}:
        return "Compound"
    if normalized in {"0", "0.0", "false", "no"}:
        return "Isolation"
    return raw


def _build_batch_prompt(df: pd.DataFrame, indices: list[int]) -> str:
    """Промпт-справочник. Намеренно не содержит названий/описаний 14 меток."""
    lines = [BATCH_SYSTEM_INSTRUCTION, "", "Список упражнений:", ""]
    if not indices:
        lines.append("(в батче не осталось неразмеченных упражнений)")
        return "\n".join(lines)
    for number, index in enumerate(indices, 1):
        row_idx = _cell_text(df, index, "row_idx")
        title = _cell_text(df, index, "Title")
        exercise_type = _cell_text(df, index, "Type")
        body_part = _cell_text(df, index, "BodyPart")
        equipment = _cell_text(df, index, "Equipment")
        compound = _compound_label(df, index)
        lines.append(
            f"{number}. [{row_idx}] {title} | Type: {exercise_type} | BodyPart: {body_part} "
            f"| Equipment: {equipment} | {compound}"
        )
    return "\n".join(lines)


def _parse_llm_hints(text: str, valid_row_idxs: set[str]) -> dict[str, str]:
    """Разбирает ответ LLM на блоки по row_idx: [123], [row_idx=123], **[123]**, 1. [123]."""
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    matches: list[tuple[int, str, str]] = []
    for line_no, line in enumerate(lines):
        match = ROW_HEADER_RE.match(line)
        if not match:
            continue
        key = _row_idx_key(match.group(1))
        if key in valid_row_idxs:
            inline = re.sub(r"\s*(?:\*\*|__)\s*$", "", match.group(2))
            matches.append((line_no, key, inline))

    parsed: dict[str, str] = {}
    for position, (line_no, key, inline) in enumerate(matches):
        end = matches[position + 1][0] if position + 1 < len(matches) else len(lines)
        block_lines = [inline.strip(), *(line.rstrip() for line in lines[line_no + 1 : end])]
        block = "\n".join(block_lines).strip()
        block = re.sub(r"\n\s*-{3,}\s*$", "", block).strip()
        if not block:
            continue
        parsed[key] = f"{parsed[key]}\n\n{block}" if key in parsed else block
    return parsed


def _batch_row_payload(df: pd.DataFrame, index: int, hints: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row_idx = str(df.at[index, "row_idx"]).strip()
    return {
        "csv_index": int(index),
        "row_idx": row_idx,
        "Title": str(df.at[index, "Title"]),
        "Type": _cell_text(df, index, "Type"),
        "BodyPart": _cell_text(df, index, "BodyPart"),
        "Equipment": _cell_text(df, index, "Equipment"),
        "Is_Compound": _cell_text(df, index, "Is_Compound"),
        "labeled": _row_is_labeled(df, index),
        "has_hint": _row_idx_key(row_idx) in hints,
    }


def _row_payload(
    df: pd.DataFrame,
    index: int,
    hints: dict[str, dict[str, Any]] | None = None,
    translations: dict[str, str] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {str(column): str(df.at[index, column]) for column in df.columns}
    labels = {label_id: _norm_label(df.at[index, label_id]) for label_id in LABEL_IDS}
    record["labels"] = labels
    record["labeled"] = all(value in {"0", "1"} for value in labels.values())
    record["label_count"] = sum(1 for value in labels.values() if value == "1")
    record["csv_index"] = int(index)
    record["annotation_notes"] = str(df.at[index, "annotation_notes"])
    has_desc = _row_has_desc(df, index)
    record["has_desc"] = has_desc
    row_key = _row_idx_key(df.at[index, "row_idx"])
    hint_entry = (hints or {}).get(row_key)
    record["hint"] = str(hint_entry.get("text", "")) if isinstance(hint_entry, dict) else ""
    record["desc_translation"] = (translations or {}).get(row_key, "") if has_desc else ""
    return record


def _compute_stats(df: pd.DataFrame) -> dict[str, Any]:
    total = len(df)
    label_counts = {label_id: 0 for label_id in LABEL_IDS}
    labeled = 0
    multi_label = 0
    empty_desc = 0
    with_notes = 0
    no_desc_unlabeled = 0
    with_desc_unlabeled = 0

    for index in range(total):
        values = {label_id: _norm_label(df.at[index, label_id]) for label_id in LABEL_IDS}
        is_labeled = all(value in {"0", "1"} for value in values.values())
        if is_labeled:
            labeled += 1
        positives = sum(1 for value in values.values() if value == "1")
        if positives > 1:
            multi_label += 1
        if str(df.at[index, "Desc"]).strip() == "":
            empty_desc += 1
        if str(df.at[index, "annotation_notes"]).strip() != "":
            with_notes += 1
        if not is_labeled:
            if _row_has_desc(df, index):
                with_desc_unlabeled += 1
            else:
                no_desc_unlabeled += 1
        for label_id, value in values.items():
            if value == "1":
                label_counts[label_id] += 1

    return {
        "total": total,
        "labeled": labeled,
        "unlabeled": total - labeled,
        "multi_label": multi_label,
        "empty_desc": empty_desc,
        "with_notes": with_notes,
        "label_counts": label_counts,
        "filter_counts": {
            "all": total,
            "unlabeled": total - labeled,
            "empty_desc": empty_desc,
            "with_notes": with_notes,
            "multi_label": multi_label,
            "no_desc_unlabeled": no_desc_unlabeled,
            "with_desc_unlabeled": with_desc_unlabeled,
        },
    }


def _validate_row(df: pd.DataFrame, csv_index: int, row_idx: str | None) -> None:
    if csv_index < 0 or csv_index >= len(df):
        raise HTTPException(status_code=400, detail=f"csv_index вне диапазона: {csv_index}")
    if row_idx is not None and str(df.at[csv_index, "row_idx"]) != str(row_idx):
        raise HTTPException(
            status_code=409,
            detail="Файл изменился извне: row_idx не совпадает. Обновите страницу.",
        )


# ---------------------------------------------------------------------------
# Pydantic-модели API
# ---------------------------------------------------------------------------

class SavePayload(BaseModel):
    file: str
    csv_index: int = Field(ge=0)
    row_idx: str | None = None
    labels: list[str] = Field(default_factory=list)
    notes: str | None = None


class ResetPayload(BaseModel):
    file: str
    csv_index: int = Field(ge=0)
    row_idx: str | None = None
    notes: str | None = None


class NotesPayload(BaseModel):
    file: str
    csv_index: int = Field(ge=0)
    row_idx: str | None = None
    notes: str = ""


class HintsPayload(BaseModel):
    file: str
    batch: int = Field(ge=1)
    size: int = DEFAULT_BATCH_SIZE
    text: str = ""


# ---------------------------------------------------------------------------
# HTML-шаблон (встраивается в один файл)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gold Annotation — multi-label разметка</title>
<style>
:root {
  --bg: #f4f7fb;
  --panel: rgba(255, 255, 255, .94);
  --ink: #0f172a;
  --muted: #64748b;
  --soft: #94a3b8;
  --line: #e2e8f0;
  --line-strong: #cbd5e1;
  --accent: #2563eb;
  --accent-2: #7c3aed;
  --accent-soft: #eff6ff;
  --ok: #047857;
  --warn: #b45309;
  --danger: #b91c1c;
  --radius: 16px;
  --shadow: 0 10px 30px rgba(15, 23, 42, .07);
  --shadow-soft: 0 4px 14px rgba(15, 23, 42, .06);
  --mono: Consolas, "SFMono-Regular", "Cascadia Mono", Menlo, monospace;
}

* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  color: var(--ink);
  background:
    radial-gradient(1100px 560px at 6% -12%, #dbeafe 0%, transparent 58%),
    radial-gradient(900px 500px at 102% -4%, #f3e8ff 0%, transparent 55%),
    var(--bg);
  font-family: "Segoe UI", "Inter", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
button, input, textarea { font: inherit; }
button { color: inherit; }
button:focus-visible, input:focus-visible, textarea:focus-visible, a:focus-visible {
  outline: 3px solid rgba(37, 99, 235, .28);
  outline-offset: 2px;
}
.hidden { display: none !important; }

.app {
  height: 100vh;
  display: grid;
  grid-template-rows: auto auto auto minmax(0, 1fr) auto;
}

/* ---------- Top bar ---------- */
.topbar {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 13px 22px;
  background: rgba(255, 255, 255, .88);
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(14px);
  z-index: 30;
}
.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  min-width: 238px;
}
.logo {
  width: 42px;
  height: 42px;
  border-radius: 13px;
  display: grid;
  place-items: center;
  color: #fff;
  font-weight: 800;
  font-size: 14px;
  letter-spacing: -.04em;
  background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
  box-shadow: 0 8px 18px rgba(37, 99, 235, .26);
  flex: 0 0 auto;
}
.brand h1 { margin: 0; font-size: 15px; letter-spacing: -.015em; }
.brand p { margin: 2px 0 0; font-size: 11px; color: var(--muted); }

.file-switch {
  display: flex;
  gap: 3px;
  padding: 4px;
  background: #eef2f7;
  border: 1px solid var(--line);
  border-radius: 12px;
  flex: 0 0 auto;
}
.file-tab {
  border: 0;
  background: transparent;
  color: var(--muted);
  padding: 8px 12px;
  border-radius: 9px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
  white-space: nowrap;
  transition: background .15s, color .15s, box-shadow .15s;
}
.file-tab:hover { color: var(--ink); background: rgba(255, 255, 255, .55); }
.file-tab.active {
  color: var(--ink);
  background: #fff;
  box-shadow: 0 1px 5px rgba(15, 23, 42, .13);
}

.progress-wrap { flex: 1 1 260px; min-width: 210px; }
.progress-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 6px;
}
.progress-head strong { color: var(--ink); font-variant-numeric: tabular-nums; }
.progress-pct { font-weight: 800; color: var(--accent); font-variant-numeric: tabular-nums; }
.progress-bar {
  height: 9px;
  border-radius: 999px;
  background: #e2e8f0;
  overflow: hidden;
}
.progress-fill {
  height: 100%;
  width: 0;
  border-radius: 999px;
  background: linear-gradient(90deg, #2563eb, #7c3aed);
  transition: width .25s ease;
}
.header-actions { display: flex; gap: 8px; flex: 0 0 auto; }

/* ---------- Buttons ---------- */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  border: 1px solid var(--line);
  background: #fff;
  color: var(--ink);
  border-radius: 10px;
  padding: 9px 13px;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
  transition: transform .12s ease, background .15s, border-color .15s, box-shadow .15s;
  white-space: nowrap;
}
.btn:hover { background: #f8fafc; border-color: var(--line-strong); transform: translateY(-1px); }
.btn:active { transform: translateY(0); }
.btn:disabled { opacity: .45; cursor: not-allowed; transform: none; }
.btn-primary {
  color: #fff;
  border-color: transparent;
  background: linear-gradient(135deg, #2563eb, #4f46e5);
  box-shadow: 0 7px 18px rgba(37, 99, 235, .25);
}
.btn-primary:hover { background: linear-gradient(135deg, #1d4ed8, #4338ca); border-color: transparent; }
.btn-danger { color: var(--danger); border-color: #fecaca; background: #fff; }
.btn-danger:hover { background: #fef2f2; border-color: #fca5a5; }
.btn-ghost { background: rgba(255, 255, 255, .72); }
.btn-sm { padding: 6px 10px; font-size: 11.5px; border-radius: 8px; }

.kbd {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 19px;
  padding: 1px 5px;
  border: 1px solid #e2e8f0;
  border-bottom-width: 2px;
  border-radius: 5px;
  background: #f1f5f9;
  color: #475569;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 700;
  line-height: 1.4;
}
.btn-primary .kbd {
  color: #fff;
  background: rgba(255, 255, 255, .16);
  border-color: rgba(255, 255, 255, .35);
}

/* ---------- Filter bar ---------- */
.filterbar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 22px;
  background: rgba(255, 255, 255, .62);
  border-bottom: 1px solid var(--line);
  flex-wrap: wrap;
}
.filter-group { display: flex; gap: 5px; flex-wrap: wrap; }
.filter {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted);
  padding: 7px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  cursor: pointer;
  transition: background .15s, color .15s;
}
.filter:hover { color: var(--ink); background: #eef2f7; }
.filter.active { color: #fff; background: #0f172a; }
.filter .count {
  padding: 1px 6px;
  border-radius: 999px;
  background: #e2e8f0;
  color: var(--muted);
  font-size: 10px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.filter.active .count { background: rgba(255, 255, 255, .2); color: #fff; }
.search-wrap { position: relative; flex: 1 1 240px; max-width: 400px; margin-left: auto; }
.search-wrap input {
  width: 100%;
  padding: 9px 12px 9px 34px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #fff;
  color: var(--ink);
  font-size: 13px;
  outline: none;
  transition: border-color .15s, box-shadow .15s;
}
.search-wrap input::placeholder { color: var(--soft); }
.search-wrap input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, .12); }
.search-icon {
  position: absolute;
  left: 11px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--soft);
  font-size: 14px;
  pointer-events: none;
}
.position {
  font-size: 12px;
  color: var(--muted);
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.position strong { color: var(--ink); }
.position .outside { color: var(--warn); font-weight: 700; }

/* ---------- Stats strip ---------- */
.stats-strip {
  display: grid;
  grid-template-columns: repeat(14, minmax(0, 1fr));
  gap: 6px;
  padding: 8px 22px;
  background: rgba(255, 255, 255, .48);
  border-bottom: 1px solid var(--line);
  overflow-x: auto;
  scrollbar-width: thin;
}
.stat-item {
  min-width: 0;
  padding: 5px 5px;
  border: 1px solid rgba(226, 232, 240, .9);
  border-radius: 8px;
  background: rgba(255, 255, 255, .74);
}
.stat-top { display: flex; align-items: center; gap: 4px; font-size: 9.5px; color: var(--muted); }
.stat-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--group-color, #2563eb); flex: 0 0 auto; }
.stat-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.stat-count { margin-left: auto; color: var(--ink); font-weight: 800; font-variant-numeric: tabular-nums; }
.stat-bar { height: 3px; margin-top: 4px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
.stat-bar i { display: block; height: 100%; border-radius: 999px; background: var(--group-color, #2563eb); }

/* ---------- Workspace ---------- */
.workspace {
  position: relative;
  display: grid;
  grid-template-columns: minmax(0, 1.03fr) minmax(0, 1fr);
  gap: 14px;
  padding: 14px 22px 12px;
  min-height: 0;
}
.panel {
  min-height: 0;
  overflow: auto;
  border: 1px solid var(--line);
  border-radius: var(--radius);
  background: var(--panel);
  box-shadow: var(--shadow);
  scrollbar-width: thin;
  scrollbar-color: #cbd5e1 transparent;
}
.panel::-webkit-scrollbar { width: 9px; }
.panel::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 99px; border: 2px solid transparent; background-clip: content-box; }
.exercise-panel { padding: 20px 22px; display: flex; flex-direction: column; }
.labels-panel { padding: 16px 18px 14px; display: flex; flex-direction: column; }

.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 10px;
}
.eyebrow {
  color: var(--muted);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .12em;
  text-transform: uppercase;
}
.row-chip {
  padding: 3px 8px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: #f8fafc;
  color: var(--muted);
  font-family: var(--mono);
  font-size: 11px;
  white-space: nowrap;
}
.exercise-title {
  margin: 0 0 12px;
  font-size: 26px;
  line-height: 1.18;
  letter-spacing: -.025em;
  overflow-wrap: anywhere;
}
.badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 18px; }
.badge {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  padding: 5px 9px;
  border: 1px solid transparent;
  border-radius: 8px;
  font-size: 11px;
  font-weight: 700;
}
.badge-key {
  color: inherit;
  font-size: 8.5px;
  font-weight: 800;
  letter-spacing: .08em;
  text-transform: uppercase;
  opacity: .62;
}
.badge-type { color: #1d4ed8; background: #eff6ff; border-color: #dbeafe; }
.badge-body { color: #0f766e; background: #f0fdfa; border-color: #ccfbf1; }
.badge-equip { color: #6d28d9; background: #f5f3ff; border-color: #ede9fe; }
.badge-level { color: #a16207; background: #fefce8; border-color: #fef08a; }
.badge-compound { color: #047857; background: #ecfdf5; border-color: #a7f3d0; }
.badge-isolation { color: #c2410c; background: #fff7ed; border-color: #fed7aa; }
.badge-neutral { color: #475569; background: #f8fafc; border-color: var(--line); }

.desc-block { margin-bottom: 18px; }
.section-label {
  margin-bottom: 7px;
  color: var(--muted);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .1em;
  text-transform: uppercase;
}
.desc-text {
  margin: 0;
  color: #334155;
  font-size: 14px;
  line-height: 1.65;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.empty-desc {
  padding: 14px;
  border: 1px solid #fde68a;
  border-radius: 12px;
  background: #fffbeb;
}
.empty-desc-head {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
  color: #92400e;
  font-size: 13px;
  font-weight: 800;
}
.empty-desc p { margin: 0 0 10px; color: #92400e; font-size: 12px; line-height: 1.45; }
.search-links { display: flex; flex-wrap: wrap; gap: 8px; }
.search-link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 10px;
  border: 1px solid #fcd34d;
  border-radius: 9px;
  background: #fff;
  color: #92400e;
  font-size: 12px;
  font-weight: 700;
  text-decoration: none;
  transition: background .15s, transform .12s, box-shadow .15s;
}
.search-link:hover { background: #fef3c7; transform: translateY(-1px); box-shadow: var(--shadow-soft); }
.link-ico {
  display: inline-grid;
  place-items: center;
  width: 17px;
  height: 17px;
  border-radius: 5px;
  background: #f59e0b;
  color: #fff;
  font-size: 10px;
  font-weight: 800;
}
.search-link.youtube .link-ico { background: #dc2626; }
.search-link.images .link-ico { background: #2563eb; }

.notes-block { margin-top: auto; }
.notes-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 6px; }
.notes-head .section-label { margin: 0; }
.notes-tools { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
.notes-tools span { color: var(--soft); font-size: 10px; }
.conf-chip {
  padding: 2px 7px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: #f8fafc;
  color: var(--muted);
  font-family: var(--mono);
  font-size: 9.5px;
  font-weight: 700;
  cursor: pointer;
}
.conf-chip:hover { color: var(--ink); border-color: var(--line-strong); background: #fff; }
#notes {
  width: 100%;
  min-height: 92px;
  resize: vertical;
  padding: 11px 12px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: #fbfdff;
  color: var(--ink);
  font-size: 13px;
  line-height: 1.5;
  outline: none;
  transition: border-color .15s, box-shadow .15s;
}
#notes::placeholder { color: var(--soft); }
#notes:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, .1); }
.notes-status { min-height: 16px; margin-top: 5px; color: var(--muted); font-size: 10.5px; text-align: right; }
.notes-status.saved { color: var(--ok); }
.notes-status.dirty { color: var(--warn); }
.notes-status.error { color: var(--danger); }

/* ---------- Empty state ---------- */
.empty-state {
  position: absolute;
  inset: 14px 22px 12px;
  z-index: 8;
  display: grid;
  place-items: center;
  padding: 30px;
  border: 1px dashed var(--line-strong);
  border-radius: var(--radius);
  background: rgba(255, 255, 255, .93);
  text-align: center;
  backdrop-filter: blur(6px);
}
.empty-state h2 { margin: 0 0 7px; font-size: 22px; letter-spacing: -.02em; }
.empty-state p { margin: 0 auto 14px; max-width: 520px; color: var(--muted); font-size: 13px; line-height: 1.5; }
.empty-emoji { font-size: 34px; margin-bottom: 8px; }
/* ---------- Label panel ---------- */
.label-counter { margin-top: 2px; color: var(--muted); font-size: 12px; }
.label-counter strong { color: var(--ink); font-size: 15px; font-variant-numeric: tabular-nums; }
.max-hint { color: var(--soft); }
.max-hint.warn { color: var(--warn); font-weight: 700; }
.dirty-flag { display: none; margin-left: 7px; color: var(--warn); font-size: 10.5px; font-weight: 700; }
.dirty-flag.visible { display: inline; }

.label-group { margin-bottom: 14px; }
.label-group:last-child { margin-bottom: 0; }
.group-head {
  display: flex;
  align-items: center;
  gap: 7px;
  margin: 0 0 7px;
  color: var(--muted);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .1em;
  text-transform: uppercase;
}
.group-head .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--group-color); flex: 0 0 auto; }
.group-head .sub {
  margin-left: auto;
  color: var(--soft);
  font-size: 10px;
  font-weight: 500;
  letter-spacing: 0;
  text-transform: none;
}
.label-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }
.label-card {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-height: 84px;
  padding: 9px 10px 8px;
  border: 1px solid var(--line);
  border-radius: 11px;
  background: #fff;
  text-align: left;
  cursor: pointer;
  transition: border-color .15s, background .15s, transform .12s, box-shadow .15s;
}
.label-card:hover {
  border-color: var(--group-color);
  transform: translateY(-1px);
  box-shadow: 0 5px 14px rgba(15, 23, 42, .08);
}
.label-card.selected {
  border-color: var(--group-color);
  background: var(--group-soft);
  box-shadow: inset 0 0 0 1px var(--group-color);
}
.label-card.selected:hover { box-shadow: inset 0 0 0 1px var(--group-color), 0 5px 14px rgba(15, 23, 42, .08); }
.label-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.label-card.selected .kbd { color: var(--group-color); border-color: var(--group-color); background: #fff; }
.check {
  display: grid;
  place-items: center;
  width: 15px;
  height: 15px;
  border: 1px solid var(--line-strong);
  border-radius: 50%;
  background: #fff;
  color: transparent;
  font-size: 9px;
  line-height: 1;
}
.label-card.selected .check { color: #fff; background: var(--group-color); border-color: var(--group-color); }
.label-name { color: var(--ink); font-size: 12px; font-weight: 800; line-height: 1.25; }
.label-id { color: var(--muted); font-family: var(--mono); font-size: 9.5px; overflow-wrap: anywhere; }
.label-hint { margin-top: 2px; color: #64748b; font-size: 10.5px; line-height: 1.35; }
.label-card.selected .label-hint { color: #475569; }

.group-legs { --group-color: #059669; --group-soft: #ecfdf5; }
.group-upper { --group-color: #2563eb; --group-soft: #eff6ff; }
.group-core { --group-color: #7c3aed; --group-soft: #f5f3ff; }
.group-other { --group-color: #d97706; --group-soft: #fffbeb; }

/* ---------- Action bar ---------- */
.actionbar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 11px 22px;
  border-top: 1px solid var(--line);
  background: rgba(255, 255, 255, .92);
  backdrop-filter: blur(14px);
  z-index: 30;
}
.nav-actions, .main-actions { display: flex; align-items: center; gap: 8px; }
.main-actions { margin-left: auto; }
.hotkeys-hint {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
  color: var(--muted);
  font-size: 10.5px;
}
.hotkeys-hint .hint-item { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
.hotkeys-hint .kbd { font-size: 9px; min-width: 17px; padding: 0 4px; }

/* ---------- Modal ---------- */
.modal-root {
  position: fixed;
  inset: 0;
  z-index: 100;
  display: grid;
  place-items: center;
  padding: 20px;
  background: rgba(15, 23, 42, .46);
  backdrop-filter: blur(4px);
}
.modal {
  display: flex;
  flex-direction: column;
  width: min(940px, 100%);
  max-height: min(88vh, 940px);
  overflow: hidden;
  border-radius: 18px;
  background: #fff;
  box-shadow: 0 30px 80px rgba(15, 23, 42, .32);
  animation: modal-pop .17s ease;
}
.modal.confirm { width: min(500px, 100%); }
@keyframes modal-pop {
  from { opacity: 0; transform: translateY(8px) scale(.985); }
  to { opacity: 1; transform: translateY(0) scale(1); }
}
.modal-head {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 15px 20px;
  border-bottom: 1px solid var(--line);
}
.modal-head h2 { margin: 0; font-size: 17px; letter-spacing: -.015em; }
.modal-close {
  margin-left: auto;
  width: 32px;
  height: 32px;
  border: 1px solid var(--line);
  border-radius: 9px;
  background: #fff;
  color: var(--muted);
  font-size: 17px;
  cursor: pointer;
}
.modal-close:hover { color: var(--ink); background: #f8fafc; }
.modal-body { overflow: auto; padding: 18px 20px 24px; }
.modal-body h3 { margin: 0 0 10px; font-size: 14px; }
.modal-body h3 + .muted { margin-top: -4px; }
.muted { color: var(--muted); font-size: 12px; line-height: 1.5; }
.confirm-body { padding: 20px; }
.confirm-body p { margin: 0; color: #334155; font-size: 13px; line-height: 1.6; white-space: pre-wrap; }
.confirm-actions { display: flex; justify-content: flex-end; gap: 8px; padding: 14px 20px 18px; }

.cheat-rules {
  margin-bottom: 18px;
  padding: 14px 16px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: #f8fafc;
}
.cheat-rules ul { margin: 8px 0 0; padding-left: 18px; }
.cheat-rules li { margin: 4px 0; color: #334155; font-size: 12px; line-height: 1.5; }
.cheat-rules li strong { color: var(--ink); }
.cheat-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.cheat-card {
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--group-color);
  border-radius: 11px;
  background: #fff;
}
.cheat-card h4 { display: flex; align-items: baseline; gap: 7px; margin: 0 0 5px; font-size: 13px; }
.cheat-card .id { color: var(--muted); font-family: var(--mono); font-size: 10px; font-weight: 500; }
.cheat-card .def { margin: 0 0 7px; color: #334155; font-size: 11.5px; line-height: 1.45; }
.cheat-card .mini-label { margin: 6px 0 2px; color: var(--muted); font-size: 9px; font-weight: 800; letter-spacing: .09em; text-transform: uppercase; }
.cheat-card ul { margin: 0; padding-left: 15px; }
.cheat-card li { margin: 2px 0; color: #475569; font-size: 10.5px; line-height: 1.4; }
.cheat-card .examples { color: #334155; font-size: 10.5px; line-height: 1.45; }
.cheat-card .note { margin-top: 6px; color: var(--warn); font-size: 10.5px; line-height: 1.4; }
.edge-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
.edge-item { padding: 10px 12px; border: 1px solid var(--line); border-radius: 10px; background: #fbfdff; }
.edge-item strong { display: block; margin-bottom: 3px; font-size: 11.5px; }
.edge-item span { color: #475569; font-size: 10.5px; line-height: 1.45; }

/* ---------- Toast ---------- */
.toast {
  position: fixed;
  left: 50%;
  bottom: 86px;
  z-index: 200;
  max-width: min(90vw, 560px);
  padding: 10px 15px;
  border-radius: 10px;
  background: #0f172a;
  color: #fff;
  font-size: 12px;
  font-weight: 600;
  text-align: center;
  opacity: 0;
  pointer-events: none;
  transform: translateX(-50%) translateY(10px);
  transition: opacity .18s ease, transform .18s ease;
  box-shadow: 0 12px 30px rgba(15, 23, 42, .28);
}
.toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }
.toast.error { background: #b91c1c; }
.toast.success { background: #047857; }
.toast.info { background: #1d4ed8; }

/* ---------- Batch phase / LLM hints ---------- */
.batch-filter {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 5px 4px 11px;
  border: 1px solid #c7d2fe;
  border-radius: 999px;
  background: #eef2ff;
  color: #3730a3;
  font-size: 12px;
  font-weight: 800;
  white-space: nowrap;
}
#batchBtn {
  border-color: #c7d2fe;
  background: #eef2ff;
  color: #3730a3;
  box-shadow: 0 4px 12px rgba(99, 102, 241, .14);
}
#batchBtn:hover { border-color: #a5b4fc; background: #e0e7ff; color: #312e81; }
.batch-chip-close {
  display: grid;
  place-items: center;
  width: 20px;
  height: 20px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: #c7d2fe;
  color: #3730a3;
  font-size: 14px;
  line-height: 1;
  cursor: pointer;
}
.batch-chip-close:hover { background: #a5b4fc; color: #1e1b4b; }

.hint-block {
  margin-top: 10px;
  padding: 12px 14px;
  border: 1px solid #bfdbfe;
  border-left: 3px solid #3b82f6;
  border-radius: 11px;
  background: #f8fbff;
}
.hint-block-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
  margin-bottom: 6px;
  color: #1d4ed8;
  font-size: 11.5px;
  font-weight: 800;
}
.hint-source {
  color: #64748b;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.hint-text {
  margin: 0;
  color: #334155;
  font-size: 12.5px;
  line-height: 1.58;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.translation-block {
  margin-top: 10px;
  padding: 12px 14px;
  border: 1px solid #c7d2fe;
  border-left: 3px solid #6366f1;
  border-radius: 11px;
  background: #f8faff;
}
.translation-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
  margin-bottom: 6px;
  color: #4338ca;
  font-size: 11.5px;
  font-weight: 800;
}
.translation-source {
  color: #64748b;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.translation-text {
  margin: 0;
  color: #334155;
  font-size: 13px;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.modal.batch-modal { width: min(1020px, 100%); }
.batch-body { padding-bottom: 18px; }
.batch-intro { margin: 0 0 14px; }
.batch-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
  margin-bottom: 12px;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: #f8fafc;
}
.batch-field {
  display: flex;
  align-items: center;
  gap: 7px;
  color: var(--muted);
  font-size: 10.5px;
  font-weight: 800;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.batch-field select {
  padding: 6px 9px;
  border: 1px solid var(--line-strong);
  border-radius: 8px;
  background: #fff;
  color: var(--ink);
  font-size: 12px;
  font-weight: 700;
}
.batch-check {
  display: flex;
  align-items: center;
  gap: 7px;
  color: #334155;
  font-size: 12px;
  line-height: 1.4;
  cursor: pointer;
}
.batch-check input { width: 15px; height: 15px; accent-color: var(--accent); }
.batch-toolbar .btn { margin-left: auto; }
.batch-list {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
  gap: 7px;
  max-height: 214px;
  margin-bottom: 14px;
  padding: 2px 2px 6px;
  overflow: auto;
  scrollbar-width: thin;
}
.batch-card {
  padding: 9px 11px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #fff;
  text-align: left;
  cursor: pointer;
  transition: border-color .15s, background .15s, transform .12s, box-shadow .15s;
}
.batch-card:hover { border-color: var(--line-strong); transform: translateY(-1px); box-shadow: var(--shadow-soft); }
.batch-card.active { border-color: #6366f1; background: #eef2ff; box-shadow: inset 0 0 0 1px #6366f1; }
.batch-card-top { display: flex; align-items: baseline; justify-content: space-between; gap: 6px; font-size: 12px; }
.batch-card-top span { color: var(--muted); font-size: 10.5px; font-weight: 700; }
.batch-card-meta { margin-top: 3px; color: var(--muted); font-size: 10.5px; font-variant-numeric: tabular-nums; }
.batch-card-bar { height: 4px; margin-top: 6px; overflow: hidden; border-radius: 999px; background: #e2e8f0; }
.batch-card-bar i { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #2563eb, #7c3aed); }
.batch-card-cache { margin-top: 4px; color: #0f766e; font-size: 10px; font-weight: 700; }
.batch-detail {
  margin-bottom: 12px;
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: #fbfdff;
}
.batch-detail-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
.batch-detail-head strong { font-size: 13px; }
.batch-progress { color: var(--muted); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.hint-cache-pill {
  padding: 2px 8px;
  border: 1px solid #99f6e4;
  border-radius: 999px;
  background: #f0fdfa;
  color: #0f766e;
  font-size: 10.5px;
  font-weight: 800;
}
.hint-cache-pill.empty { border-color: var(--line); background: #f8fafc; color: var(--muted); }
#batchPrompt {
  width: 100%;
  min-height: 230px;
  resize: vertical;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #fff;
  color: #334155;
  font-family: var(--mono);
  font-size: 11px;
  line-height: 1.5;
  outline: none;
}
#batchPrompt:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, .1); }
.batch-copy-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 8px; }
.copy-status { color: var(--ok); font-size: 11px; font-weight: 800; }
.copy-status.error { color: var(--danger); }
.batch-hints {
  padding: 12px 14px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: #f8fafc;
}
#batchHintsInput {
  width: 100%;
  min-height: 132px;
  resize: vertical;
  padding: 10px 12px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #fff;
  color: var(--ink);
  font-size: 12px;
  line-height: 1.5;
  outline: none;
}
#batchHintsInput::placeholder { color: var(--soft); }
#batchHintsInput:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, .1); }
.batch-hints-row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 8px; }
.batch-integrity { margin: 8px 0 0; color: #64748b; font-size: 10.5px; line-height: 1.45; }
.modal-foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 12px 20px;
  border-top: 1px solid var(--line);
  background: #fbfdff;
}
.batch-foot-right { display: flex; flex-wrap: wrap; gap: 8px; margin-left: auto; }

/* ---------- All exercises list ---------- */
.modal.exercise-list-modal { width: min(1100px, 100%); }
.exercise-list-body { padding-top: 14px; }
.list-summary {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}
.list-summary-item {
  padding: 8px 10px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #f8fafc;
}
.list-summary-item strong {
  display: block;
  color: var(--ink);
  font-size: 18px;
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}
.list-summary-item span {
  color: var(--muted);
  font-size: 9px;
  font-weight: 800;
  letter-spacing: .07em;
  text-transform: uppercase;
}
.list-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.list-search-wrap { margin-left: 0; max-width: none; flex: 1 1 280px; }
.list-filters { display: flex; flex-wrap: wrap; gap: 4px; }
.list-filters .filter { padding: 6px 9px; font-size: 11.5px; }
.exercise-list { display: flex; flex-direction: column; gap: 6px; }
.exercise-row {
  display: grid;
  grid-template-columns: 64px minmax(0, 1fr) auto;
  gap: 12px;
  width: 100%;
  padding: 9px 11px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: #fff;
  text-align: left;
  cursor: pointer;
  transition: border-color .15s, background .15s, transform .12s, box-shadow .15s;
}
.exercise-row:hover {
  border-color: var(--line-strong);
  background: #f8fafc;
  transform: translateY(-1px);
  box-shadow: var(--shadow-soft);
}
.exercise-row-idx {
  align-self: start;
  padding-top: 1px;
  color: var(--muted);
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
}
.exercise-row-main { min-width: 0; display: flex; flex-direction: column; gap: 3px; }
.exercise-row-title {
  color: var(--ink);
  font-size: 12.5px;
  font-weight: 800;
  line-height: 1.3;
  overflow-wrap: anywhere;
}
.exercise-row-meta { color: var(--muted); font-size: 10.5px; line-height: 1.35; }
.exercise-row-labels { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 2px; }
.list-label {
  display: inline-flex;
  align-items: center;
  padding: 2px 7px;
  border: 1px solid var(--group-color);
  border-radius: 999px;
  background: var(--group-soft);
  color: var(--group-color);
  font-size: 9.5px;
  font-weight: 800;
  white-space: nowrap;
}
.list-no-labels { color: var(--soft); font-size: 10px; }
.exercise-row-side { display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }
.list-status {
  padding: 3px 8px;
  border: 1px solid var(--line);
  border-radius: 999px;
  font-size: 9.5px;
  font-weight: 800;
  white-space: nowrap;
}
.list-status.done { color: #047857; background: #ecfdf5; border-color: #a7f3d0; }
.list-status.partial { color: #b45309; background: #fffbeb; border-color: #fde68a; }
.list-status.none { color: var(--muted); background: #f8fafc; border-color: var(--line); }
.list-tags { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 4px; }
.list-tag {
  padding: 1px 6px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: #f8fafc;
  color: var(--muted);
  font-size: 9px;
  font-weight: 700;
  white-space: nowrap;
}
.list-tag.desc { color: #0f766e; background: #f0fdfa; border-color: #ccfbf1; }
.list-tag.nodesc { color: #a16207; background: #fefce8; border-color: #fef08a; }
.list-tag.notes { color: #6d28d9; background: #f5f3ff; border-color: #ede9fe; }
.list-empty {
  padding: 38px 20px;
  border: 1px dashed var(--line-strong);
  border-radius: 12px;
  color: var(--muted);
  font-size: 12px;
  text-align: center;
}

/* ---------- Responsive ---------- */
@media (max-width: 1380px) {
  .stats-strip { grid-template-columns: repeat(7, minmax(0, 1fr)); }
}
@media (max-width: 1120px) {
  .app { height: auto; min-height: 100vh; grid-template-rows: auto auto auto auto auto; }
  .workspace { grid-template-columns: 1fr; }
  .panel { overflow: visible; }
  .topbar { flex-wrap: wrap; }
  .progress-wrap { flex-basis: 100%; order: 5; }
  .actionbar { position: sticky; bottom: 0; }
  .hotkeys-hint { display: none; }
}
@media (max-width: 760px) {
  .topbar {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    padding: 12px 14px;
    gap: 10px;
  }
  .brand { min-width: 0; grid-column: 1; }
  .brand p { display: none; }
  .header-actions { margin-left: 0; grid-column: 2; grid-row: 1; }
  .file-switch { grid-column: 1 / -1; width: 100%; }
  .file-tab { flex: 1; text-align: center; }
  .progress-wrap { grid-column: 1 / -1; order: initial; }
  .filterbar { padding: 10px 14px; }
  .search-wrap { max-width: none; margin-left: 0; flex-basis: 100%; }
  .position { margin-left: auto; }
  .stats-strip { grid-template-columns: repeat(7, minmax(0, 1fr)); padding: 8px 14px; }
  .workspace { padding: 12px 14px; }
  .exercise-panel, .labels-panel { padding: 16px; }
  .exercise-title { font-size: 22px; }
  .label-grid { grid-template-columns: 1fr; }
  .actionbar { flex-wrap: wrap; padding: 10px 14px; }
  .nav-actions { width: 100%; }
  .nav-actions .btn { flex: 1; }
  .main-actions { width: 100%; margin-left: 0; }
  .main-actions .btn { flex: 1; }
  .cheat-grid, .edge-list { grid-template-columns: 1fr; }
  .modal-root { padding: 10px; }
  .batch-toolbar .btn { margin-left: 0; }
  .batch-foot-right { width: 100%; margin-left: 0; }
  .batch-foot-right .btn { flex: 1; }
  .modal-foot { padding: 10px 14px; }
  .list-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .exercise-row { grid-template-columns: 46px minmax(0, 1fr); }
  .exercise-row-side { grid-column: 1 / -1; flex-direction: row; align-items: center; justify-content: space-between; }
}
@media (max-width: 520px) {
  .stats-strip { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .brand h1 { font-size: 13px; }
}
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="logo">ML</div>
      <div>
        <h1>Multi-label разметка</h1>
        <p>14 паттернов движения · gold dev/test</p>
      </div>
    </div>
    <div class="file-switch" id="fileSwitch" role="tablist" aria-label="Выбор файла">
      <button type="button" class="file-tab active" data-file="gold_dev" role="tab" aria-selected="true">gold_dev.csv</button>
      <button type="button" class="file-tab" data-file="gold_test" role="tab" aria-selected="false">gold_test.csv</button>
    </div>
    <div class="progress-wrap">
      <div class="progress-head">
        <span id="progressText">Загрузка…</span>
        <span class="progress-pct" id="progressPct">0%</span>
      </div>
      <div class="progress-bar" role="progressbar" aria-label="Прогресс разметки" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
        <div class="progress-fill" id="progressFill"></div>
      </div>
    </div>
    <div class="header-actions">
      <button type="button" class="btn btn-ghost btn-sm" id="batchBtn">Батчи без Desc</button>
      <button type="button" class="btn btn-ghost btn-sm" id="listBtn">Все упражнения</button>
      <button type="button" class="btn btn-ghost btn-sm" id="cheatBtn">Шпаргалка</button>
    </div>
  </header>

  <section class="filterbar">
    <div class="filter-group" id="filterGroup" role="group" aria-label="Фильтр строк">
      <button type="button" class="filter active" data-filter="unlabeled">Только неразмеченные <span class="count" id="cntUnlabeled">0</span></button>
      <button type="button" class="filter" data-filter="all">Все <span class="count" id="cntAll">0</span></button>
      <button type="button" class="filter" data-filter="empty_desc">С пустым Desc <span class="count" id="cntEmptyDesc">0</span></button>
      <button type="button" class="filter" data-filter="no_desc_unlabeled">Без Desc (неразмеч.) <span class="count" id="cntNoDescUnlabeled">0</span></button>
      <button type="button" class="filter" data-filter="with_desc_unlabeled">С Desc (неразмеч.) <span class="count" id="cntWithDescUnlabeled">0</span></button>
      <button type="button" class="filter" data-filter="with_notes">С заметками <span class="count" id="cntWithNotes">0</span></button>
      <button type="button" class="filter" data-filter="multi_label">С &gt;1 меткой <span class="count" id="cntMulti">0</span></button>
    </div>
    <div class="batch-filter hidden" id="batchChip" role="group" aria-label="Фильтр по батчу">
      <span id="batchChipText">Батч #1</span>
      <button type="button" class="batch-chip-close" id="batchChipReset" aria-label="Сбросить фильтр по батчу" title="Сбросить фильтр по батчу">×</button>
    </div>
    <div class="search-wrap">
      <span class="search-icon" aria-hidden="true">⌕</span>
      <input id="searchInput" type="search" autocomplete="off" spellcheck="false" placeholder="Поиск по Title или row_idx…" aria-label="Поиск по Title или row_idx">
    </div>
    <div class="position" id="positionText">Загрузка…</div>
  </section>

  <section class="stats-strip" id="statsStrip" aria-label="Частота меток в файле"></section>

  <main class="workspace" id="workspace">
    <section class="panel exercise-panel" id="exercisePanel" aria-label="Карточка упражнения">
      <div class="panel-head">
        <span class="eyebrow">Упражнение</span>
        <span class="row-chip" id="rowIdxChip">row_idx —</span>
      </div>
      <h2 class="exercise-title" id="title">—</h2>
      <div class="badges" id="badges"></div>

      <div class="desc-block">
        <div class="section-label">Описание</div>
        <p class="desc-text" id="descText"></p>
        <div class="translation-block hidden" id="translationBlock">
          <div class="translation-head">
            <span>Автоматический перевод</span>
            <span class="translation-source">из кэша, в CSV не пишется</span>
          </div>
          <p class="translation-text" id="translationText"></p>
        </div>
        <div class="empty-desc hidden" id="emptyDesc">
          <div class="empty-desc-head"><span aria-hidden="true">⚠</span> Описание отсутствует</div>
          <p>Проверьте технику по внешним источникам — ссылки собраны из Title и Equipment.</p>
          <div class="search-links" id="searchLinks"></div>
        </div>
        <div class="hint-block hidden" id="hintBlock">
          <div class="hint-block-head">
            <span>Справочная подсказка LLM</span>
            <span class="hint-source">из кэша, в CSV не пишется</span>
          </div>
          <p class="hint-text" id="hintText"></p>
        </div>
      </div>

      <div class="notes-block">
        <div class="notes-head">
          <label class="section-label" for="notes">annotation_notes</label>
          <div class="notes-tools">
            <span>вставить:</span>
            <button type="button" class="conf-chip" data-conf="conf=high">conf=high</button>
            <button type="button" class="conf-chip" data-conf="conf=medium">conf=medium</button>
            <button type="button" class="conf-chip" data-conf="conf=low">conf=low</button>
          </div>
        </div>
        <textarea id="notes" rows="4" spellcheck="true" placeholder="Сомнения, conf=…, шум в исходном датасете… (Ctrl+Enter — сохранить и далее)"></textarea>
        <div class="notes-status" id="notesStatus"></div>
      </div>
    </section>

    <section class="panel labels-panel" id="labelsPanel" aria-label="Панель разметки">
      <div class="panel-head">
        <div>
          <span class="eyebrow">Паттерны движения</span>
          <div class="label-counter">
            <strong id="selectedCount">0</strong> выбрано
            <span class="max-hint" id="maxHint">· рекомендуется 1–4</span>
            <span class="dirty-flag" id="dirtyFlag">● не сохранено</span>
          </div>
        </div>
        <button type="button" class="btn btn-ghost btn-sm" id="cheatBtn2">Показать полную шпаргалку</button>
      </div>
      <div id="labelGroups"></div>
    </section>

    <div class="empty-state hidden" id="emptyState"></div>
  </main>

  <footer class="actionbar">
    <div class="nav-actions">
      <button type="button" class="btn btn-ghost" id="prevBtn">← Предыдущая</button>
      <button type="button" class="btn btn-ghost" id="nextBtn">Следующая →</button>
    </div>
    <div class="hotkeys-hint" aria-hidden="true">
      <span class="hint-item"><span class="kbd">1–0</span><span class="kbd">Q</span><span class="kbd">W</span><span class="kbd">E</span><span class="kbd">R</span> метки</span>
      <span class="hint-item"><span class="kbd">Enter</span> сохранить</span>
      <span class="hint-item"><span class="kbd">←</span><span class="kbd">→</span> навигация</span>
      <span class="hint-item"><span class="kbd">N</span> заметки</span>
    </div>
    <div class="main-actions">
      <button type="button" class="btn btn-danger" id="resetBtn">Сбросить строку</button>
      <button type="button" class="btn btn-primary" id="saveBtn">Сохранить и далее <span class="kbd">Enter</span></button>
    </div>
  </footer>
</div>

<div class="modal-root hidden" id="modalRoot" role="presentation"></div>
<div class="toast" id="toast" role="status" aria-live="polite"></div>

<script>
"use strict";

const LABELS = __LABELS_JSON__;
const GROUPS = __GROUPS_JSON__;
const RULES = __RULES_JSON__;
const EDGE_CASES = __EDGE_CASES_JSON__;

const LABEL_BY_ID = Object.fromEntries(LABELS.map(label => [label.id, label]));
const GROUP_BY_ID = Object.fromEntries(GROUPS.map(group => [group.id, group]));
const HOTKEY_TO_LABEL = Object.fromEntries(LABELS.map(label => [label.hotkey, label.id]));
const HOTKEY_ALIASES = { "й": "q", "ц": "w", "у": "e", "к": "r", "т": "n" };

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const el = {
  fileTabs: $$(".file-tab"),
  filterButtons: $$(".filter"),
  searchInput: $("#searchInput"),
  positionText: $("#positionText"),
  progressText: $("#progressText"),
  progressPct: $("#progressPct"),
  progressFill: $("#progressFill"),
  statsStrip: $("#statsStrip"),
  cntUnlabeled: $("#cntUnlabeled"),
  cntAll: $("#cntAll"),
  cntEmptyDesc: $("#cntEmptyDesc"),
  cntNoDescUnlabeled: $("#cntNoDescUnlabeled"),
  cntWithDescUnlabeled: $("#cntWithDescUnlabeled"),
  cntWithNotes: $("#cntWithNotes"),
  cntMulti: $("#cntMulti"),
  batchBtn: $("#batchBtn"),
  listBtn: $("#listBtn"),
  batchChip: $("#batchChip"),
  batchChipText: $("#batchChipText"),
  batchChipReset: $("#batchChipReset"),
  exercisePanel: $("#exercisePanel"),
  labelsPanel: $("#labelsPanel"),
  rowIdxChip: $("#rowIdxChip"),
  title: $("#title"),
  badges: $("#badges"),
  descText: $("#descText"),
  translationBlock: $("#translationBlock"),
  translationText: $("#translationText"),
  emptyDesc: $("#emptyDesc"),
  hintBlock: $("#hintBlock"),
  hintText: $("#hintText"),
  searchLinks: $("#searchLinks"),
  notes: $("#notes"),
  notesStatus: $("#notesStatus"),
  labelGroups: $("#labelGroups"),
  selectedCount: $("#selectedCount"),
  maxHint: $("#maxHint"),
  dirtyFlag: $("#dirtyFlag"),
  prevBtn: $("#prevBtn"),
  nextBtn: $("#nextBtn"),
  resetBtn: $("#resetBtn"),
  saveBtn: $("#saveBtn"),
  cheatBtn: $("#cheatBtn"),
  cheatBtn2: $("#cheatBtn2"),
  emptyState: $("#emptyState"),
  modalRoot: $("#modalRoot"),
  toast: $("#toast"),
};

const state = {
  file: "gold_dev",
  rows: [],
  stats: null,
  filter: "unlabeled",
  search: "",
  batch: null,
  currentCsvIndex: null,
  selected: new Set(),
  baseSelected: new Set(),
  dirty: false,
  notesDirty: false,
  busy: false,
  renderedCsvIndex: null,
  toastTimer: null,
  busyLabel: "",
};

let modalCloseHandler = null;

/* ------------------------------------------------------------------ */
/* Утилиты                                                            */
/* ------------------------------------------------------------------ */

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, character => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function formatNumber(value) {
  return new Intl.NumberFormat("ru-RU").format(value ?? 0);
}

async function api(path, options = {}) {
  const request = { ...options, headers: { ...(options.headers || {}) } };
  if (request.body && typeof request.body !== "string") {
    request.headers["Content-Type"] = "application/json";
    request.body = JSON.stringify(request.body);
  }
  const response = await fetch(path, request);
  if (!response.ok) {
    let detail = response.statusText || `HTTP ${response.status}`;
    try {
      const data = await response.json();
      if (data && data.detail) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch (error) {
      /* ignore */
    }
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  return response.json();
}

function currentRow() {
  return state.rows.find(row => row.csv_index === state.currentCsvIndex) || null;
}

function rowHasDesc(row) {
  const raw = String(row?.has_desc ?? "").trim().toLowerCase();
  if (["true", "1", "1.0", "yes", "y", "да"].includes(raw)) return true;
  if (["false", "0", "0.0", "no", "n", "нет"].includes(raw)) return false;
  return String(row?.Desc ?? "").trim() !== "";
}

function compareRowIdx(a, b) {
  const rawA = String(a.row_idx ?? "").trim();
  const rawB = String(b.row_idx ?? "").trim();
  const numeric = value => /^\d+(?:\.0+)?$/.test(value) ? Number(value) : null;
  const numA = numeric(rawA);
  const numB = numeric(rawB);
  if (numA !== null && numB !== null && numA !== numB) return numA - numB;
  if (numA !== null && numB === null) return -1;
  if (numA === null && numB !== null) return 1;
  if (numA === null && numB === null) {
    const comparison = rawA.localeCompare(rawB, "ru");
    if (comparison !== 0) return comparison;
  }
  return a.csv_index - b.csv_index;
}

function sortedNoDescRows() {
  return state.rows.filter(row => !rowHasDesc(row)).slice().sort(compareRowIdx);
}

function batchRows(index, size) {
  if (!size || size < 1 || !index || index < 1) return [];
  const start = (index - 1) * size;
  return sortedNoDescRows().slice(start, start + size);
}

function batchRemaining(index, size) {
  return batchRows(index, size).filter(row => !row.labeled).length;
}

function batchIndexOfRow(row, size) {
  if (!row) return null;
  const ordered = sortedNoDescRows();
  const position = ordered.findIndex(item => item.csv_index === row.csv_index);
  return position === -1 ? null : Math.floor(position / size) + 1;
}

function nextBatchWithUnlabeled(index, size) {
  const total = Math.ceil(sortedNoDescRows().length / size);
  for (let step = 1; step <= total; step++) {
    const candidate = ((index - 1 + step) % total) + 1;
    if (batchRemaining(candidate, size) > 0) return candidate;
  }
  return null;
}

function rowMatches(row) {
  const query = state.search.trim().toLowerCase();
  if (query) {
    const haystack = `${row.Title || ""} ${row.row_idx || ""}`.toLowerCase();
    if (!haystack.includes(query)) return false;
  }
  if (state.batch) {
    const members = batchRows(state.batch.index, state.batch.size);
    if (!members.some(member => member.csv_index === row.csv_index)) return false;
  }
  switch (state.filter) {
    case "all":
      return true;
    case "unlabeled":
      return !row.labeled;
    case "empty_desc":
      return String(row.Desc || "").trim() === "";
    case "no_desc_unlabeled":
      return !rowHasDesc(row) && !row.labeled;
    case "with_desc_unlabeled":
      return rowHasDesc(row) && !row.labeled;
    case "with_notes":
      return String(row.annotation_notes || "").trim() !== "";
    case "multi_label":
      return row.label_count > 1;
    default:
      return true;
  }
}

function filteredRows() {
  const list = state.rows.filter(rowMatches);
  if (state.batch) list.sort(compareRowIdx);
  return list;
}

function setsEqual(a, b) {
  if (a.size !== b.size) return false;
  for (const value of a) {
    if (!b.has(value)) return false;
  }
  return true;
}

function toast(message, kind = "", duration = 3200) {
  el.toast.textContent = message;
  el.toast.className = "toast show" + (kind ? " " + kind : "");
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    el.toast.className = "toast" + (kind ? " " + kind : "");
  }, duration);
}

function setNotesStatus(text, kind = "") {
  el.notesStatus.textContent = text || "";
  el.notesStatus.className = "notes-status" + (kind ? " " + kind : "");
}

function setBusy(value, label = "") {
  state.busy = value;
  state.busyLabel = label;
  updateButtons();
}

function closeModal(result = false) {
  const handler = modalCloseHandler;
  modalCloseHandler = null;
  if (handler) handler(result);
}

function confirmDialog(options) {
  const {
    title = "Подтверждение",
    message = "",
    confirmText = "Продолжить",
    cancelText = "Отмена",
    danger = false,
  } = options || {};
  if (modalCloseHandler) closeModal(false);
  return new Promise(resolve => {
    const finish = result => {
      el.modalRoot.classList.add("hidden");
      el.modalRoot.innerHTML = "";
      modalCloseHandler = null;
      resolve(Boolean(result));
    };
    modalCloseHandler = finish;
    el.modalRoot.innerHTML = `
      <div class="modal confirm" role="dialog" aria-modal="true" aria-labelledby="confirmTitle">
        <div class="modal-head"><h2 id="confirmTitle">${escapeHtml(title)}</h2></div>
        <div class="confirm-body"><p>${escapeHtml(message)}</p></div>
        <div class="confirm-actions">
          <button type="button" class="btn btn-ghost" data-confirm="cancel">${escapeHtml(cancelText)}</button>
          <button type="button" class="btn ${danger ? "btn-danger" : "btn-primary"}" data-confirm="ok">${escapeHtml(confirmText)}</button>
        </div>
      </div>`;
    el.modalRoot.classList.remove("hidden");
    $$("[data-confirm]", el.modalRoot).forEach(button => {
      button.addEventListener("click", () => finish(button.dataset.confirm === "ok"));
    });
  });
}

function openCheatSheet() {
  if (modalCloseHandler) closeModal(false);
  const rulesHtml = RULES.map(rule => `<li><strong>${escapeHtml(rule.title)}.</strong> ${escapeHtml(rule.text)}</li>`).join("");
  const cardsHtml = LABELS.map(label => `
    <article class="cheat-card group-${label.group}">
      <h4>${escapeHtml(label.ru)} <span class="id">${escapeHtml(label.id)}</span> <span class="kbd">${escapeHtml(label.hotkey.toUpperCase())}</span></h4>
      <p class="def">${escapeHtml(label.definition)}</p>
      <div class="mini-label">Включать</div>
      <ul>${label.include.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
      <div class="mini-label">Не включать</div>
      <ul>${label.exclude.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
      <div class="mini-label">Примеры</div>
      <div class="examples">${escapeHtml(label.examples.join(", "))}</div>
      ${label.note ? `<div class="note">${escapeHtml(label.note)}</div>` : ""}
    </article>`).join("");
  const edgesHtml = EDGE_CASES.map(item => `<div class="edge-item"><strong>${escapeHtml(item.title)}</strong><span>${escapeHtml(item.text)}</span></div>`).join("");
  el.modalRoot.innerHTML = `
    <div class="modal" role="dialog" aria-modal="true" aria-labelledby="cheatTitle">
      <div class="modal-head">
        <h2 id="cheatTitle">Шпаргалка по 14 меткам</h2>
        <button type="button" class="modal-close" data-close aria-label="Закрыть">×</button>
      </div>
      <div class="modal-body">
        <div class="cheat-rules"><h3>Общие правила</h3><ul>${rulesHtml}</ul></div>
        <div class="cheat-grid">${cardsHtml}</div>
        <h3 style="margin-top:18px">Особые случаи</h3>
        <div class="edge-list">${edgesHtml}</div>
      </div>
    </div>`;
  el.modalRoot.classList.remove("hidden");
  modalCloseHandler = () => {
    el.modalRoot.classList.add("hidden");
    el.modalRoot.innerHTML = "";
  };
  $("[data-close]", el.modalRoot).addEventListener("click", () => closeModal());
}

/* ------------------------------------------------------------------ */
/* Батчи без Desc (LLM)                                               */
/* ------------------------------------------------------------------ */

const batchModal = {
  size: 15,
  skipLabeled: true,
  selected: 0,
  data: null,
  prompt: "",
  promptRows: 0,
  promptTotal: 0,
  skippedLabeled: 0,
  promptLoading: false,
  promptToken: 0,
  loading: false,
  error: "",
  drafts: {},
  status: "",
  statusKind: "",
};

function batchDraftKey(index) {
  return `${batchModal.size}:${index}`;
}

function batchStatusClass() {
  if (batchModal.statusKind === "error") return "copy-status error";
  if (batchModal.statusKind === "ok") return "copy-status";
  return "muted";
}

function batchPromptMetaText() {
  if (batchModal.promptLoading) return "Формирую промпт…";
  if (!batchModal.promptRows && !batchModal.promptTotal) return "";
  const skipped = batchModal.skippedLabeled
    ? ` · пропущено размеченных: ${batchModal.skippedLabeled}`
    : "";
  return `В промпт: ${batchModal.promptRows} из ${batchModal.promptTotal}${skipped}`;
}

function updateBatchPromptFields() {
  const promptField = $("#batchPrompt", el.modalRoot);
  if (promptField) promptField.value = batchModal.prompt;
  const meta = $("#batchPromptMeta", el.modalRoot);
  if (meta) meta.textContent = batchPromptMetaText();
  const copyButton = $("#batchCopyBtn", el.modalRoot);
  if (copyButton) copyButton.disabled = !batchModal.prompt;
}

function setBatchStatus(text, kind = "") {
  batchModal.status = text;
  batchModal.statusKind = kind;
  const status = $("#batchHintsStatus", el.modalRoot);
  if (status) {
    status.textContent = text;
    status.className = batchStatusClass();
  }
}

function renderBatchModal() {
  const data = batchModal.data;
  const batches = data?.batches || [];
  const selected = batches.find(batch => batch.index === batchModal.selected) || null;
  const draft = selected ? batchModal.drafts[batchDraftKey(selected.index)] || "" : "";
  const sizeOptions = [10, 15, 20]
    .map(value => `<option value="${value}"${value === batchModal.size ? " selected" : ""}>${value}</option>`)
    .join("");

  let body;
  if (batchModal.loading && !data) {
    body = `<div class="modal-body batch-body"><p class="muted">Загрузка батчей…</p></div>`;
  } else if (batchModal.error) {
    body = `<div class="modal-body batch-body">
      <p class="muted">Не удалось загрузить батчи: ${escapeHtml(batchModal.error)}</p>
      <button type="button" class="btn btn-ghost" id="batchRetryBtn">Повторить</button>
    </div>`;
  } else {
    const cards = batches.map(batch => {
      const percent = batch.row_count
        ? Math.round((batch.labeled_count / batch.row_count) * 100)
        : 0;
      return `<button type="button" class="batch-card${batch.index === batchModal.selected ? " active" : ""}" data-batch-select="${batch.index}">
        <div class="batch-card-top"><strong>Батч ${batch.index}</strong><span>${batch.row_count} упр.</span></div>
        <div class="batch-card-meta">размечено ${batch.labeled_count}/${batch.row_count}</div>
        <div class="batch-card-bar"><i style="width:${percent}%"></i></div>
        <div class="batch-card-cache">в кэше ${batch.cached_count}/${batch.row_count}</div>
      </button>`;
    }).join("");

    const detail = selected ? `
      <div class="batch-detail">
        <div class="batch-detail-head">
          <strong>Батч ${selected.index}</strong>
          <span class="batch-progress">размечено ${selected.labeled_count}/${selected.row_count}</span>
          <span class="hint-cache-pill${selected.cached_count ? "" : " empty"}">В кэше: ${selected.cached_count} из ${selected.row_count}</span>
          <span class="batch-progress" id="batchPromptMeta">${escapeHtml(batchPromptMetaText())}</span>
        </div>
        <label class="section-label" for="batchPrompt">Промпт для внешней LLM + батч</label>
        <textarea id="batchPrompt" readonly spellcheck="false" aria-label="Готовый промпт для внешней LLM">${escapeHtml(batchModal.prompt)}</textarea>
        <div class="batch-copy-row">
          <button type="button" class="btn btn-primary" id="batchCopyBtn"${batchModal.prompt ? "" : " disabled"}>Копировать промпт + батч</button>
          <span class="copy-status" id="batchCopyStatus" aria-live="polite"></span>
        </div>
      </div>
      <div class="batch-hints">
        <label class="section-label" for="batchHintsInput">Ответ LLM для этого батча</label>
        <textarea id="batchHintsInput" spellcheck="false" placeholder="Вставить ответ LLM для этого батча (необязательно — сохранит подсказки в локальный кэш для удобного чтения на карточках)">${escapeHtml(draft)}</textarea>
        <div class="batch-hints-row">
          <button type="button" class="btn btn-ghost" id="batchSaveHintsBtn">Сохранить подсказки</button>
          <span id="batchHintsStatus" class="${batchStatusClass()}" aria-live="polite">${escapeHtml(batchModal.status)}</span>
        </div>
        <p class="batch-integrity">Ответ LLM сохраняется только в research/data/caches/llm_hints_${escapeHtml(state.file)}.json. Колонки Desc и has_desc в gold-файле не меняются.</p>
      </div>` : `<div class="batch-detail"><p class="muted">В файле нет строк с has_desc == False.</p></div>`;

    body = `<div class="modal-body batch-body">
      <p class="muted batch-intro">Этап 1: внешняя LLM работает только как биомеханический справочник по технике. В промпт не передаются названия меток паттернов движения. Ответы кэшируются отдельно и никогда не записываются в CSV.</p>
      <div class="batch-toolbar">
        <label class="batch-field" for="batchSizeSelect">Размер батча
          <select id="batchSizeSelect">${sizeOptions}</select>
        </label>
        <label class="batch-check"><input type="checkbox" id="batchSkipLabeled"${batchModal.skipLabeled ? " checked" : ""}> Пропускать уже размеченные при генерации текста батча</label>
        <button type="button" class="btn btn-ghost btn-sm" id="batchRefreshBtn">Обновить</button>
      </div>
      ${batches.length ? `<div class="batch-list">${cards}</div>` : ""}
      ${detail}
    </div>`;
  }

  const controlsDisabled = !selected ? " disabled" : "";
  el.modalRoot.innerHTML = `
    <div class="modal batch-modal" role="dialog" aria-modal="true" aria-labelledby="batchTitle">
      <div class="modal-head">
        <h2 id="batchTitle">Батчи без Desc (LLM)</h2>
        <span class="row-chip">${escapeHtml(state.file)}.csv</span>
        <button type="button" class="modal-close" data-batch-close aria-label="Закрыть">×</button>
      </div>
      ${body}
      <div class="modal-foot">
        <button type="button" class="btn btn-ghost" data-batch-close>Закрыть</button>
        <div class="batch-foot-right">
          <button type="button" class="btn btn-ghost" id="batchSaveAndAnnotateBtn"${controlsDisabled}>Сохранить подсказки и разметить батч →</button>
          <button type="button" class="btn btn-primary" id="batchAnnotateBtn"${controlsDisabled}>Разметить этот батч →</button>
        </div>
      </div>
    </div>`;
  el.modalRoot.classList.remove("hidden");
  modalCloseHandler = () => {
    el.modalRoot.classList.add("hidden");
    el.modalRoot.innerHTML = "";
  };

  $$("[data-batch-close]", el.modalRoot).forEach(button => {
    button.addEventListener("click", () => closeModal(false));
  });
  $("#batchRetryBtn", el.modalRoot)?.addEventListener("click", () => loadBatchModalData());
  $("#batchRefreshBtn", el.modalRoot)?.addEventListener("click", () => loadBatchModalData());
  $("#batchSizeSelect", el.modalRoot)?.addEventListener("change", async event => {
    batchModal.size = Number(event.target.value);
    batchModal.prompt = "";
    batchModal.promptRows = 0;
    batchModal.promptTotal = 0;
    batchModal.skippedLabeled = 0;
    batchModal.status = "";
    batchModal.statusKind = "";
    await loadBatchModalData({ preserveSelection: false });
  });
  $("#batchSkipLabeled", el.modalRoot)?.addEventListener("change", async event => {
    batchModal.skipLabeled = event.target.checked;
    batchModal.prompt = "";
    await loadBatchModalPrompt();
  });
  $$("[data-batch-select]", el.modalRoot).forEach(button => {
    button.addEventListener("click", async () => {
      const index = Number(button.dataset.batchSelect);
      if (index === batchModal.selected) return;
      batchModal.selected = index;
      batchModal.prompt = "";
      batchModal.promptRows = 0;
      batchModal.promptTotal = 0;
      batchModal.skippedLabeled = 0;
      batchModal.status = "";
      batchModal.statusKind = "";
      renderBatchModal();
      await loadBatchModalPrompt();
    });
  });
  $("#batchHintsInput", el.modalRoot)?.addEventListener("input", event => {
    batchModal.drafts[batchDraftKey(batchModal.selected)] = event.target.value;
  });
  $("#batchCopyBtn", el.modalRoot)?.addEventListener("click", copyBatchPrompt);
  $("#batchSaveHintsBtn", el.modalRoot)?.addEventListener("click", () => saveBatchHints({ optional: false }));
  $("#batchAnnotateBtn", el.modalRoot)?.addEventListener("click", annotateSelectedBatch);
  $("#batchSaveAndAnnotateBtn", el.modalRoot)?.addEventListener("click", async () => {
    const hintsField = $("#batchHintsInput", el.modalRoot);
    if (hintsField && hintsField.value.trim()) {
      const saved = await saveBatchHints({ optional: true });
      if (!saved) return;
    }
    await annotateSelectedBatch();
  });
}

async function loadBatchModalData(options = {}) {
  const { preserveSelection = true } = options;
  batchModal.promptToken += 1;
  batchModal.loading = true;
  batchModal.error = "";
  batchModal.prompt = "";
  batchModal.promptLoading = false;
  batchModal.promptRows = 0;
  batchModal.promptTotal = 0;
  batchModal.skippedLabeled = 0;
  renderBatchModal();
  try {
    const data = await api(`/api/batches?file=${encodeURIComponent(state.file)}&size=${batchModal.size}`);
    batchModal.data = data;
    const batches = data.batches || [];
    const selectionValid = batches.some(batch => batch.index === batchModal.selected);
    if (!preserveSelection || !selectionValid) {
      const preferred = state.batch && state.batch.size === batchModal.size
        ? batches.find(batch => batch.index === state.batch.index)
        : null;
      const firstUnlabeled = batches.find(batch => batch.unlabeled_count > 0);
      batchModal.selected = preferred?.index || firstUnlabeled?.index || batches[0]?.index || 0;
    }
    batchModal.loading = false;
    renderBatchModal();
    await loadBatchModalPrompt();
  } catch (error) {
    batchModal.loading = false;
    batchModal.data = null;
    batchModal.error = error.message;
    renderBatchModal();
    toast(`Не удалось загрузить батчи: ${error.message}`, "error", 5000);
  }
}

async function loadBatchModalPrompt() {
  if (!batchModal.selected) {
    batchModal.prompt = "";
    batchModal.promptRows = 0;
    batchModal.promptTotal = 0;
    batchModal.skippedLabeled = 0;
    updateBatchPromptFields();
    return;
  }
  const token = ++batchModal.promptToken;
  const selected = batchModal.selected;
  const size = batchModal.size;
  const skipLabeled = batchModal.skipLabeled;
  batchModal.promptLoading = true;
  updateBatchPromptFields();
  try {
    const result = await api(
      `/api/batches/prompt?file=${encodeURIComponent(state.file)}&size=${size}&batch=${selected}&skip_labeled=${skipLabeled ? "true" : "false"}`
    );
    if (token !== batchModal.promptToken || selected !== batchModal.selected || size !== batchModal.size) return;
    batchModal.prompt = result.prompt;
    batchModal.promptRows = result.row_count;
    batchModal.promptTotal = result.batch_row_count;
    batchModal.skippedLabeled = result.skipped_labeled;
    batchModal.promptLoading = false;
    updateBatchPromptFields();
  } catch (error) {
    if (token !== batchModal.promptToken) return;
    batchModal.promptLoading = false;
    batchModal.prompt = "";
    updateBatchPromptFields();
    toast(`Не удалось сформировать промпт: ${error.message}`, "error", 5000);
  }
}

async function openBatchModal() {
  if (modalCloseHandler) closeModal(false);
  batchModal.size = state.batch?.size || 15;
  batchModal.skipLabeled = true;
  batchModal.selected = state.batch?.size === batchModal.size ? state.batch.index : 0;
  batchModal.data = null;
  batchModal.prompt = "";
  batchModal.promptRows = 0;
  batchModal.promptTotal = 0;
  batchModal.skippedLabeled = 0;
  batchModal.loading = true;
  batchModal.error = "";
  batchModal.status = "";
  batchModal.statusKind = "";
  await loadBatchModalData();
}

async function copyBatchPrompt() {
  const promptField = $("#batchPrompt", el.modalRoot);
  const text = promptField ? promptField.value : batchModal.prompt;
  const copied = await copyText(text);
  const status = $("#batchCopyStatus", el.modalRoot);
  const button = $("#batchCopyBtn", el.modalRoot);
  if (copied) {
    if (status) {
      status.textContent = "Скопировано!";
      status.className = "copy-status";
    }
    if (button) {
      const original = button.textContent;
      button.textContent = "Скопировано!";
      setTimeout(() => { button.textContent = original; }, 1600);
    }
    toast("Промпт и список упражнений скопированы", "success", 2200);
  } else {
    if (status) {
      status.textContent = "Не удалось скопировать — выделите текст вручную";
      status.className = "copy-status error";
    }
    toast("Копирование не удалось. Выделите текст промпта вручную.", "error", 5000);
  }
}

async function copyText(text) {
  if (!text) return false;
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (error) {
    /* fallback ниже */
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.top = "-1000px";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  area.setSelectionRange(0, area.value.length);
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch (error) {
    copied = false;
  }
  area.remove();
  return copied;
}

async function saveBatchHints(options = {}) {
  const { optional = false } = options;
  if (!batchModal.data || !batchModal.selected) return optional;
  const field = $("#batchHintsInput", el.modalRoot);
  const text = field ? field.value : batchModal.drafts[batchDraftKey(batchModal.selected)] || "";
  if (!text.trim()) {
    if (optional) return true;
    setBatchStatus("Вставьте ответ LLM — без заголовков [row_idx] сохранять нечего.", "error");
    return false;
  }
  const batch = batchModal.selected;
  const size = batchModal.size;
  setBatchStatus("Сохраняем в кэш…", "");
  try {
    const result = await api("/api/hints", {
      method: "POST",
      body: { file: state.file, batch, size, text },
    });
    for (const [rowIdx, hint] of Object.entries(result.hints || {})) {
      state.rows = state.rows.map(row =>
        String(row.row_idx) === String(rowIdx) ? { ...row, hint } : row
      );
    }
    const localBatch = batchModal.data?.batches?.find(item => item.index === batch);
    if (localBatch) localBatch.cached_count = result.batch_cached;
    batchModal.drafts[batchDraftKey(batch)] = "";
    const extra = result.outside_batch
      ? ` Дополнительно сохранено строк вне батча: ${result.outside_batch}.`
      : "";
    batchModal.status = `Сохранено блоков: ${result.saved}. В кэше батча: ${result.batch_cached} из ${result.batch_total}.${extra}`;
    batchModal.statusKind = "ok";
    renderBatchModal();
    renderExercise();
    toast("Подсказки сохранены в локальный кэш. CSV и has_desc не изменялись.", "success", 3600);
    return true;
  } catch (error) {
    setBatchStatus(`Ошибка: ${error.message}`, "error");
    toast(`Не удалось сохранить подсказки: ${error.message}`, "error", 6000);
    return false;
  }
}

async function annotateSelectedBatch() {
  if (!batchModal.selected) return;
  const index = batchModal.selected;
  const size = batchModal.size;
  closeModal(false);
  await activateBatch(index, size);
}

async function activateBatch(index, size) {
  if (state.busy) return;
  if (!(await flushNotesFully())) return;
  if (state.dirty) {
    const proceed = await confirmDialog({
      title: "Несохранённые метки",
      message: "Перейти к батчу без сохранения текущих меток?",
      confirmText: "Перейти",
      cancelText: "Остаться",
      danger: true,
    });
    if (!proceed) return;
  }
  state.batch = { index, size };
  state.filter = "no_desc_unlabeled";
  state.search = "";
  el.searchInput.value = "";
  const list = filteredRows();
  if (list.length) {
    selectRow(list[0]);
    return;
  }
  state.currentCsvIndex = null;
  state.selected = new Set();
  state.baseSelected = new Set();
  state.dirty = false;
  state.notesDirty = false;
  renderAll();
  toast(`В батче #${index} все упражнения уже размечены`, "info", 3200);
}

async function activateDescPhase() {
  if (state.busy) return;
  if (!(await flushNotesFully())) return;
  if (state.dirty) {
    const proceed = await confirmDialog({
      title: "Несохранённые метки",
      message: "Перейти к упражнениям с Desc без сохранения текущих меток?",
      confirmText: "Перейти",
      cancelText: "Остаться",
      danger: true,
    });
    if (!proceed) return;
  }
  state.batch = null;
  state.filter = "with_desc_unlabeled";
  state.search = "";
  el.searchInput.value = "";
  const list = filteredRows();
  if (list.length) {
    selectRow(list[0]);
    toast("Этап 2: упражнения с заполненным Desc", "info", 2600);
    return;
  }
  state.currentCsvIndex = null;
  state.selected = new Set();
  state.baseSelected = new Set();
  state.dirty = false;
  state.notesDirty = false;
  renderAll();
  toast("Не осталось неразмеченных упражнений с Desc", "info", 3200);
}

async function clearBatchFilter() {
  if (!state.batch || state.busy) return;
  if (!(await flushNotesFully())) return;
  state.batch = null;
  const row = currentRow();
  if (!state.dirty && row && !rowMatches(row)) {
    const list = filteredRows();
    if (list.length) {
      selectRow(list[0]);
      return;
    }
    state.currentCsvIndex = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
    renderAll();
    return;
  }
  renderAll();
  if (state.dirty && row && !rowMatches(row)) {
    toast("Фильтр по батчу снят. Текущая строка вне фильтра — сохраните её.", "info", 3600);
  }
}

function showBatchDoneDialog(batchIndex, size) {
  if (modalCloseHandler) closeModal(false);
  const nextIndex = nextBatchWithUnlabeled(batchIndex, size);
  const batchTotal = batchRows(batchIndex, size).length;
  const nextButton = nextIndex
    ? `<button type="button" class="btn btn-primary" data-batch-done="next">Перейти к следующему батчу без Desc</button>`
    : "";
  el.modalRoot.innerHTML = `
    <div class="modal confirm batch-done" role="dialog" aria-modal="true" aria-labelledby="batchDoneTitle">
      <div class="modal-head"><h2 id="batchDoneTitle">Батч #${batchIndex} размечен</h2></div>
      <div class="confirm-body">
        <p>Все ${batchTotal} упражнений батча #${batchIndex} получили метки.
${nextIndex ? "Можно сразу перейти к следующему батчу без Desc или начать этап 2." : "Все батчи без Desc размечены — самое время перейти к упражнениям с Desc."}</p>
      </div>
      <div class="confirm-actions" style="flex-wrap:wrap">
        <button type="button" class="btn btn-ghost" data-batch-done="stay">Остаться здесь</button>
        ${nextButton}
        <button type="button" class="btn btn-ghost" data-batch-done="desc">Перейти к упражнениям с Desc</button>
      </div>
    </div>`;
  el.modalRoot.classList.remove("hidden");
  modalCloseHandler = () => {
    el.modalRoot.classList.add("hidden");
    el.modalRoot.innerHTML = "";
  };
  $$("[data-batch-done]", el.modalRoot).forEach(button => {
    button.addEventListener("click", async () => {
      const action = button.dataset.batchDone;
      closeModal(false);
      if (action === "next" && nextIndex) {
        await activateBatch(nextIndex, size);
      } else if (action === "desc") {
        await activateDescPhase();
      }
    });
  });
}

/* ------------------------------------------------------------------ */
/* Список всех упражнений                                             */
/* ------------------------------------------------------------------ */

const listModal = { query: "", filter: "all" };

function hasAnyLabelValues(row) {
  return Object.values(row.labels || {}).some(value => value === "0" || value === "1");
}

function listStatusHtml(row) {
  if (row.labeled) return `<span class="list-status done">Размечено</span>`;
  if (hasAnyLabelValues(row)) return `<span class="list-status partial">Частично</span>`;
  return `<span class="list-status none">Не размечено</span>`;
}

function listMetadataText(row) {
  const parts = [row.Type, row.BodyPart, row.Equipment, row.Level]
    .map(value => String(value ?? "").trim())
    .filter(value => value && value !== "nan");
  return parts.length ? parts.join(" · ") : "метаданные не заполнены";
}

function exerciseListRows() {
  const query = listModal.query.trim().toLowerCase();
  let rows = state.rows.slice().sort(compareRowIdx);
  if (listModal.filter === "labeled") {
    rows = rows.filter(row => row.labeled);
  } else if (listModal.filter === "unlabeled") {
    rows = rows.filter(row => !row.labeled);
  } else if (listModal.filter === "partial") {
    rows = rows.filter(row => !row.labeled && hasAnyLabelValues(row));
  }
  if (query) {
    rows = rows.filter(row => {
      const positiveNames = LABELS
        .filter(label => (row.labels || {})[label.id] === "1")
        .map(label => label.ru)
        .join(" ");
      const haystack = `${row.Title || ""} ${row.row_idx || ""} ${positiveNames}`.toLowerCase();
      return haystack.includes(query);
    });
  }
  return rows;
}

function renderExerciseListRow(row) {
  const positives = LABELS.filter(label => (row.labels || {})[label.id] === "1");
  const labelsHtml = positives.length
    ? positives.map(label => `<span class="list-label group-${label.group}" title="${escapeHtml(label.ru)} (${escapeHtml(label.id)})">${escapeHtml(label.short_ru)}</span>`).join("")
    : `<span class="list-no-labels">${row.labeled ? "все метки 0" : hasAnyLabelValues(row) ? "пока без положительных меток" : "метки не проставлены"}</span>`;
  const notesTag = String(row.annotation_notes || "").trim()
    ? `<span class="list-tag notes" title="${escapeHtml(row.annotation_notes)}">заметка</span>`
    : "";
  const descTag = rowHasDesc(row)
    ? `<span class="list-tag desc">Desc</span>`
    : `<span class="list-tag nodesc">без Desc</span>`;
  return `<button type="button" class="exercise-row" data-list-csv="${row.csv_index}" title="Открыть упражнение row_idx ${escapeHtml(row.row_idx)}">
    <span class="exercise-row-idx">#${escapeHtml(row.row_idx)}</span>
    <span class="exercise-row-main">
      <span class="exercise-row-title">${escapeHtml(row.Title || "Без названия")}</span>
      <span class="exercise-row-meta">${escapeHtml(listMetadataText(row))}</span>
      <span class="exercise-row-labels">${labelsHtml}</span>
    </span>
    <span class="exercise-row-side">
      ${listStatusHtml(row)}
      <span class="list-tags">${descTag}${notesTag}</span>
    </span>
  </button>`;
}

function renderExerciseListBody() {
  const rows = exerciseListRows();
  if (!rows.length) {
    return `<div class="list-empty">Под текущий фильтр и поиск не подходит ни одно упражнение.</div>`;
  }
  return `<div class="exercise-list">${rows.map(renderExerciseListRow).join("")}</div>`;
}

function updateExerciseListBody() {
  const body = $("#exerciseListBody", el.modalRoot);
  if (body) body.innerHTML = renderExerciseListBody();
}

function openExerciseList() {
  if (modalCloseHandler) closeModal(false);
  listModal.query = "";
  listModal.filter = "all";
  const total = state.rows.length;
  const labeled = state.rows.filter(row => row.labeled).length;
  const partial = state.rows.filter(row => !row.labeled && hasAnyLabelValues(row)).length;
  const unlabeled = total - labeled;
  const withDesc = state.rows.filter(row => rowHasDesc(row)).length;
  const filters = [
    { id: "all", label: "Все", count: total },
    { id: "labeled", label: "Размеченные", count: labeled },
    { id: "unlabeled", label: "Неразмеченные", count: unlabeled },
    { id: "partial", label: "Частично", count: partial },
  ];
  const filtersHtml = filters.map(item => `
    <button type="button" class="filter${item.id === listModal.filter ? " active" : ""}" data-list-filter="${item.id}">
      ${escapeHtml(item.label)} <span class="count">${item.count}</span>
    </button>`).join("");
  el.modalRoot.innerHTML = `
    <div class="modal exercise-list-modal" role="dialog" aria-modal="true" aria-labelledby="listTitle">
      <div class="modal-head">
        <h2 id="listTitle">Все упражнения</h2>
        <span class="row-chip">${escapeHtml(state.file)}.csv</span>
        <button type="button" class="modal-close" data-list-close aria-label="Закрыть">×</button>
      </div>
      <div class="modal-body exercise-list-body">
        <div class="list-summary">
          <div class="list-summary-item"><strong>${formatNumber(total)}</strong><span>всего</span></div>
          <div class="list-summary-item"><strong>${formatNumber(labeled)}</strong><span>размечено</span></div>
          <div class="list-summary-item"><strong>${formatNumber(unlabeled)}</strong><span>не размечено</span></div>
          <div class="list-summary-item"><strong>${formatNumber(withDesc)}</strong><span>с Desc</span></div>
          <div class="list-summary-item"><strong>${formatNumber(total - withDesc)}</strong><span>без Desc</span></div>
        </div>
        <div class="list-toolbar">
          <div class="search-wrap list-search-wrap">
            <span class="search-icon" aria-hidden="true">⌕</span>
            <input id="listSearch" type="search" autocomplete="off" spellcheck="false" placeholder="Поиск по Title, row_idx или метке…" aria-label="Поиск по упражнениям">
          </div>
          <div class="list-filters" id="listFilters" role="group" aria-label="Фильтр списка упражнений">${filtersHtml}</div>
        </div>
        <div id="exerciseListBody">${renderExerciseListBody()}</div>
      </div>
    </div>`;
  el.modalRoot.classList.remove("hidden");
  modalCloseHandler = () => {
    el.modalRoot.classList.add("hidden");
    el.modalRoot.innerHTML = "";
  };
  $("[data-list-close]", el.modalRoot).addEventListener("click", () => closeModal(false));
  $("#listSearch", el.modalRoot).addEventListener("input", event => {
    listModal.query = event.target.value;
    updateExerciseListBody();
  });
  $$("[data-list-filter]", el.modalRoot).forEach(button => {
    button.addEventListener("click", () => {
      listModal.filter = button.dataset.listFilter;
      $$("[data-list-filter]", el.modalRoot).forEach(item => {
        item.classList.toggle("active", item.dataset.listFilter === listModal.filter);
      });
      updateExerciseListBody();
    });
  });
  const search = $("#listSearch", el.modalRoot);
  if (search) search.focus();
}

async function jumpToRowFromList(csvIndex) {
  if (state.busy) return;
  closeModal(false);
  if (!(await flushNotesFully())) return;
  if (state.dirty) {
    const proceed = await confirmDialog({
      title: "Несохранённые метки",
      message: "Открыть выбранное упражнение без сохранения текущих меток?",
      confirmText: "Открыть",
      cancelText: "Остаться",
      danger: true,
    });
    if (!proceed) return;
  }
  const target = state.rows.find(row => row.csv_index === csvIndex);
  if (!target) {
    toast("Строка не найдена", "error", 2600);
    return;
  }
  state.filter = "all";
  state.batch = null;
  state.search = "";
  el.searchInput.value = "";
  selectRow(target);
  toast(`Открыто: ${target.Title || "row_idx " + target.row_idx}`, "info", 1800);
}

/* ------------------------------------------------------------------ */
/* Отрисовка                                                          */
/* ------------------------------------------------------------------ */

function buildLabelGroups() {
  el.labelGroups.innerHTML = GROUPS.map(group => `
    <div class="label-group group-${group.id}">
      <div class="group-head">
        <span class="dot"></span>
        <span>${escapeHtml(group.title)}</span>
        <span class="sub">${escapeHtml(group.subtitle || "")}</span>
      </div>
      <div class="label-grid">
        ${group.label_ids.map(labelId => {
          const label = LABEL_BY_ID[labelId];
          return `<button type="button" class="label-card" data-label="${escapeHtml(label.id)}" aria-pressed="false" title="${escapeHtml(label.definition)}">
            <div class="label-top"><span class="kbd">${escapeHtml(label.hotkey.toUpperCase())}</span><span class="check" aria-hidden="true">✓</span></div>
            <div class="label-name">${escapeHtml(label.ru)}</div>
            <div class="label-id">${escapeHtml(label.id)}</div>
            <div class="label-hint">${escapeHtml(label.short)}</div>
          </button>`;
        }).join("")}
      </div>
    </div>`).join("");
}

function renderFileTabs() {
  el.fileTabs.forEach(tab => {
    const active = tab.dataset.file === state.file;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  });
}

function renderFilterButtons() {
  el.filterButtons.forEach(button => {
    button.classList.toggle("active", button.dataset.filter === state.filter);
  });
}

function renderProgress() {
  const total = state.stats?.total ?? state.rows.length;
  const labeled = state.stats?.labeled ?? 0;
  const percent = total ? Math.round((labeled / total) * 100) : 0;
  el.progressText.innerHTML = `Размечено <strong>${formatNumber(labeled)}</strong> из <strong>${formatNumber(total)}</strong> · осталось <strong>${formatNumber(Math.max(0, total - labeled))}</strong>`;
  el.progressPct.textContent = `${percent}%`;
  el.progressFill.style.width = `${percent}%`;
  el.progressFill.parentElement.setAttribute("aria-valuenow", String(percent));
}

function renderFilterCounts() {
  const counts = state.stats?.filter_counts || {};
  el.cntUnlabeled.textContent = String(counts.unlabeled ?? 0);
  el.cntAll.textContent = String(counts.all ?? state.rows.length);
  el.cntEmptyDesc.textContent = String(counts.empty_desc ?? 0);
  el.cntNoDescUnlabeled.textContent = String(counts.no_desc_unlabeled ?? 0);
  el.cntWithDescUnlabeled.textContent = String(counts.with_desc_unlabeled ?? 0);
  el.cntWithNotes.textContent = String(counts.with_notes ?? 0);
  el.cntMulti.textContent = String(counts.multi_label ?? 0);
}

function renderBatchChip() {
  if (!state.batch) {
    el.batchChip.classList.add("hidden");
    return;
  }
  const rows = batchRows(state.batch.index, state.batch.size);
  const remaining = rows.filter(row => !row.labeled).length;
  el.batchChipText.textContent = `Батч #${state.batch.index} (осталось ${remaining}/${rows.length})`;
  el.batchChip.classList.remove("hidden");
}

function renderStatsStrip() {
  const total = state.stats?.total ?? 0;
  el.statsStrip.innerHTML = LABELS.map(label => {
    const count = state.stats?.label_counts?.[label.id] ?? 0;
    const percent = total ? (count / total) * 100 : 0;
    return `<div class="stat-item group-${label.group}" title="${escapeHtml(label.ru)}: ${count} из ${total} (${percent.toFixed(1)}%)">
      <div class="stat-top"><span class="stat-dot"></span><span class="stat-name">${escapeHtml(label.short_ru)}</span><span class="stat-count">${count}</span></div>
      <div class="stat-bar"><i style="width:${Math.min(100, percent).toFixed(2)}%"></i></div>
    </div>`;
  }).join("");
}

function renderPosition() {
  const list = filteredRows();
  const row = currentRow();
  const total = state.rows.length;
  if (!total) {
    el.positionText.textContent = "Файл пуст";
    return;
  }
  if (!list.length) {
    if (row) {
      el.positionText.innerHTML = `<span class="outside">0 совпадений</span> · текущая строка вне фильтра`;
    } else {
      el.positionText.innerHTML = `Строк по фильтру: <strong>0</strong> из <strong>${total}</strong>`;
    }
    return;
  }
  const position = list.findIndex(item => item.csv_index === state.currentCsvIndex);
  if (position === -1) {
    el.positionText.innerHTML = `Строк по фильтру: <strong>${list.length}</strong> · текущая строка вне фильтра`;
  } else {
    el.positionText.innerHTML = `Строка <strong>${position + 1}</strong> из <strong>${list.length}</strong> по фильтру · csv #${row ? row.csv_index + 1 : "—"}`;
  }
}

function renderBadges(row) {
  const badges = [];
  const add = (key, value, className) => {
    const text = String(value ?? "").trim();
    if (!text || text === "nan") return;
    badges.push(`<span class="badge ${className}" title="${escapeHtml(key)}"><span class="badge-key">${escapeHtml(key)}</span>${escapeHtml(text)}</span>`);
  };
  add("Type", row.Type, "badge-type");
  add("BodyPart", row.BodyPart, "badge-body");
  add("Equipment", row.Equipment, "badge-equip");
  add("Level", row.Level, "badge-level");
  const compound = String(row.Is_Compound ?? "").trim();
  if (compound === "1") {
    badges.push(`<span class="badge badge-compound" title="Is_Compound = 1"><span class="badge-key">Is_Compound</span>Compound</span>`);
  } else if (compound === "0") {
    badges.push(`<span class="badge badge-isolation" title="Is_Compound = 0"><span class="badge-key">Is_Compound</span>Isolation</span>`);
  } else if (compound) {
    add("Is_Compound", compound, "badge-neutral");
  }
  el.badges.innerHTML = badges.join("");
}

function renderSearchLinks(row) {
  const title = String(row.Title || "").trim();
  const equipment = String(row.Equipment || "").trim();
  const equipmentPart = equipment && equipment !== "nan" ? ` ${equipment}` : "";
  const links = [
    { className: "google", icon: "G", label: "Google Search", href: `https://www.google.com/search?q=${encodeURIComponent(`${title}${equipmentPart} exercise`)}` },
    { className: "youtube", icon: "▶", label: "YouTube", href: `https://www.youtube.com/results?search_query=${encodeURIComponent(`${title} exercise form`)}` },
    { className: "images", icon: "▦", label: "Google Images", href: `https://www.google.com/search?tbm=isch&q=${encodeURIComponent(`${title} exercise`)}` },
  ];
  el.searchLinks.innerHTML = links.map(link => `<a class="search-link ${link.className}" href="${escapeHtml(link.href)}" target="_blank" rel="noopener noreferrer"><span class="link-ico" aria-hidden="true">${link.icon}</span>${link.label}</a>`).join("");
}

function renderExercise() {
  const row = currentRow();
  if (!row) {
    el.title.textContent = "—";
    el.rowIdxChip.textContent = "row_idx —";
    el.badges.innerHTML = "";
    el.descText.textContent = "";
    el.descText.classList.add("hidden");
    el.translationBlock.classList.add("hidden");
    el.translationText.textContent = "";
    el.emptyDesc.classList.add("hidden");
    el.hintBlock.classList.add("hidden");
    el.hintText.textContent = "";
    el.notes.value = "";
    el.notes.disabled = true;
    state.renderedCsvIndex = null;
    setNotesStatus("");
    return;
  }

  const sameRow = state.renderedCsvIndex === row.csv_index;
  el.notes.disabled = false;
  el.title.textContent = row.Title || "Без названия";
  el.rowIdxChip.textContent = `row_idx ${row.row_idx}`;
  renderBadges(row);

  const description = String(row.Desc || "").trim();
  if (description) {
    el.descText.textContent = row.Desc;
    el.descText.classList.remove("hidden");
    el.emptyDesc.classList.add("hidden");
  } else {
    el.descText.textContent = "";
    el.descText.classList.add("hidden");
    el.emptyDesc.classList.remove("hidden");
    renderSearchLinks(row);
  }

  const translation = String(row.desc_translation || "").trim();
  if (description && translation) {
    el.translationText.textContent = translation;
    el.translationBlock.classList.remove("hidden");
  } else {
    el.translationText.textContent = "";
    el.translationBlock.classList.add("hidden");
  }

  const hint = String(row.hint || "").trim();
  if (!rowHasDesc(row) && hint) {
    el.hintText.textContent = hint;
    el.hintBlock.classList.remove("hidden");
  } else {
    el.hintText.textContent = "";
    el.hintBlock.classList.add("hidden");
  }

  if (!sameRow || !state.notesDirty) {
    el.notes.value = row.annotation_notes || "";
    setNotesStatus(row.annotation_notes ? "Сохранено" : "Пусто", row.annotation_notes ? "saved" : "");
  }
  state.renderedCsvIndex = row.csv_index;
}

function updateLabelSelection() {
  $$(".label-card", el.labelGroups).forEach(card => {
    const selected = state.selected.has(card.dataset.label);
    card.classList.toggle("selected", selected);
    card.setAttribute("aria-pressed", selected ? "true" : "false");
  });
  el.selectedCount.textContent = String(state.selected.size);
  if (state.selected.size > 4) {
    el.maxHint.textContent = "· больше 4 — проверьте, не описываете ли мышцы";
    el.maxHint.classList.add("warn");
  } else {
    el.maxHint.textContent = "· рекомендуется 1–4";
    el.maxHint.classList.remove("warn");
  }
  el.dirtyFlag.classList.toggle("visible", state.dirty);
}

function renderEmptyState() {
  const list = filteredRows();
  const row = currentRow();
  if (!state.rows.length) {
    el.emptyState.classList.remove("hidden");
    el.emptyState.innerHTML = `<div><div class="empty-emoji">📄</div><h2>Файл пуст</h2><p>В выбранном CSV нет строк.</p></div>`;
    return;
  }
  if (!list.length && !row) {
    if (state.batch && !state.search.trim()) {
      const nextIndex = nextBatchWithUnlabeled(state.batch.index, state.batch.size);
      const nextButton = nextIndex
        ? `<button type="button" class="btn btn-primary" data-empty-action="next-batch">Следующий батч без Desc</button>`
        : "";
      el.emptyState.classList.remove("hidden");
      el.emptyState.innerHTML = `<div><div class="empty-emoji">✅</div><h2>Батч #${state.batch.index} размечен</h2><p>В этом батче больше нет неразмеченных упражнений. Можно перейти к следующему батчу без Desc или начать этап 2 — упражнения с Desc.</p><div class="search-links" style="justify-content:center">${nextButton}<button type="button" class="btn btn-ghost" data-empty-action="desc">Перейти к упражнениям с Desc</button></div></div>`;
      return;
    }
    const done = state.stats && state.stats.unlabeled === 0 && state.filter === "unlabeled" && !state.search.trim();
    el.emptyState.classList.remove("hidden");
    el.emptyState.innerHTML = done
      ? `<div><div class="empty-emoji">🎉</div><h2>Все строки размечены</h2><p>В файле больше нет неразмеченных строк. Переключитесь на «Все», чтобы проверить результат.</p><button type="button" class="btn btn-ghost" data-empty-action="all">Показать все строки</button></div>`
      : `<div><div class="empty-emoji">🔎</div><h2>Ничего не найдено</h2><p>Под текущий фильтр и поиск не подходит ни одна строка.</p><button type="button" class="btn btn-ghost" data-empty-action="reset">Сбросить фильтры</button></div>`;
    return;
  }
  el.emptyState.classList.add("hidden");
}

function updateButtons() {
  const row = currentRow();
  const list = filteredRows();
  el.prevBtn.disabled = state.busy || !list.length;
  el.nextBtn.disabled = state.busy || !list.length;
  el.saveBtn.disabled = state.busy || !row;
  el.resetBtn.disabled = state.busy || !row;
  el.notes.disabled = state.busy || !row;
  el.saveBtn.innerHTML = state.busy
    ? escapeHtml(state.busyLabel || "Подождите…")
    : `Сохранить и далее <span class="kbd">Enter</span>`;
}

function renderAll() {
  if (state.currentCsvIndex !== null && !state.rows.some(row => row.csv_index === state.currentCsvIndex)) {
    state.currentCsvIndex = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
  }
  if (state.currentCsvIndex === null && state.rows.length) {
    const list = filteredRows();
    if (list.length) {
      const first = list[0];
      state.currentCsvIndex = first.csv_index;
      state.selected = new Set(Object.entries(first.labels || {}).filter(([, value]) => value === "1").map(([key]) => key));
      state.baseSelected = new Set(state.selected);
      state.dirty = false;
      state.notesDirty = false;
    }
  }
  renderFileTabs();
  renderFilterButtons();
  renderBatchChip();
  renderProgress();
  renderFilterCounts();
  renderStatsStrip();
  renderPosition();
  renderExercise();
  updateLabelSelection();
  renderEmptyState();
  updateButtons();
}

function selectRow(row, options = {}) {
  if (!row) {
    state.currentCsvIndex = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
    if (options.render !== false) renderAll();
    return;
  }
  state.currentCsvIndex = row.csv_index;
  state.selected = new Set(Object.entries(row.labels || {}).filter(([, value]) => value === "1").map(([key]) => key));
  state.baseSelected = new Set(state.selected);
  state.dirty = false;
  state.notesDirty = false;
  if (options.render !== false) renderAll();
  if (options.scroll !== false) el.exercisePanel.scrollTop = 0;
}

function applyRowUpdate(updatedRow, stats) {
  state.rows = state.rows.map(row => row.csv_index === updatedRow.csv_index ? updatedRow : row);
  if (stats) state.stats = stats;
}

function applyStats(stats) {
  if (stats) state.stats = stats;
  renderBatchChip();
  renderProgress();
  renderFilterCounts();
  renderStatsStrip();
  renderPosition();
  updateButtons();
}

/* ------------------------------------------------------------------ */
/* Действия                                                           */
/* ------------------------------------------------------------------ */

let notesFlushPromise = null;

async function flushNotes() {
  if (notesFlushPromise) return notesFlushPromise;
  if (!state.notesDirty) return true;
  const row = currentRow();
  if (!row) return true;
  const sentNotes = el.notes.value;
  notesFlushPromise = (async () => {
    try {
      const result = await api("/api/notes", {
        method: "POST",
        body: {
          file: state.file,
          csv_index: row.csv_index,
          row_idx: row.row_idx,
          notes: sentNotes,
        },
      });
      applyRowUpdate(result.row, result.stats);
      applyStats(result.stats);
      if (state.currentCsvIndex === row.csv_index && el.notes.value === sentNotes) {
        state.notesDirty = false;
        setNotesStatus(sentNotes ? "Сохранено" : "Пусто", sentNotes ? "saved" : "");
      }
      return true;
    } catch (error) {
      setNotesStatus("Ошибка сохранения", "error");
      toast(`Не удалось сохранить заметку: ${error.message}`, "error", 5000);
      return false;
    } finally {
      notesFlushPromise = null;
    }
  })();
  return notesFlushPromise;
}

async function flushNotesFully() {
  if (!(await flushNotes())) return false;
  if (state.notesDirty) {
    if (!(await flushNotes())) return false;
  }
  return true;
}

function toggleLabel(labelId) {
  if (state.busy || !currentRow()) return;
  if (state.selected.has(labelId)) {
    state.selected.delete(labelId);
  } else {
    state.selected.add(labelId);
  }
  state.dirty = !setsEqual(state.selected, state.baseSelected);
  updateLabelSelection();
  updateButtons();
}

function setSearch(value) {
  state.search = value;
  const row = currentRow();
  if (!state.dirty && !state.notesDirty && row && !rowMatches(row)) {
    const list = filteredRows();
    if (list.length) {
      selectRow(list[0]);
      return;
    }
    state.currentCsvIndex = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
  }
  renderAll();
}

async function setFilter(filter) {
  if (state.filter === filter || state.busy) return;
  if (!(await flushNotesFully())) return;
  state.filter = filter;
  if (filter === "with_desc_unlabeled") state.batch = null;
  const row = currentRow();
  if (!state.dirty && row && !rowMatches(row)) {
    const list = filteredRows();
    if (list.length) {
      selectRow(list[0]);
      return;
    }
    state.currentCsvIndex = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
  }
  renderAll();
  if (state.dirty && row && !rowMatches(row)) {
    toast("Текущая строка вне фильтра. Сохраните её или перейдите к другой.", "info", 4200);
  }
}

async function loadData() {
  setBusy(true, "Загрузка…");
  try {
    const data = await api(`/api/data?file=${encodeURIComponent(state.file)}`);
    state.rows = data.rows;
    state.stats = data.stats;
    state.currentCsvIndex = null;
    state.batch = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
    state.renderedCsvIndex = null;
    renderAll();
    return true;
  } catch (error) {
    toast(`Не удалось загрузить ${state.file}: ${error.message}`, "error", 6000);
    return false;
  } finally {
    setBusy(false);
  }
}

async function switchFile(file) {
  if (file === state.file || state.busy) return;
  if (!(await flushNotesFully())) return;
  if (state.dirty) {
    const proceed = await confirmDialog({
      title: "Несохранённые метки",
      message: "В текущей строке есть несохранённые метки. Переключить файл и потерять изменения?",
      confirmText: "Переключить",
      cancelText: "Остаться",
      danger: true,
    });
    if (!proceed) return;
  }
  const previousFile = state.file;
  state.file = file;
  state.currentCsvIndex = null;
  state.selected = new Set();
  state.baseSelected = new Set();
  state.dirty = false;
  state.notesDirty = false;
  state.renderedCsvIndex = null;
  renderFileTabs();
  const loaded = await loadData();
  if (!loaded) {
    state.file = previousFile;
    renderAll();
  }
}

async function navigate(delta) {
  if (state.busy) return;
  if (!(await flushNotesFully())) return;
  if (state.dirty) {
    const proceed = await confirmDialog({
      title: "Несохранённые метки",
      message: "Перейти к другой строке без сохранения текущих меток?",
      confirmText: "Перейти без сохранения",
      cancelText: "Остаться",
      danger: true,
    });
    if (!proceed) return;
  }
  const list = filteredRows();
  if (!list.length) {
    toast("По текущему фильтру нет строк", "info", 2600);
    return;
  }
  let position = list.findIndex(row => row.csv_index === state.currentCsvIndex);
  if (position === -1) position = delta > 0 ? -1 : 0;
  let nextPosition = position + delta;
  if (nextPosition < 0) nextPosition = list.length - 1;
  if (nextPosition >= list.length) nextPosition = 0;
  selectRow(list[nextPosition]);
}

function goToNextUnlabeled(fromRow) {
  if (!fromRow) return;
  if (state.batch) {
    const members = batchRows(state.batch.index, state.batch.size).filter(row => !row.labeled);
    if (!members.length) return;
    const next = members.find(row => compareRowIdx(row, fromRow) > 0) || members[0];
    selectRow(next);
    return;
  }
  const index = state.rows.findIndex(row => row.csv_index === fromRow.csv_index);
  if (index === -1) return;
  let next = null;
  for (let step = 1; step <= state.rows.length; step++) {
    const candidate = state.rows[(index + step) % state.rows.length];
    if (!candidate.labeled) {
      next = candidate;
      break;
    }
  }
  if (!next) {
    state.currentCsvIndex = null;
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
    toast("Все строки размечены 🎉", "success", 4200);
    renderAll();
    return;
  }
  if (!rowMatches(next)) {
    state.filter = "unlabeled";
    const query = state.search.trim().toLowerCase();
    if (query && !`${next.Title || ""} ${next.row_idx || ""}`.toLowerCase().includes(query)) {
      state.search = "";
      el.searchInput.value = "";
    }
    renderFilterButtons();
    renderFilterCounts();
    toast("Переключено на «Только неразмеченные»", "info", 2600);
  }
  selectRow(next);
}

async function saveAndNext() {
  if (state.busy) return;
  const row = currentRow();
  if (!row) {
    toast("Нет выбранной строки", "info", 2400);
    return;
  }
  if (!(await flushNotesFully())) return;
  if (state.selected.size === 0) {
    const proceed = await confirmDialog({
      title: "Нет выбранных меток",
      message: "По гайду минимум одна метка обязательна. Сохранить строку со всеми нулями?\n\nЛучше выбрать хотя бы одну метку или нажать «Сбросить строку», чтобы отложить упражнение.",
      confirmText: "Сохранить без меток",
      cancelText: "Вернуться к меткам",
      danger: true,
    });
    if (!proceed) return;
  }
  const notes = el.notes.value;
  const batchAtSave = state.batch ? { ...state.batch } : null;
  let completedBatch = null;
  setBusy(true, "Сохраняем…");
  try {
    const result = await api("/api/save", {
      method: "POST",
      body: {
        file: state.file,
        csv_index: row.csv_index,
        row_idx: row.row_idx,
        labels: Array.from(state.selected),
        notes,
      },
    });
    applyRowUpdate(result.row, result.stats);
    state.baseSelected = new Set(state.selected);
    state.dirty = false;
    state.notesDirty = false;
    setNotesStatus(notes ? "Сохранено" : "Пусто", notes ? "saved" : "");
    applyStats(result.stats);
    toast(`Сохранено: ${row.Title || "строка " + row.row_idx}`, "success", 2200);
    if (batchAtSave) {
      const rowBatch = batchIndexOfRow(result.row, batchAtSave.size);
      if (rowBatch === batchAtSave.index && batchRemaining(batchAtSave.index, batchAtSave.size) === 0) {
        completedBatch = batchAtSave;
      }
    }
    if (!completedBatch) goToNextUnlabeled(result.row);
  } catch (error) {
    toast(`Ошибка сохранения: ${error.message}`, "error", 6000);
  } finally {
    setBusy(false);
    if (completedBatch) {
      showBatchDoneDialog(completedBatch.index, completedBatch.size);
    }
  }
}

async function resetRow() {
  if (state.busy) return;
  const row = currentRow();
  if (!row) return;
  if (!(await flushNotesFully())) return;
  const hasAnyLabels = Object.values(row.labels || {}).some(value => value === "0" || value === "1") || state.selected.size > 0;
  if (hasAnyLabels) {
    const proceed = await confirmDialog({
      title: "Сбросить строку?",
      message: "Все 14 меток станут пустыми. Строка снова попадёт в «Только неразмеченные». Заметки сохранятся.",
      confirmText: "Сбросить",
      cancelText: "Отмена",
      danger: true,
    });
    if (!proceed) return;
  }
  setBusy(true, "Сбрасываем…");
  try {
    const result = await api("/api/reset", {
      method: "POST",
      body: {
        file: state.file,
        csv_index: row.csv_index,
        row_idx: row.row_idx,
        notes: el.notes.value,
      },
    });
    applyRowUpdate(result.row, result.stats);
    state.selected = new Set();
    state.baseSelected = new Set();
    state.dirty = false;
    state.notesDirty = false;
    setNotesStatus(el.notes.value ? "Сохранено" : "Пусто", el.notes.value ? "saved" : "");
    renderAll();
    toast("Строка сброшена — метки пустые", "info", 2600);
  } catch (error) {
    toast(`Ошибка сброса: ${error.message}`, "error", 6000);
  } finally {
    setBusy(false);
  }
}

function insertConf(text) {
  if (!currentRow() || state.busy) return;
  const current = el.notes.value;
  const needsSpace = current && !/\s$/.test(current) ? " " : "";
  el.notes.value = `${current}${needsSpace}${text}`;
  state.notesDirty = true;
  setNotesStatus("Не сохранено · сохраню при переходе", "dirty");
  el.notes.focus();
}

function onNotesInput() {
  if (!currentRow()) return;
  state.notesDirty = true;
  setNotesStatus("Не сохранено · сохраню при переходе", "dirty");
}

/* ------------------------------------------------------------------ */
/* События                                                            */
/* ------------------------------------------------------------------ */

el.fileTabs.forEach(tab => {
  tab.addEventListener("click", () => switchFile(tab.dataset.file));
});

el.filterButtons.forEach(button => {
  button.addEventListener("click", () => setFilter(button.dataset.filter));
});

el.searchInput.addEventListener("input", event => setSearch(event.target.value));

el.cheatBtn.addEventListener("click", openCheatSheet);
el.cheatBtn2.addEventListener("click", openCheatSheet);
el.batchBtn.addEventListener("click", openBatchModal);
el.listBtn.addEventListener("click", openExerciseList);
el.batchChipReset.addEventListener("click", clearBatchFilter);

el.prevBtn.addEventListener("click", () => navigate(-1));
el.nextBtn.addEventListener("click", () => navigate(1));
el.saveBtn.addEventListener("click", saveAndNext);
el.resetBtn.addEventListener("click", resetRow);

el.labelGroups.addEventListener("click", event => {
  const card = event.target.closest(".label-card");
  if (!card) return;
  toggleLabel(card.dataset.label);
});

el.notes.addEventListener("input", onNotesInput);
el.notes.addEventListener("blur", () => {
  flushNotesFully();
});
el.notes.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    saveAndNext();
  }
});

$$(".conf-chip").forEach(button => {
  button.addEventListener("click", () => insertConf(button.dataset.conf));
});

el.emptyState.addEventListener("click", event => {
  const button = event.target.closest("[data-empty-action]");
  if (!button) return;
  const action = button.dataset.emptyAction;
  if (action === "all") {
    setFilter("all");
  } else if (action === "next-batch") {
    if (!state.batch) return;
    const next = nextBatchWithUnlabeled(state.batch.index, state.batch.size);
    if (next) {
      activateBatch(next, state.batch.size);
    } else {
      toast("Все батчи без Desc размечены", "info", 3200);
    }
  } else if (action === "desc") {
    activateDescPhase();
  } else {
    state.search = "";
    el.searchInput.value = "";
    setFilter("unlabeled");
  }
});

el.modalRoot.addEventListener("click", event => {
  if (event.target === el.modalRoot) closeModal(false);
});

el.modalRoot.addEventListener("click", event => {
  const rowButton = event.target.closest("[data-list-csv]");
  if (!rowButton) return;
  jumpToRowFromList(Number(rowButton.dataset.listCsv));
});

document.addEventListener("keydown", event => {
  if (modalCloseHandler) {
    if (event.key === "Escape") {
      event.preventDefault();
      closeModal(false);
    } else if (event.key === "Enter" && $(".modal.confirm", el.modalRoot)) {
      event.preventDefault();
      closeModal(true);
    }
    return;
  }

  const active = document.activeElement;
  const isTextInput = active && (
    active.tagName === "INPUT" ||
    active.tagName === "TEXTAREA" ||
    active.tagName === "SELECT" ||
    active.isContentEditable
  );
  if (isTextInput) return;
  if (event.ctrlKey || event.metaKey || event.altKey) return;

  const key = event.key;
  if (key === "Enter") {
    event.preventDefault();
    saveAndNext();
    return;
  }
  if (key === "ArrowLeft") {
    event.preventDefault();
    navigate(-1);
    return;
  }
  if (key === "ArrowRight") {
    event.preventDefault();
    navigate(1);
    return;
  }
  if (key === "Escape") return;

  let normalized = key.toLowerCase();
  if (HOTKEY_ALIASES[normalized]) normalized = HOTKEY_ALIASES[normalized];
  if (normalized === "n") {
    event.preventDefault();
    el.notes.focus();
    const notesLength = el.notes.value.length;
    el.notes.setSelectionRange(notesLength, notesLength);
    return;
  }
  const labelId = HOTKEY_TO_LABEL[normalized];
  if (labelId) {
    event.preventDefault();
    toggleLabel(labelId);
  }
});

window.addEventListener("beforeunload", event => {
  if (state.dirty || state.notesDirty) {
    event.preventDefault();
    event.returnValue = "";
  }
});

/* ------------------------------------------------------------------ */
/* Старт                                                              */
/* ------------------------------------------------------------------ */

buildLabelGroups();
renderAll();
loadData();


</script>
</body>
</html>


"""


def _json_for_script(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def _render_html() -> str:
    html = HTML_TEMPLATE
    replacements = {
        "__LABELS_JSON__": _json_for_script(LABELS),
        "__GROUPS_JSON__": _json_for_script(GROUPS),
        "__RULES_JSON__": _json_for_script(GENERAL_RULES),
        "__EDGE_CASES_JSON__": _json_for_script(EDGE_CASES),
    }
    for token, value in replacements.items():
        html = html.replace(token, value)
    return html


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_startup_backups()
    print(f"[data] splits: {DATA_DIR}")
    print(f"[data] backups: {BACKUP_DIR}")
    yield


app = FastAPI(title="Gold Annotation App", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_render_html())


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/data")
def api_data(file: str = "gold_dev") -> dict[str, Any]:
    with _lock:
        df = _load_df(file)
        hints = _load_hints(file)
        translations = _load_desc_translations(file)
        return {
            "file": file,
            "filename": FILES[file].name,
            "columns": [str(column) for column in df.columns],
            "rows": [_row_payload(df, index, hints, translations) for index in range(len(df))],
            "stats": _compute_stats(df),
        }


@app.post("/api/save")
def api_save(payload: SavePayload) -> dict[str, Any]:
    unknown = sorted(set(payload.labels) - set(LABEL_IDS))
    if unknown:
        raise HTTPException(status_code=400, detail=f"Неизвестные метки: {', '.join(unknown)}")
    selected = set(payload.labels)
    with _lock:
        df = _load_df(payload.file)
        hints = _load_hints(payload.file)
        translations = _load_desc_translations(payload.file)
        _validate_row(df, payload.csv_index, payload.row_idx)
        for label_id in LABEL_IDS:
            df.at[payload.csv_index, label_id] = "1" if label_id in selected else "0"
        if payload.notes is not None:
            df.at[payload.csv_index, "annotation_notes"] = payload.notes
        _atomic_write(df, payload.file)
        return {
            "row": _row_payload(df, payload.csv_index, hints, translations),
            "stats": _compute_stats(df),
        }


@app.post("/api/reset")
def api_reset(payload: ResetPayload) -> dict[str, Any]:
    with _lock:
        df = _load_df(payload.file)
        hints = _load_hints(payload.file)
        translations = _load_desc_translations(payload.file)
        _validate_row(df, payload.csv_index, payload.row_idx)
        for label_id in LABEL_IDS:
            df.at[payload.csv_index, label_id] = ""
        if payload.notes is not None:
            df.at[payload.csv_index, "annotation_notes"] = payload.notes
        _atomic_write(df, payload.file)
        return {
            "row": _row_payload(df, payload.csv_index, hints, translations),
            "stats": _compute_stats(df),
        }


@app.post("/api/notes")
def api_notes(payload: NotesPayload) -> dict[str, Any]:
    with _lock:
        df = _load_df(payload.file)
        hints = _load_hints(payload.file)
        translations = _load_desc_translations(payload.file)
        _validate_row(df, payload.csv_index, payload.row_idx)
        df.at[payload.csv_index, "annotation_notes"] = payload.notes
        _atomic_write(df, payload.file)
        return {
            "row": _row_payload(df, payload.csv_index, hints, translations),
            "stats": _compute_stats(df),
        }


@app.get("/api/batches")
def api_batches(file: str = "gold_dev", size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    size = _validate_batch_size(size)
    with _lock:
        df = _load_df(file)
        hints = _load_hints(file)
        batches = _batch_definitions(df, size)
        return {
            "file": file,
            "filename": FILES[file].name,
            "size": size,
            "total_no_desc": sum(batch["row_count"] for batch in batches),
            "total_batches": len(batches),
            "cache_total": len(hints),
            "batches": [
                {
                    "index": batch["index"],
                    "row_count": batch["row_count"],
                    "labeled_count": batch["labeled_count"],
                    "unlabeled_count": batch["unlabeled_count"],
                    "cached_count": sum(
                        1
                        for index in batch["rows"]
                        if _row_idx_key(df.at[index, "row_idx"]) in hints
                    ),
                    "rows": [_batch_row_payload(df, index, hints) for index in batch["rows"]],
                }
                for batch in batches
            ],
        }


@app.get("/api/batches/prompt")
def api_batch_prompt(
    file: str = "gold_dev",
    size: int = DEFAULT_BATCH_SIZE,
    batch: int = 1,
    skip_labeled: bool = True,
) -> dict[str, Any]:
    size = _validate_batch_size(size)
    with _lock:
        df = _load_df(file)
        batches = _batch_definitions(df, size)
        if batch < 1 or batch > len(batches):
            raise HTTPException(status_code=404, detail=f"Батч {batch} не найден (всего {len(batches)})")
        definition = batches[batch - 1]
        indices = [
            index
            for index in definition["rows"]
            if not (skip_labeled and _row_is_labeled(df, index))
        ]
        return {
            "file": file,
            "batch": batch,
            "size": size,
            "row_count": len(indices),
            "batch_row_count": definition["row_count"],
            "skipped_labeled": definition["row_count"] - len(indices),
            "prompt": _build_batch_prompt(df, indices),
        }


@app.post("/api/hints")
def api_hints(payload: HintsPayload) -> dict[str, Any]:
    """Сохраняет ответ LLM только в llm_hints_{split}.json.

    Здесь принципиально нет записи в CSV: Desc и has_desc остаются неизменными.
    """
    size = _validate_batch_size(payload.size)
    with _lock:
        df = _load_df(payload.file)
        batches = _batch_definitions(df, size)
        if payload.batch < 1 or payload.batch > len(batches):
            raise HTTPException(
                status_code=404,
                detail=f"Батч {payload.batch} не найден (всего {len(batches)})",
            )
        definition = batches[payload.batch - 1]
        valid_row_idxs = {
            _row_idx_key(df.at[index, "row_idx"]) for index in range(len(df))
        }
        parsed = _parse_llm_hints(payload.text, valid_row_idxs)
        if not parsed:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Не удалось найти ни одного блока с row_idx. "
                    "Ожидаются заголовки вида [123], [row_idx=123], **[123]** или 1. [123]."
                ),
            )
        hints = _load_hints(payload.file)
        saved_at = datetime.now().isoformat(timespec="seconds")
        for row_idx, text in parsed.items():
            hints[row_idx] = {
                "text": text,
                "batch": payload.batch,
                "batch_size": size,
                "saved_at": saved_at,
            }
        _write_hints(payload.file, hints)
        batch_keys = {_row_idx_key(df.at[index, "row_idx"]) for index in definition["rows"]}
        return {
            "file": payload.file,
            "batch": payload.batch,
            "size": size,
            "saved": len(parsed),
            "saved_row_idxs": sorted(parsed, key=lambda value: (not value.isdigit(), value)),
            "batch_cached": sum(1 for key in batch_keys if key in hints),
            "batch_total": definition["row_count"],
            "outside_batch": sum(1 for key in parsed if key not in batch_keys),
            "cache_total": len(hints),
            "hints": {key: hints[key]["text"] for key in parsed},
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальная разметка gold_dev / gold_test")
    parser.add_argument("--host", default="127.0.0.1", help="Хост (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Порт (по умолчанию 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    args = parser.parse_args()

    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{display_host}:{args.port}"
    print("=" * 64)
    print("Gold Annotation App")
    print(f"Откройте: {url}")
    print("Остановка: Ctrl+C")
    print("=" * 64)

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
