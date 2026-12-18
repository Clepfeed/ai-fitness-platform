"""Схема интеграции модуля классификации паттернов в AI Fitness.

Рисунок без заголовка, в градациях серого — подходит для чёрно-белой печати.
Выход: research/artifacts/figures/fig_integration_architecture.{png,svg,pdf}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "research" / "artifacts" / "figures"
OUT_STEM = OUT_DIR / "fig_integration_architecture"

# --- палитра: только оттенки серого -----------------------------------------
INK = "#1a1a1a"
SOFT = "#3f3f3f"
MUTED = "#5f5f5f"
LINE = "#2b2b2b"

FILL_LAYER = "#f3f3f3"
FILL_CLIENT = "#e4e4e4"
FILL_COMPONENT = "#ffffff"
FILL_EMPHASIS = "#d9d9d9"
FILL_TABLE = "#f7f7f7"
FILL_HEADER = "#dcdcdc"

# --- шрифт -------------------------------------------------------------------
def _resolve_font_family() -> str:
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    for family in ("Segoe UI", "DejaVu Sans", "Liberation Sans", "Arial"):
        if family in available:
            return family
    return "DejaVu Sans"


FONT_FAMILY = _resolve_font_family()

plt.rcParams.update(
    {
        "font.family": FONT_FAMILY,
        "font.size": 7.4,
        "text.color": INK,
        "axes.edgecolor": LINE,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    }
)

W, H = 120.0, 96.0
FIG_W, FIG_H = 8.0, 6.4

fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str | None,
    lines: list[str] = (),
    *,
    fill: str = FILL_COMPONENT,
    edge: str = LINE,
    lw: float = 1.0,
    dashed: bool = False,
    title_size: float = 8.8,
    body_size: float = 7.2,
    title_color: str = INK,
    body_color: str = SOFT,
    pad: float = 1.2,
    line_gap: float = 2.05,
    title_gap: float = 2.3,
    align: str = "left",
    radius: float = 0.7,
    zorder: int = 3,
    header: bool = False,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=(0, (4.0, 2.4)) if dashed else "solid",
        zorder=zorder,
    )
    ax.add_patch(patch)

    tx = x + pad if align == "left" else x + w / 2
    ha = "left" if align == "left" else "center"
    ty = y + h - pad

    if title:
        ax.text(
            tx,
            ty,
            title,
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            ha=ha,
            va="top",
            zorder=zorder + 1,
        )
        ty -= title_gap
        if header:
            ax.plot(
                [x + pad, x + w - pad],
                [ty + 0.55, ty + 0.55],
                color=edge,
                lw=0.8,
                zorder=zorder + 1,
            )
            ty -= 0.55

    for line in lines:
        ax.text(
            tx,
            ty,
            line,
            fontsize=body_size,
            color=body_color,
            ha=ha,
            va="top",
            zorder=zorder + 1,
        )
        ty -= line_gap


def arrow(
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    dashed: bool = False,
    both: bool = False,
    color: str = LINE,
    lw: float = 1.0,
    scale: float = 9.0,
    zorder: float = 2,
) -> None:
    patch = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="<|-|>" if both else "-|>",
        mutation_scale=scale,
        linewidth=lw,
        color=color,
        linestyle=(0, (4.0, 2.4)) if dashed else "solid",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(patch)


def label(
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "center",
    va: str = "center",
    size: float = 6.7,
    color: str = MUTED,
    boxed: bool = True,
    zorder: float = 5,
) -> None:
    bbox = (
        dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none")
        if boxed
        else None
    )
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        ha=ha,
        va=va,
        bbox=bbox,
        zorder=zorder,
    )


# =============================================================================
# Контейнеры слоёв
# =============================================================================
# FastAPI
ax.add_patch(
    FancyBboxPatch(
        (2, 38),
        116,
        44,
        boxstyle="round,pad=0,rounding_size=1.0",
        facecolor=FILL_LAYER,
        edgecolor="#6a6a6a",
        linewidth=0.9,
        zorder=0,
    )
)
ax.text(5, 80.4, "FastAPI  ·  backend", fontsize=9.0, fontweight="bold",
        color=INK, ha="left", va="top", zorder=1)

# PostgreSQL
ax.add_patch(
    FancyBboxPatch(
        (2, 2),
        116,
        15,
        boxstyle="round,pad=0,rounding_size=1.0",
        facecolor=FILL_LAYER,
        edgecolor="#6a6a6a",
        linewidth=0.9,
        zorder=0,
    )
)
ax.text(5, 15.6, "PostgreSQL", fontsize=9.0, fontweight="bold",
        color=INK, ha="left", va="top", zorder=1)

# =============================================================================
# Клиенты
# =============================================================================
box(
    30, 84, 38, 10,
    "react-admin",
    ["панель администратора", "CRUD упражнений,", "ручная правка паттернов"],
    fill=FILL_CLIENT, edge="#333333", title_size=9.2, body_size=7.0,
)
box(
    74, 84, 38, 10,
    "Next.js",
    ["клиентское приложение", "подбор тренировок,", "профиль пользователя"],
    fill=FILL_CLIENT, edge="#333333", title_size=9.2, body_size=7.0,
)

# =============================================================================
# Роутеры
# =============================================================================
box(
    31, 67, 37, 10,
    "POST /api/admin/exercises",
    ["создание / правка упражнения", "/{id}/reclassify — переклассификация"],
    title_size=8.4, body_size=6.9,
)
box(
    74, 67, 38, 10,
    "POST /api/workouts/generate",
    ["подбор плана по предпочтениям", "preferred_patterns → TemplateEngine"],
    title_size=8.4, body_size=6.9,
)

# =============================================================================
# Сервисы
# =============================================================================
box(
    31, 42, 37, 18,
    "MovementPatternClassifier",
    [
        "TF-IDF + LogReg (OvR) · Enriched · v1",
        "вход: Title + desc_effective",
        "sigmoid → пороги t_k (14 меток)",
        "pattern, confidence, model_version",
        "min_one_label → argmax-fallback",
    ],
    fill=FILL_EMPHASIS, edge="#111111", lw=1.5,
    title_size=9.0, body_size=6.9, line_gap=2.15,
)

box(
    72, 42, 24, 18,
    "DataBridge",
    [
        "get_exercises_dataframe()",
        "SELECT + JOIN",
        "→ DataFrame + кэш",
        "инвалидация при записи",
        "Movement_Patterns,",
        "_Details (confidence)",
    ],
    title_size=8.6, body_size=6.6, line_gap=2.05,
)

box(
    100, 42, 18, 18,
    "TemplateEngine",
    [
        "generate_workout()",
        "вход: DataFrame",
        "баланс паттернов",
        "compound / isolation",
        "cool-down",
        "preferred_patterns",
    ],
    title_size=8.6, body_size=6.4, line_gap=2.05,
)

# =============================================================================
# Старт приложения и артефакт
# =============================================================================
box(
    4, 47, 24, 14,
    "lifespan (app.main)",
    [
        "init_classifier()",
        "joblib.load + пороги t_k",
        "warmup()",
        "app.state.movement_classifier",
        "(singleton)",
    ],
    dashed=False, title_size=8.4, body_size=6.6,
    line_gap=1.95, title_gap=2.2,
)

box(
    4, 64, 24, 9,
    "Артефакт Этапа 5",
    [
        "baseline_tfidf.joblib",
        "baseline_tfidf_meta.json",
        "→ backend/ml_models/",
    ],
    dashed=True, fill="#fafafa", edge="#555555",
    title_size=7.8, body_size=6.4, line_gap=1.8, title_gap=2.0,
)

# =============================================================================
# Офлайн-скрипт
# =============================================================================
box(
    31, 22, 27, 14,
    "scripts/populate_patterns.py",
    [
        "CSV → exercises.desc_source",
        "classify_batch(..., 256)",
        "upsert паттернов",
        "2909 упражнений",
    ],
    dashed=True, fill="#fafafa", edge="#555555",
    title_size=7.7, body_size=6.5, line_gap=1.95, title_gap=2.1,
)

# =============================================================================
# Легенда
# =============================================================================
box(
    4, 22, 24, 14,
    "Обозначения",
    [],
    fill="#ffffff", edge="#7a7a7a", lw=0.8,
    title_size=7.8, title_gap=2.0,
)
# синхронный вызов
ax.plot([6.0, 11.5], [31.6, 31.6], color=LINE, lw=1.0, zorder=4)
ax.add_patch(FancyArrowPatch((11.5, 31.6), (12.4, 31.6), arrowstyle="-|>",
                             mutation_scale=8, color=LINE, lw=1.0, zorder=4))
ax.text(13.2, 31.6, "синхронный вызов", fontsize=6.3, color=SOFT, ha="left",
        va="center", zorder=4)
# загрузка / офлайн
ax.plot([6.0, 11.5], [28.9, 28.9], color=LINE, lw=1.0,
        linestyle=(0, (4.0, 2.4)), zorder=4)
ax.add_patch(FancyArrowPatch((11.5, 28.9), (12.4, 28.9), arrowstyle="-|>",
                             mutation_scale=8, color=LINE, lw=1.0,
                             linestyle=(0, (1.0, 0.0)), zorder=4))
ax.text(13.2, 28.9, "загрузка / офлайн", fontsize=6.3, color=SOFT, ha="left",
        va="center", zorder=4)
# контейнер слоя
ax.add_patch(Rectangle((6.0, 25.7), 6.4, 1.9, facecolor=FILL_LAYER,
                       edgecolor="#6a6a6a", lw=0.8, zorder=4))
ax.text(13.2, 26.65, "контейнер слоя", fontsize=6.3, color=SOFT, ha="left",
        va="center", zorder=4)

# =============================================================================
# Таблицы PostgreSQL
# =============================================================================
box(
    31, 2.9, 37, 13.2,
    "exercise_movement_patterns",
    [
        "id PK, exercise_id FK",
        "pattern, confidence,",
        "is_verified, model_version",
        "UNIQUE(exercise_id, pattern)",
        "ON DELETE CASCADE",
    ],
    fill=FILL_TABLE, edge="#333333", title_size=8.0, body_size=6.2,
    line_gap=1.7, title_gap=2.0, header=True, radius=0.5,
)

box(
    72, 2.9, 26, 13.2,
    "exercises",
    [
        "id PK, title, desc",
        "desc_source",
        "type, body_part,",
        "equipment, level,",
        "is_compound",
    ],
    fill=FILL_TABLE, edge="#333333", title_size=8.0, body_size=6.4,
    line_gap=1.7, title_gap=2.0, header=True, radius=0.5,
)

box(
    100, 2.9, 18, 13.2,
    "workout_history",
    [
        "id PK, user_id FK",
        "plan_data JSONB",
        "workout_items:",
        "exercise_id, order,",
        "slot_type",
    ],
    fill=FILL_TABLE, edge="#333333", title_size=7.6, body_size=6.2,
    line_gap=1.7, title_gap=2.0, header=True, radius=0.5,
)

# =============================================================================
# Стрелки
# =============================================================================
# клиенты → роутеры
arrow((49, 84), (49, 77))
arrow((93, 84), (93, 77))
label(49, 80.6, "HTTP/JSON")
label(93, 80.6, "HTTP/JSON")

# роутеры → сервисы
arrow((49.5, 67), (49.5, 60))
label(51.0, 63.5, "classify(title, desc)", ha="left")

arrow((84.0, 67), (84.0, 60))
label(85.2, 64.3, "get_exercises_", ha="left")
label(85.2, 62.0, "dataframe(db)", ha="left")

# DataBridge → TemplateEngine
arrow((96, 51), (100, 51))

# classifier → PostgreSQL
arrow((64.0, 42), (64.0, 16.1))
label(65.2, 20.0, "upsert", ha="left")

# DataBridge → PostgreSQL (чтение)
arrow((84.0, 42), (84.0, 16.1))
label(85.2, 20.0, "SELECT + JOIN", ha="left")

# TemplateEngine → PostgreSQL
arrow((109.0, 42), (109.0, 16.1))
label(107.6, 20.0, "сохранение", ha="right")

# lifespan → classifier
arrow((28, 54), (31, 54), dashed=True)

# артефакт → lifespan
arrow((16, 64), (16, 61), dashed=True)

# batch → classifier
arrow((44.5, 36), (44.5, 42), dashed=True)
label(45.7, 40.2, "classify_batch", ha="left")

# batch → PostgreSQL
arrow((44.5, 22), (44.5, 16.1), dashed=True)
label(45.7, 18.9, "bulk upsert", ha="left")

# =============================================================================
# Сохранение
# =============================================================================
OUT_DIR.mkdir(parents=True, exist_ok=True)
png_path = OUT_STEM.with_suffix(".png")
fig.savefig(png_path, dpi=300, facecolor="white",
            bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT_STEM.with_suffix(".svg"), facecolor="white",
            bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT_STEM.with_suffix(".pdf"), facecolor="white",
            bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# Плоский RGB без альфа-канала: предсказуемее при вставке в Word/LaTeX.
from PIL import Image

img = Image.open(png_path)
if img.mode == "RGBA":
    flat = Image.new("RGB", img.size, (255, 255, 255))
    flat.paste(img, mask=img.getchannel("A"))
    flat.save(png_path, "PNG", optimize=True)
print(OUT_STEM.with_suffix(".png"))
print(OUT_STEM.with_suffix(".svg"))
print(OUT_STEM.with_suffix(".pdf"))
