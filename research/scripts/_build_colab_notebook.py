from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "colab_stage4_neural.py"
OUT = ROOT / "notebooks" / "Stage4_Neural_Colab.ipynb"

script_text = SCRIPT.read_text(encoding="utf-8")


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    md(
        "# Stage 4 — нейросетевые варианты (Google Colab)\n"
        "\n"
        "Ноутбук проверяет сохранённый ONNX-артефакт и/или обучает нейросетевые\n"
        "варианты (`DistilBERT`, `BERT-small`, при желании `DeBERTa-v3-small`) в\n"
        "режимах `Enriched (Text-only)` и `Enriched (Text+Meta)`.\n"
        "\n"
        "**Что нужно:**\n"
        "1. Включить GPU: `Runtime → Change runtime type → T4 GPU`.\n"
        "2. Запустить ячейки по порядку.\n"
        "3. Если `all_exercises_labeled.csv` не лежит рядом, скрипт сам предложит\n"
        "   загрузить его через `files.upload()`.\n"
        "\n"
        "**Что получится:**\n"
        "- `stage4_neural_outputs/colab_neural_report.md` — отчёт со всеми таблицами;\n"
        "- `stage4_neural_outputs/summary.csv` — сводка по запускам;\n"
        "- `stage4_neural_outputs/runs/<run>/` — метрики, per-class, predictions,\n"
        "  thresholds, ONNX и токенайзер;\n"
        "- `stage4_neural_outputs.zip` — архив, который можно прислать обратно.\n"
    ),
    md(
        "## 1. Установка зависимостей\n"
        "\n"
        "Colab уже содержит `torch`; устанавливаем `transformers`, ONNX Runtime,\n"
        "`sentencepiece` (для DeBERTa) и sklearn/matplotlib.\n"
    ),
    code(
        "!pip -q install -U \"transformers>=4.40\" onnx onnxruntime sentencepiece scikit-learn matplotlib\n"
    ),
    md(
        "## 2. (Опционально) Google Drive\n"
        "\n"
        "Если проект уже лежит в Drive, раскомментируйте и смонтируйте диск.\n"
        "Пути к данным/артефактам можно передать в команде запуска ниже.\n"
    ),
    code(
        "# from google.colab import drive\n"
        "# drive.mount('/content/drive')\n"
    ),
    md(
        "## 3. Код запуска\n"
        "\n"
        "Ячейка ниже создаёт `colab_stage4_neural.py`. Ничего вручную править не нужно.\n"
    ),
    code("%%writefile colab_stage4_neural.py\n" + script_text),
    md(
        "## 4. Запуск\n"
        "\n"
        "### Вариант C (по умолчанию). Максимум статистики: все 6 запусков\n"
        "```bash\n"
        "python colab_stage4_neural.py --mode train --runs all\n"
        "```\n"
        "\n"
        "Это DistilBERT, BERT-small и DistilRoBERTa в Text-only и Text+Meta.\n"
        "DeBERTa-v3-small доступна отдельно, но в Colab у неё бывает конфликт\n"
        "`sentencepiece`/`protobuf`; надёжнее запускать её явно и после фикса версий.\n"
        "На T4 полный прогон может занять 1.5–2.5 часа. Если Colab отключится,\n"
        "запускайте частями — скрипт подхватит уже завершённые `result.json`:\n"
        "```bash\n"
        "python colab_stage4_neural.py --mode train \\\n"
        "  --runs distilbert_text_meta,distilbert_text_only\n"
        "python colab_stage4_neural.py --mode train \\\n"
        "  --runs bert_small_text_meta,bert_small_text_only\n"
        "python colab_stage4_neural.py --mode train \\\n"
        "  --runs distilroberta_text_meta,distilroberta_text_only\n"
        "```\n"
        "\n"
        "DeBERTa отдельно (если хотите попробовать после фикса protobuf):\n"
        "```bash\n"
        "python colab_stage4_neural.py --mode train \\\n"
        "  --runs deberta_text_meta,deberta_text_only --skip-existing\n"
        "```\n"
        "Или просто повторите `--runs all --skip-existing` — готовые запуски\n"
        "будут пропущены.\n"
        "\n"
        "### Вариант B. Только проверить уже сохранённый ONNX\n"
        "```bash\n"
        "python colab_stage4_neural.py --mode verify \\\n"
        "  --artifacts-root /content/drive/MyDrive/Project/research/artifacts\n"
        "```\n"
        "\n"
        "### Вариант C+. Проверка сохранённого ONNX + все нейросетевые варианты\n"
        "```bash\n"
        "python colab_stage4_neural.py --mode both --runs all \\\n"
        "  --artifacts-root /content/drive/MyDrive/Project/research/artifacts\n"
        "```\n"
        "\n"
        "### Вариант D. Быстрый smoke-test (1 эпоха, 300 строк)\n"
        "```bash\n"
        "python colab_stage4_neural.py --mode train \\\n"
        "  --runs distilbert_text_meta --quick\n"
        "```\n"
        "\n"
        "Если CSV не найден автоматически, скрипт предложит загрузить его.\n"
        "Можно также указать путь явно через `--data`.\n"
        "\n"
        "По умолчанию сохраняется только ONNX (ZIP компактнее). Если нужны\n"
        "PyTorch-чекпоинты `best_model.pt`, добавьте `--save-checkpoints`.\n"
    ),
    code(
        "# Вариант C: все 6 нейросетевых запусков.\n"
        "# Если ранее загружали research/artifacts и хотите ещё и проверить ONNX,\n"
        "# замените --mode train на --mode both и добавьте --artifacts-root.\n"
        "!python colab_stage4_neural.py --mode train --runs all\n"
    ),
    md(
        "### Вариант с Google Drive\n"
        "\n"
        "Если данные и артефакты лежат в Drive, используйте явные пути:\n"
    ),
    code(
        "# !python colab_stage4_neural.py --mode both \\\n"
        "#   --runs distilbert_text_meta,distilbert_text_only \\\n"
        "#   --data /content/drive/MyDrive/Project/research/data/processed/all_exercises_labeled.csv \\\n"
        "#   --artifacts-root /content/drive/MyDrive/Project/research/artifacts\n"
    ),
    md("## 5. Показать отчёт\n"),
    code(
        "from pathlib import Path\n"
        "from IPython.display import Markdown, display\n"
        "\n"
        "report = Path('stage4_neural_outputs/colab_neural_report.md')\n"
        "if report.exists():\n"
        "    display(Markdown(report.read_text(encoding='utf-8')))\n"
        "else:\n"
        "    print('Отчёт ещё не создан — сначала выполните ячейку запуска.')\n"
    ),
    md("## 6. Скачать ZIP с результатами\n"),
    code(
        "from pathlib import Path\n"
        "from google.colab import files\n"
        "\n"
        "zip_path = Path('stage4_neural_outputs.zip')\n"
        "if zip_path.exists():\n"
        "    files.download(str(zip_path))\n"
        "else:\n"
        "    print('ZIP не найден — сначала выполните ячейку запуска.')\n"
    ),
    md(
        "## 7. Что прислать обратно\n"
        "\n"
        "Скачайте `stage4_neural_outputs.zip` и пришлите его в чат. Внутри:\n"
        "- `colab_neural_report.md` — все выводы и таблицы;\n"
        "- `summary.csv` — сводка по запускам;\n"
        "- `runs/<run>/metrics.json`, `per_class.csv`, `slices.csv`, `predictions.csv`;\n"
        "- `runs/<run>/onnx/` — ONNX-модель, токенайзер, `thresholds.json`,\n"
        "  `label_names.json`, `model_meta.json`, `onnx_verification.json`;\n"
        "- графики `training_curves.png`, `model_comparison_f1.png`,\n"
        "  `best_model_per_class_f1.png`.\n"
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Saved {OUT}")
