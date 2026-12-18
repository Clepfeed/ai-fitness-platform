"""Замер холодной загрузки MovementPatternClassifier на старте (p50/p95).

Каждый замер выполняется в отдельном процессе: импорт pandas/sklearn не
учитывается, таймер стартует уже внутри процесса и измеряет ровно то, что
делает FastAPI lifespan:

    meta.json -> joblib pipeline -> определение числа признаков -> warmup

Запуск из корня проекта:
    backend\\venv\\Scripts\\python.exe research\\scripts\\measure_model_load_latency.py --runs 40
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"

CHILD_CODE = r"""
import json
import time

import app.main  # как в реальном сервере: роутеры и sklearn уже импортированы
import app.services.movement_classifier as mc

timings = {}

orig_load = mc._load_pipeline


def timed_load(path=None):
    started = time.perf_counter()
    result = orig_load(path)
    timings["pipeline_ms"] = (time.perf_counter() - started) * 1000.0
    return result


mc._load_pipeline = timed_load

orig_warmup = mc.MovementPatternClassifier.warmup


def timed_warmup(self):
    started = time.perf_counter()
    orig_warmup(self)
    timings["warmup_ms"] = (time.perf_counter() - started) * 1000.0


mc.MovementPatternClassifier.warmup = timed_warmup

started = time.perf_counter()
classifier = mc.init_classifier()
timings["total_ms"] = (time.perf_counter() - started) * 1000.0
timings["features"] = classifier.n_features
timings["labels"] = len(classifier.labels)
print("RESULT " + json.dumps(timings))
"""


def run_once() -> dict:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-c", CHILD_CODE],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")][-1]
    return json.loads(line.removeprefix("RESULT "))


def percentile(values, q: float) -> float:
    return float(np.percentile(values, q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--warmup-runs", type=int, default=1,
                        help="сколько первых прогонов отбросить (холодный кэш ОС)")
    args = parser.parse_args()

    samples = []
    for i in range(args.runs):
        result = run_once()
        samples.append(result)
        print(
            f"{i + 1:3d}/{args.runs}: total={result['total_ms']:7.2f} ms  "
            f"pipeline={result['pipeline_ms']:7.2f} ms  "
            f"warmup={result['warmup_ms']:5.2f} ms"
        )

    def report(key: str, values) -> None:
        print(
            f"{key:12s} n={len(values):3d}  min={min(values):7.2f}  "
            f"p50={percentile(values, 50):7.2f}  "
            f"p95={percentile(values, 95):7.2f}  "
            f"max={max(values):7.2f}  mean={float(np.mean(values)):7.2f}"
        )

    all_total = [s["total_ms"] for s in samples]
    print("\nВсе прогоны (включая первый, холодный кэш ОС):")
    report("total", all_total)
    report("pipeline", [s["pipeline_ms"] for s in samples])
    report("warmup", [s["warmup_ms"] for s in samples])

    steady = samples[args.warmup_runs:]
    steady_total = [s["total_ms"] for s in steady]
    print(f"\nБез первых {args.warmup_runs} прогона(ов):")
    report("total", steady_total)

    print(
        f"\nfeatures={samples[0]['features']}, labels={samples[0]['labels']}, "
        f"runs={len(samples)}"
    )


if __name__ == "__main__":
    main()
