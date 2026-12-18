"""Волна 2: сбор веб-сниппетов через ddgs для сложных названий.

Читает:
  research/data/caches/opencode_enrich/need_search_queue.json

Пишет:
  research/data/caches/ddgs_snippets.json                  (резюмируемый кэш)
  research/data/caches/opencode_enrich/search_in_001.json ... (по 25 строк)

Запуск:
    python research/scripts/fetch_ddgs_snippets.py
"""

from __future__ import annotations

import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

from ddgs import DDGS

RESEARCH_DIR = Path(__file__).resolve().parents[1]
BATCH_DIR = RESEARCH_DIR / "data" / "caches" / "opencode_enrich"
QUEUE_PATH = BATCH_DIR / "need_search_queue.json"
SNIPPETS_PATH = RESEARCH_DIR / "data" / "caches" / "ddgs_snippets.json"

CHUNK_SIZE = 25
MAX_RESULTS = 4
SLEEP_BETWEEN = 2.0
RETRY_SLEEP_MIN = 10.0
RETRY_SLEEP_MAX = 15.0
MAX_ATTEMPTS = 2


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_query(item: dict) -> str:
    query = str(item.get("search_query") or "").strip()
    if query:
        return query
    title = re.sub(r"[-_/]+", " ", str(item.get("Title") or ""))
    title = re.sub(r"\s+", " ", title).strip()
    equipment = str(item.get("Equipment") or "").strip()
    return f"{title} {equipment} exercise".strip()


def normalize_results(raw_results) -> list[dict]:
    snippets = []
    for item in raw_results or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        href = str(item.get("href") or item.get("url") or "").strip()
        body = str(item.get("body") or item.get("snippet") or "").strip()
        if not (title or href or body):
            continue
        snippets.append({"title": title, "href": href, "body": body})
    return snippets


def search_one(query: str) -> list[dict]:
    attempts = 0
    while attempts < MAX_ATTEMPTS:
        attempts += 1
        try:
            raw = DDGS().text(query, max_results=MAX_RESULTS)
            return normalize_results(raw)
        except Exception as exc:  # rate limit, network, provider errors
            message = str(exc).lower()
            # "No results found" — это не сбой сети/лимита, а пустой результат.
            if "no results" in message or "no result" in message:
                return []
            if attempts >= MAX_ATTEMPTS:
                raise
            wait = random.uniform(RETRY_SLEEP_MIN, RETRY_SLEEP_MAX)
            print(
                f"    ошибка поиска ({type(exc).__name__}: {exc}); "
                f"пауза {wait:.1f} с и повтор"
            )
            time.sleep(wait)
    return []


def write_search_inputs(queue: list[dict], cache: dict) -> list[Path]:
    for old in BATCH_DIR.glob("search_in_*.json"):
        if re.fullmatch(r"search_in_\d{3,}\.json", old.name):
            old.unlink()

    items = []
    for item in sorted(queue, key=lambda x: int(x.get("row_idx", 0))):
        idx = str(item.get("row_idx"))
        record = cache.get(idx)
        if not record:
            continue
        items.append(
            {
                "row_idx": int(item["row_idx"]),
                "Title": item.get("Title", ""),
                "Type": item.get("Type", ""),
                "BodyPart": item.get("BodyPart", ""),
                "Equipment": item.get("Equipment", ""),
                "Is_Compound": item.get("Is_Compound", 0),
                "search_query": record.get("query") or build_query(item),
                "status": record.get("status", ""),
                "snippets": record.get("snippets", []),
            }
        )

    files = []
    for number, start in enumerate(range(0, len(items), CHUNK_SIZE), start=1):
        chunk = items[start : start + CHUNK_SIZE]
        path = BATCH_DIR / f"search_in_{number:03d}.json"
        save_json(path, chunk)
        files.append(path)
    return files


def main() -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    queue = load_json(QUEUE_PATH, default=[])
    if not isinstance(queue, list):
        raise ValueError("need_search_queue.json должен быть JSON-списком")
    if not queue:
        print("Очередь need_search пуста — нечего искать.")
        return

    cache = load_json(SNIPPETS_PATH, default={})
    if not isinstance(cache, dict):
        raise ValueError("ddgs_snippets.json должен быть JSON-объектом")

    print(f"В очереди: {len(queue)}")
    print(f"Уже в кэше сниппетов: {len(cache)}")

    aborted = False
    processed_now = 0

    for item in sorted(queue, key=lambda x: int(x.get("row_idx", 0))):
        idx = str(item.get("row_idx"))
        if idx in cache:
            continue

        query = build_query(item)
        print(f"  [{idx}] {query}")

        try:
            snippets = search_one(query)
            cache[idx] = {
                "row_idx": int(item["row_idx"]),
                "query": query,
                "snippets": snippets,
                "status": "ok" if snippets else "empty",
                "error": "",
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
            }
        except Exception as exc:
            cache[idx] = {
                "row_idx": int(item["row_idx"]),
                "query": query,
                "snippets": [],
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
            }
            save_json(SNIPPETS_PATH, cache)
            print(f"    остановка: {type(exc).__name__}: {exc}")
            aborted = True
            break

        save_json(SNIPPETS_PATH, cache)
        processed_now += 1
        time.sleep(SLEEP_BETWEEN)

    remaining = [
        item for item in queue if str(item.get("row_idx")) not in cache
    ]
    files = write_search_inputs(queue, cache)

    print("")
    print(f"Обработано в этом запуске: {processed_now}")
    print(f"Осталось в очереди: {len(remaining)}")
    print(f"Файлов search_in_*.json: {len(files)}")
    if files:
        print(f"  {files[0].name} ... {files[-1].name}")
    if aborted:
        print("Шаг остановлен из-за ошибки поиска; прогресс сохранён.")
    print(f"Кэш сниппетов: {SNIPPETS_PATH}")


if __name__ == "__main__":
    main()
