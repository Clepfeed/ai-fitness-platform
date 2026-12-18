"""Создаёт custom-format дамп рабочей БД и SHA256-файл.

Запуск из корня проекта:

    python research/scripts/backup_postgres.py
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / "backend" / ".env"
BACKUP_DIR = ROOT / "research" / "data" / "caches" / "backups"


def _database_url() -> str:
    explicit = os.environ.get("DATABASE_URL")
    if explicit:
        return explicit
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("DATABASE_URL="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("DATABASE_URL не найден")


def _pg_dump() -> str:
    explicit = os.environ.get("PG_DUMP")
    if explicit:
        return explicit
    found = shutil.which("pg_dump")
    if found:
        return found
    raise SystemExit("pg_dump ?? ??????; ?????????? PostgreSQL client ??? ??????? PG_DUMP")


def main() -> int:
    url = _database_url()
    parsed = urlparse(url)
    database = parsed.path.lstrip("/") or "postgres"

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = BACKUP_DIR / f"ai_fitness_postgres_{stamp}.dump"

    env = os.environ.copy()
    if parsed.password:
        env["PGPASSWORD"] = unquote(parsed.password)

    command = [
        _pg_dump(),
        "--format=custom",
        "--no-owner",
        "--no-acl",
        "--host",
        parsed.hostname or "localhost",
        "--port",
        str(parsed.port or 5432),
        "--username",
        parsed.username or "postgres",
        "--dbname",
        database,
        "--file",
        str(target),
    ]
    subprocess.run(command, check=True, env=env)

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    checksum = target.with_suffix(target.suffix + ".sha256")
    checksum.write_text(f"{digest}  {target.name}\n", encoding="utf-8")

    print(f"Дамп: {target.relative_to(ROOT)}")
    print(f"SHA256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
