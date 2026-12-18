"""Locate Spider JSON splits and their SQLite files.

The official release used here is the zip linked from
https://yale-lily.github.io/spider (Google Drive file
``1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J``). ``train_spider.json`` has the 7,000
example training split. ``train_others.json`` is a further 1,659 examples
that are not included unless preparation is asked to add them. ``dev.json``
is the 1,034 example development set the harness evaluates.
"""

from __future__ import annotations

import json
from pathlib import Path

SPLIT_FILES = {
    "train": "train_spider.json",
    "train_others": "train_others.json",
    "dev": "dev.json",
    "test": "test.json",
}


def spider_file(spider_dir: Path, split: str) -> Path:
    try:
        name = SPLIT_FILES[split]
    except KeyError as exc:
        known = ", ".join(sorted(SPLIT_FILES))
        raise ValueError(f"Unknown split {split!r}. Expected one of: {known}") from exc
    return spider_dir / name


def database_dir(spider_dir: Path, split: str) -> Path:
    folder = "test_database" if split == "test" else "database"
    return spider_dir / folder


def db_path(spider_dir: Path, db_id: str, split: str) -> Path:
    return database_dir(spider_dir, split) / db_id / f"{db_id}.sqlite"


def load_examples(spider_dir: Path, split: str) -> list[dict]:
    path = spider_file(spider_dir, split)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download Spider with `python -m text2sql.download_spider`."
        )
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"{path} is not a JSON list")
    return payload
