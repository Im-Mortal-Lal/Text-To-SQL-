"""Download the official Spider 1.0 release and unpack it.

The zip is the file linked from the Spider site
(https://yale-lily.github.io/spider), Google Drive id
``1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J``. The SHA-256 below was computed from
the copy downloaded on 2026-12-16. A different hash stops the unpack so a
changed upload is not silently treated as the same dataset.

Spider is licensed CC BY-SA 4.0. This script does not redistribute the zip;
it only fetches it onto the machine that will train or evaluate.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DRIVE_FILE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
EXPECTED_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(dest_zip: Path) -> None:
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    gdown = shutil.which("gdown")
    if gdown is None:
        raise SystemExit(
            "gdown is not installed. Install it with `pip install gdown` "
            "or download the zip yourself from https://yale-lily.github.io/spider "
            f"and re-run with --zip /path/to/spider.zip"
        )
    subprocess.run(
        [gdown, DRIVE_FILE_ID, "-O", str(dest_zip)],
        check=True,
    )


def _find_spider_root(unpacked: Path) -> Path:
    for candidate in unpacked.rglob("train_spider.json"):
        if candidate.parent.name == "__MACOSX" or "__MACOSX" in candidate.parts:
            continue
        return candidate.parent
    raise SystemExit(f"train_spider.json was not inside {unpacked}")


def unpack_spider(zip_path: Path, dest: Path) -> Path:
    digest = _sha256(zip_path)
    if digest != EXPECTED_SHA256:
        raise SystemExit(
            f"SHA-256 of {zip_path} is {digest}, expected {EXPECTED_SHA256}. "
            "Refusing to unpack an unexpected archive."
        )
    staging = dest.parent / (dest.name + "_unpack")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(staging)
    root = _find_spider_root(staging)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(root), str(dest))
    shutil.rmtree(staging, ignore_errors=True)
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download and unpack the Spider dataset.")
    parser.add_argument("--dest", type=Path, default=Path("data/spider"))
    parser.add_argument("--zip", type=Path, default=None, help="Use an already downloaded zip.")
    parser.add_argument(
        "--zip-cache",
        type=Path,
        default=Path("data/spider.zip"),
        help="Where to store the zip when downloading.",
    )
    args = parser.parse_args(argv)
    if args.dest.is_dir() and (args.dest / "train_spider.json").is_file():
        print(f"Spider already present at {args.dest}")
        return
    zip_path = args.zip if args.zip is not None else args.zip_cache
    if args.zip is None and not zip_path.is_file():
        print(f"Downloading Spider to {zip_path}")
        _download(zip_path)
    print(f"Unpacking {zip_path} -> {args.dest}")
    unpack_spider(zip_path, args.dest)
    train = args.dest / "train_spider.json"
    dev = args.dest / "dev.json"
    if not train.is_file() or not dev.is_file():
        raise SystemExit(f"Unpack finished but {train} or {dev} is missing")
    print(f"Spider ready at {args.dest.resolve()}")


if __name__ == "__main__":
    main(sys.argv[1:])
