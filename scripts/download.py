#!/usr/bin/env python3
"""One-command fetch of RAF-DB plus preprocessing.

This script exists so a reader of the repository can go from nothing to a
training-ready tree without hunting for links. It deliberately does **not** ship
or embed the dataset: it downloads from a public mirror, verifies the archive,
extracts it and hands the result to ``rafdb_prep``.

Read the licence before running. RAF-DB is released for non-commercial research
and education only, the publisher does not own the image copyrights, and
redistribution of the images or of derived annotation data is not permitted.
See NOTICE.md. Running this script downloads the data to *your* machine; it does
not grant you redistribution rights.

Usage::

    python scripts/download.py --dest data/raw

    # then preprocess (the script can do it for you)
    python scripts/download.py --dest data/raw --out data/processed

    # or use a local copy you already have instead of downloading
    python scripts/download.py --archive /path/to/raf-db-full.zip --dest data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

#: Public mirror that preserves the official archive layout.
#: Verified against an independent second mirror: one aligned image was
#: byte-identical, and the label file reproduces the official per-class counts.
MIRRORS: dict[str, str] = {
    "kaggle-hoanguyensgu": "https://www.kaggle.com/api/v1/datasets/download/hoanguyensgu/raf-db",
}

DEFAULT_MIRROR = "kaggle-hoanguyensgu"

#: Entry count of the intact archive (checked so a truncated download is caught).
EXPECTED_ENTRIES = 76701

#: Directories the archive must contain, relative to ``rafdb_basic``.
REQUIRED_DIRS = (
    "Image/original",
    "Image/aligned",
    "Annotation/manual",
    "Annotation/auto",
    "Annotation/boundingbox",
)
REQUIRED_FILE = "EmoLabel/list_patition_label.txt"

LICENCE_NOTICE = """\
RAF-DB is released by the PRIS group (Beijing University of Posts and
Telecommunications) for NON-COMMERCIAL RESEARCH AND EDUCATION ONLY.

  - Do not redistribute the images or any derived annotation data.
  - The publisher does not own the image copyrights; the images were collected
    from the internet.
  - A mirror's own licence label does not change the publisher's terms.

Official page: http://www.whdeng.cn/RAF/model1.html
Full terms:    NOTICE.md in this repository
"""


def _human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest``, resuming a partial file when possible."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0
    headers = {"User-Agent": "rafdb-prep-download/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:  # already complete
            print(f"archive already complete: {dest}")
            return dest
        raise

    total = response.headers.get("Content-Length")
    total_bytes = int(total) + existing if total else None
    mode = "ab" if existing and response.status == 206 else "wb"
    if mode == "wb":
        existing = 0

    written = existing
    last_print = 0
    with dest.open(mode) as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
            if total_bytes and written - last_print > (32 << 20):
                last_print = written
                pct = 100 * written / total_bytes
                print(f"\r  {pct:5.1f}%  {_human(written)} / {_human(total_bytes)}", end="", flush=True)
    if total_bytes:
        print(f"\r  {100.0:5.1f}%  {_human(written)} / {_human(total_bytes)}")
    return dest


def _verify_zip(path: Path) -> None:
    """Fail loudly on a corrupt or truncated archive."""
    if not zipfile.is_zipfile(path):
        raise SystemExit(f"error: {path} is not a valid zip archive (truncated download?)")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        print(f"  entries : {len(names)}")
        if len(names) < EXPECTED_ENTRIES - 100:
            raise SystemExit(
                f"error: only {len(names)} entries, expected about {EXPECTED_ENTRIES}; the download is incomplete"
            )
        bad = archive.testzip()
        if bad is not None:
            raise SystemExit(f"error: corrupt entry in archive: {bad}")


def _extract(archive_path: Path, dest: Path) -> Path:
    """Extract into ``dest`` and return the ``rafdb_basic`` root."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(dest)

    for candidate in (dest / "rafdb_basic", dest):
        if all((candidate / rel).is_dir() for rel in REQUIRED_DIRS) and (candidate / REQUIRED_FILE).is_file():
            return candidate
    raise SystemExit(f"error: extracted tree under {dest} does not match the RAF-DB layout")


def _summarise(root: Path) -> None:
    for relative in REQUIRED_DIRS:
        count = sum(1 for _ in (root / relative).iterdir())
        print(f"  {relative:<34} {count:>6} files")


def _run_checks(root: Path) -> int:
    """Ask rafdb_prep to reconcile counts against the official totals."""
    print("\n== Verifying against the official per-class counts")
    try:
        from rafdb_prep.__main__ import main as prep_main
    except ImportError:
        print("  (rafdb_prep not importable; run `pip install -e .` to enable verification)")
        return 0
    return prep_main(["--raw", str(root), "--inspect"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download RAF-DB from a public mirror and optionally preprocess it.",
        epilog="The dataset is for non-commercial research only. See NOTICE.md.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mirror", choices=sorted(MIRRORS), default=DEFAULT_MIRROR, help="public mirror to download from")
    source.add_argument("--url", help="custom archive URL (must serve the official layout)")
    source.add_argument("--archive", type=Path, help="use an archive you already downloaded instead of fetching")
    parser.add_argument("--dest", type=Path, default=Path("data/raw"), help="extraction directory (default: data/raw)")
    parser.add_argument("--out", type=Path, default=None, help="also run preprocessing into this directory")
    parser.add_argument("--keep-archive", action="store_true", help="keep the downloaded zip next to --dest")
    parser.add_argument("--yes", action="store_true", help="skip the licence confirmation prompt")
    parser.add_argument("--overwrite", action="store_true", help="pass --overwrite to preprocessing")
    args = parser.parse_args(argv)

    print(LICENCE_NOTICE)
    if not args.yes:
        if not sys.stdin.isatty():
            print("error: refusing to download without confirmation; re-run with --yes", file=sys.stderr)
            return 2
        answer = input("Type 'yes' to confirm you accept the non-commercial research terms: ").strip().lower()
        if answer != "yes":
            print("aborted")
            return 2

    if args.archive:
        archive_path = args.archive.expanduser().resolve()
        if not archive_path.is_file():
            print(f"error: archive not found: {archive_path}", file=sys.stderr)
            return 2
        print(f"\n== Using local archive {archive_path}")
    else:
        url = args.url or MIRRORS[args.mirror]
        print(f"\n== Downloading from {url}")
        if args.keep_archive:
            archive_path = (args.dest.parent / "raf-db-full.zip").resolve()
        else:
            archive_path = Path(tempfile.gettempdir()) / "raf-db-full.zip"
        try:
            _download(url, archive_path)
        except urllib.error.URLError as exc:
            print(f"error: download failed: {exc}", file=sys.stderr)
            print("hint: an official password-protected copy can be requested from the publisher", file=sys.stderr)
            return 2

    print("\n== Verifying archive integrity")
    _verify_zip(archive_path)

    print(f"\n== Extracting into {args.dest}")
    root = _extract(archive_path, args.dest.resolve())
    print(f"  layout root: {root}")
    _summarise(root)

    if not args.keep_archive and not args.archive:
        archive_path.unlink(missing_ok=True)
        print(f"  removed temporary archive {archive_path}")

    status = _run_checks(root)

    if args.out:
        print(f"\n== Preprocessing into {args.out}")
        from rafdb_prep.__main__ import main as prep_main

        forward = ["--raw", str(root), "--out", str(args.out)]
        if args.overwrite:
            forward.append("--overwrite")
        status = max(status, prep_main(forward))

    return status


if __name__ == "__main__":
    raise SystemExit(main())
