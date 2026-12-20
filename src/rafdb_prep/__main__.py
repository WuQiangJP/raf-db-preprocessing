"""Command line entry point: ``python -m rafdb_prep``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .constants import EMOTION_LABELS, OFFICIAL_COUNTS, TOTAL_IMAGES
from .errors import RafdbError
from .layout import RawLayout, index_archive
from .pipeline import PrepOptions, run_preprocessing


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rafdb-prep",
        description="Preprocess the RAF-DB archive into metadata tables and an ImageFolder tree.",
    )
    parser.add_argument("--raw", type=Path, help="directory holding the extracted RAF-DB archive")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N samples (smoke tests)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output directories")
    parser.add_argument("--link-originals", action="store_true", help="symlink the original-size images as well")
    parser.add_argument("--no-imagefolder", action="store_true", help="skip the ImageFolder tree")
    parser.add_argument("--no-verify", action="store_true", help="skip decoding and hashing images")
    parser.add_argument("--inspect", action="store_true", help="only report the archive layout and label totals")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def _inspect(raw: Path, as_json: bool) -> int:
    layout = RawLayout.discover(raw)
    index = index_archive(layout)
    matches = {
        split: {label_id: index.label_counts_by_split[split].get(label_id, 0) for label_id in EMOTION_LABELS}
        == OFFICIAL_COUNTS[split]
        for split in ("train", "test")
    }
    payload = {
        "root": str(layout.root),
        "label_file": str(layout.label_file),
        "label_rows": index.label_count,
        "indexed_samples": len(index.samples),
        "incomplete": [{"image_id": i.key.image_id, "reason": i.reason} for i in index.incomplete],
        "per_class": {split: {str(k): v for k, v in sorted(c.items())} for split, c in index.label_counts_by_split.items()},
        "official_counts_match": matches,
        "problems": index.problems,
    }
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"raw root        : {payload['root']}")
        print(f"label file      : {payload['label_file']}")
        print(f"label rows      : {index.label_count} (official {TOTAL_IMAGES})")
        print(f"fully indexed   : {len(index.samples)}")
        for split in ("train", "test"):
            counts = index.label_counts_by_split[split]
            pairs = ", ".join(f"{k}:{EMOTION_LABELS[k]}={v}" for k, v in sorted(counts.items()))
            print(f"  {split:<5} {sum(counts.values()):>5}  {pairs}")
        print(f"matches official: {matches}")
        if index.problems:
            print(f"problems        : {len(index.problems)}")
            for problem in index.problems[:10]:
                print(f"  - {problem}")
            if len(index.problems) > 10:
                print(f"  ... {len(index.problems) - 10} more")
    return 0 if not index.problems and all(matches.values()) else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.raw is None:
        parser.error("--raw is required")
    if args.inspect:
        try:
            return _inspect(args.raw, args.json)
        except RafdbError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.out is None:
        parser.error("--out is required unless --inspect is used")

    options = PrepOptions(
        out_dir=args.out,
        copy_images=True,
        write_imagefolder=not args.no_imagefolder,
        link_originals=args.link_originals,
        verify_images=not args.no_verify,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    try:
        stats = run_preprocessing(args.raw, options)
    except RafdbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report_path = args.out / "reports" / "validation.json"
    if args.json and report_path.is_file():
        print(report_path.read_text(encoding="utf-8"))
    else:
        print(f"written : {stats.written}")
        print(f"skipped : {stats.skipped}")
        for split in ("train", "test"):
            print(f"  {split}: {dict(sorted(stats.per_class[split].items()))}")
        print(f"matches official counts: {stats.counts_match_official()}")
        print(f"issues  : {len(stats.issues)}")
        print(f"report  : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
