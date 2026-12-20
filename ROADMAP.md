# ROADMAP

## Current state

v0.1.0 published: <https://github.com/WuQiangJP/raf-db-preprocessing> — public, MIT, tagged
with search topics. Verified end to end against the official archive and re-verified from a
fresh public clone.

## In progress

- Nothing outstanding.

## Recently completed

- 2026-12-20 23:15 Published. Public repo `WuQiangJP/raf-db-preprocessing`, description,
  homepage pointing at the official dataset page, 10 topics (raf-db, rafdb,
  facial-expression-recognition, emotion-recognition, fer, dataset-preprocessing,
  computer-vision, deep-learning, pytorch, imagefolder). LICENSE reduced to verbatim MIT so
  GitHub detects the licence; the code-vs-dataset scope note moved into NOTICE.md.
- 2026-12-20 23:12 Fixed a real packaging defect found only by installing from the public
  clone: `project.authors[0].url` is not a valid PEP 621 key and made `pip install -e .` fail
  outright. Moved the link into `project.urls` and added keywords.
- 2026-12-20 23:08 Verified the rendered repository page in a browser: all badges load, the
  official sample-image grid loads from the authors' server (1482x650), and all three SVG
  figures render with readable text and no overflow.
- 2026-12-20 23:00 Added the English README with the official dataset source, official sample
  image link, generated SVG figures and search keywords; added `scripts/download.py` (fetch,
  verify, extract, preprocess) and `scripts/make_figures.py`; translated `AGENTS.md` and
  `ROADMAP.md` to English so the public repository carries no mixed-language content.
- 2026-12-20 22:50 Built three original SVG figures (`assets/`) instead of shipping dataset
  images: class distribution, pipeline diagram, key-facts cards. All numbers are read from
  `rafdb_prep.constants`, so the figures cannot drift from the verified counts. Rendered and
  visually inspected each one for overflow and overlap.
- 2026-12-20 21:42 External-clone acceptance: clone, venv, `pip install -e ".[dev]"`, `pytest`
  all pass, `rafdb-prep` entry point works.
- 2026-12-20 21:40 Licence review: `metadata/*.csv` are derived data, which the publisher's
  terms forbid redistributing. `.gitignore` now excludes the whole `data/` directory and the
  `!data/samples/` exception was removed.
- 2026-12-20 21:34 Added duplicate detection: `reports/duplicates.json` groups images by
  sha256 and flags groups that straddle train/test. Measured on the official archive:
  originals have 12 duplicate groups (27 files), 3 of them cross-split; aligned has 3 groups
  (6 files), none cross-split.
- 2026-12-20 21:20 Full preprocessing over the official archive (15,339 samples):
  written 15,339 / skipped 0 / issues 0, per-class counts matching the official totals for
  both splits. Outputs: `samples.csv` (4.8 MB), `landmarks.csv` (29 MB), `labels.json`,
  `validation.json`, `imagefolder/` (61 MB). Full run takes 27 seconds including image
  decoding and both sha256 passes.
- 2026-12-20 21:18 Fixed `samples.csv` writing absolute local paths; now relative to the
  archive root, with a regression test.
- 2026-12-20 21:03 Downloaded and verified the official-layout archive (1.56 GB, 76,701
  entries, `testzip` clean); all five directories contain 15,339 files after extraction.

## Recently verified

- 2026-12-20 23:06 All three SVG figures are valid XML and render without text overflow,
  overlap or clipping.
- 2026-12-20 22:58 `scripts/download.py` end to end against a local archive: integrity check
  (76,701 entries), extraction, and count reconciliation all pass.
- 2026-12-20 21:30 Independent re-check: all 15,339 ImageFolder images decode, all are
  100x100, and comparing against the official label file shows zero mislabelled images and
  zero images in the wrong class directory.
- 2026-12-20 21:22 `pytest` passes in a clean environment.

## TODO

- Publish the public repository, then confirm the badges and the README rendering on GitHub.
- Optional: `--format parquet` output (pyarrow as an optional extra).
- Optional: expose the duplicate report as a `--strict-split` filter that drops one side of
  each cross-split duplicate group on request.

## Open questions

- Whether to document AffectNet / FER2013 acquisition alongside RAF-DB for comparison.
