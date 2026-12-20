# AGENTS.md

Guidance for AI agents and contributors working in this repository.

## What this project is

`rafdb-prep` is a preprocessing toolkit for the RAF-DB facial expression dataset. It converts
the official archive into a validated metadata table plus a training-ready `ImageFolder`
tree, released under MIT. The dataset itself is never distributed with this repository.

## Core modules

| Path | Responsibility |
|---|---|
| `src/rafdb_prep/constants.py` | Official label/attribute maps, per-class counts, directory and file-name constants. Single source of truth, transcribed from the archive's own `README.txt`. |
| `src/rafdb_prep/names.py` | `SampleKey`: normalises the five official file-name patterns to `(split, num)`. |
| `src/rafdb_prep/annotations.py` | Parsers for 5-point and 37-point landmarks, bbox and the label file; recoverable problems accumulate in `ParseIssues`. |
| `src/rafdb_prep/layout.py` | Layout discovery, label-to-artefact cross-indexing, stray-file scan. |
| `src/rafdb_prep/pipeline.py` | Main flow, produces `metadata/` + `imagefolder/` + `reports/`. |
| `src/rafdb_prep/__main__.py` | CLI: `rafdb-prep`. |
| `scripts/download.py` | Fetch, verify, extract and preprocess in one command. |
| `scripts/make_figures.py` | Regenerates the SVG figures in `assets/`. |
| `tests/` | Synthetic mini-archive tests; no dataset and no network required. |
| `data/`, `.tmp/` | Local data and scratch space, **gitignored, never committed**. |

## Engineering constraints

- **Labels come only from `EmoLabel/list_patition_label.txt`** — never from directory names or
  a mirror's folder ordering. Official ids are 1-based and non-alphabetical; repacks commonly
  renumber to 0-based in a different order.
- **Images are copied byte-for-byte.** No resize, no re-encode, no augmentation. Both the
  original and the aligned file get a sha256 in `samples.csv`.
- **No silent sample loss.** A missing or corrupt artefact is written to `metadata/skipped.csv`
  with a reason, and the count reconciliation fails at the same time.
- **Counts are always reconciled** against the official per-class totals, with the verdict
  written to `labels.json` and `reports/validation.json`.
- **Metadata paths are relative to the archive root**, never absolute local paths.
- Runtime dependency is Pillow only. Do not add numpy/pandas/torch as runtime dependencies.

## Working rules

- After changing parsing logic, run `pytest` and re-run `--inspect` against a real archive to
  confirm the per-class counts still match the official totals.
- New output columns must be added to `pipeline.SAMPLE_FIELDS` / `LANDMARK_FIELDS`, otherwise
  the CSV silently loses them.
- Before editing a mapping in `constants.py`, check the original text in the archive's
  `README.txt` rather than relying on memory.
- `assets/*.svg` are generated. Change `scripts/make_figures.py` and regenerate; do not
  hand-edit the SVG output.

## Verification

```bash
pytest                                                     # unit suite
rafdb-prep --raw data/raw --inspect                        # reconcile against a real archive
rafdb-prep --raw data/raw --out data/processed --overwrite # full run
python scripts/make_figures.py                             # regenerate figures
```

## Red lines

- Never commit RAF-DB images, archives, or derived image/annotation tables. The publisher's
  terms forbid redistributing "any portion of the images and any portion of derived data".
- Never weaken the dataset terms in `NOTICE.md` or `README.md` to something more permissive
  than the publisher's own wording.
- Never commit `.tmp/`, `data/`, `.venv/` or any credential.
- Do not vendor sample face images into this repository. The README links to the official
  page instead, which keeps the images on the publisher's server.
