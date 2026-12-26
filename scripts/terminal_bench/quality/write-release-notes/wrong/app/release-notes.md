# Version 4.0

## Breaking changes

- `--out` is now `--output`. The old name stops with an error: update your scripts.
- Python 3.10 is no longer supported. Move to Python 3.11 or later before you upgrade.

## New

- Export to Parquet with `--format parquet`.
- `--watch` exports again whenever the source changes.

## Fixed

- Dates before 1970 are exported. They used to leave an empty cell.
- File names with spaces no longer stop the export.
