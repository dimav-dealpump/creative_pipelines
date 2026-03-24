# Ingest CLI Design

## Goal

Expose the existing `AssetIngestor` methods via CLI subcommands under `assets ingest`, enabling end-to-end pipeline usage without writing Python code.

## Architecture

Four subcommands under `assets ingest`: `file`, `directory`, `precut`, `reingest`. Each creates `AssetDatabase` + `EmbeddingService` + `AssetIngestor`, calls `database.migrate()` (idempotent) before the operation, prints a summary, and closes the database in a `finally` block. Follows the existing `cmd_assets_stats` pattern.

---

## CLI Commands

### `assets ingest file <path>`

Ingest a single video file with scene detection.

```
python -m src assets ingest file video.mp4 [options]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | positional | required | Path to video file |
| `--scene-type` | str | None | Scene type label (e.g. "product", "lifestyle") |
| `--tags` | str[] | None | Tags for all scenes (nargs="+") |
| `--threshold` | float | 27.0 | PySceneDetect content threshold |
| `--source` | str | None | Source attribution text |
| `--verbose` | flag | False | Enable INFO logging |

**Output on success:**
```
Ingested: video.mp4
  Source video ID: <uuid>
  Scenes detected: 5
  Asset IDs: <uuid1>, <uuid2>, ...
```

**Output on skip (duplicate):**
```
Skipped (already ingested): video.mp4
  Source video ID: <uuid>
```

### `assets ingest directory <path>`

Batch ingest all video files in a directory.

```
python -m src assets ingest directory ./videos [options]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | positional | required | Path to directory |
| `--recursive` | flag | False | Recurse into subdirectories |
| `--scene-type` | str | None | Scene type for all files |
| `--tags` | str[] | None | Tags for all scenes |
| `--threshold` | float | 27.0 | Scene detection threshold |
| `--source` | str | None | Source attribution |
| `--verbose` | flag | False | Enable INFO logging |

**Output:** tqdm progress bar (from `ingest_directory`), then summary:
```
Ingested 8 files (42 scenes, 2 skipped)
```
Note: Files that fail during ingestion are logged (with `--verbose`) but not included in the count.

### `assets ingest precut <path>`

Ingest pre-cut clips (no scene detection). Each file becomes one asset.

```
python -m src assets ingest precut ./clips [options]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | positional | required | Path to directory of clips |
| `--tags` | str[] | None | Tags for all clips |
| `--source` | str | None | Source attribution |
| `--verbose` | flag | False | Enable INFO logging |

**Output:**
```
Ingested 12 pre-cut clips from ./clips
```

### `assets ingest reingest <source_video_id>`

Re-ingest a source video with a different scene detection threshold.

```
python -m src assets ingest reingest <uuid> [options]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `source_video_id` | positional | required | UUID of the source video |
| `--threshold` | float | 27.0 | New scene detection threshold |
| `--verbose` | flag | False | Enable INFO logging |

**Output:**
```
Re-ingested: <filename>
  Source video ID: <uuid>
  Scenes detected: 8 (was 5)
```

---

## Implementation Details

### Auto-migrate

Each `cmd_ingest_*` function calls `database.migrate()` immediately after creating the `AssetDatabase`. This is idempotent (creates tables/extensions only if they don't exist) and ensures the schema is ready before any ingest operation. IVFFlat vector indexes are deferred until the table has ≥200 rows — on fresh installs, queries use sequential scan until enough data is ingested.

### Resource management

Follow the `cmd_assets_stats` pattern:
```python
database = AssetDatabase(settings.database_url)
try:
    database.migrate()
    embedding_service = EmbeddingService()
    ingestor = AssetIngestor(database, embedding_service, settings.assets_dir)
    # ... do work ...
finally:
    try:
        database.close()
    except Exception:
        pass
```

### Verbose mode

`--verbose` calls `logging.basicConfig(level=logging.INFO)` at the start of the command handler. Without it, only the summary is printed.

### Error handling

- Validate path exists (file or directory) before calling ingestor
- Validate UUID format for reingest
- Print error to stderr, `sys.exit(1)` on failure
- Individual file failures in `ingest_directory` are caught by the ingestor's internal try/except (logged, not fatal)

### Parser structure

```python
# Under existing assets_sub:
ingest_parser = assets_sub.add_parser("ingest", help="Ingest video assets.")
ingest_sub = ingest_parser.add_subparsers(dest="ingest_command", metavar="SUBCOMMAND")
ingest_sub.required = True

# file, directory, precut, reingest subparsers added to ingest_sub
```

### Dispatch in main()

```python
elif args.command == "assets":
    if args.assets_command == "stats":
        cmd_assets_stats()
    elif args.assets_command == "ingest":
        if args.ingest_command == "file":
            cmd_ingest_file(args)
        elif args.ingest_command == "directory":
            cmd_ingest_directory(args)
        elif args.ingest_command == "precut":
            cmd_ingest_precut(args)
        elif args.ingest_command == "reingest":
            cmd_ingest_reingest(args)
```

---

## Testing Strategy

### `tests/test_cli.py` additions

- **Parser tests:** Verify `assets ingest file`, `directory`, `precut`, `reingest` parse correctly with all args
- **Functional tests (mocked):** For each `cmd_ingest_*`, mock `AssetDatabase`, `EmbeddingService`, `AssetIngestor`:
  - Verify `database.migrate()` is called
  - Verify correct ingestor method called with correct args
  - Verify `database.close()` called in finally
  - Verify output format (summary printed)
  - Verify error handling (missing path → stderr + exit 1)
  - Verify `--verbose` enables logging

---

## Files Modified

- `src/cli.py` — Add parser args + 4 command handlers + dispatch
- `tests/test_cli.py` — Add parser and functional tests
