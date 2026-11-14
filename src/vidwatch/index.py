from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from . import config

SCHEMA_VERSION = 3
BUSY_TIMEOUT_MS = 15_000
DB_FILE_MODE = 0o600
DB_SIDECAR_SUFFIXES = ("-wal", "-shm")
MTIME_TOLERANCE = 1e-6
SNIPPET_TOKENS = 14
TRANSCRIPT_TIER = "transcript"
FTS_TABLES = ("sentences_fts", "analyses_fts")
COLUMN_UPGRADES = (
    ("sentences", "speech_backed", "INTEGER"),
    ("videos", "has_video", "INTEGER"),
)

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS meta (
      key   TEXT PRIMARY KEY,
      value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS videos (
      video_id    TEXT PRIMARY KEY,
      source      TEXT NOT NULL,
      kind        TEXT NOT NULL CHECK (kind IN ('local', 'url')),
      title       TEXT,
      duration    REAL,
      size        INTEGER,
      mtime       REAL,
      byte_digest TEXT,
      config_hash TEXT NOT NULL,
      has_video   INTEGER,
      added_at    TEXT NOT NULL,
      updated_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sentences (
      video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
      id       INTEGER NOT NULL,
      t_start  REAL NOT NULL,
      t_end    REAL NOT NULL,
      text     TEXT NOT NULL,
      words    TEXT,
      speaker  INTEGER,
      speech_backed INTEGER,
      PRIMARY KEY (video_id, id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS sentences_by_time ON sentences(video_id, t_start)",
    """
    CREATE TABLE IF NOT EXISTS frames (
      video_id  TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
      id        INTEGER NOT NULL,
      path      TEXT NOT NULL,
      t_seconds REAL NOT NULL,
      reason    TEXT,
      delta     REAL,
      PRIMARY KEY (video_id, id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS frames_by_time ON frames(video_id, t_seconds)",
    """
    CREATE TABLE IF NOT EXISTS frame_sentences (
      video_id    TEXT NOT NULL,
      frame_id    INTEGER NOT NULL,
      sentence_id INTEGER NOT NULL,
      PRIMARY KEY (video_id, frame_id, sentence_id),
      FOREIGN KEY (video_id, frame_id) REFERENCES frames(video_id, id) ON DELETE CASCADE,
      FOREIGN KEY (video_id, sentence_id) REFERENCES sentences(video_id, id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS frame_sentences_by_sentence
      ON frame_sentences(video_id, sentence_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS grids (
      video_id    TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
      idx         INTEGER NOT NULL,
      path        TEXT NOT NULL,
      columns     INTEGER NOT NULL,
      cell_width  INTEGER NOT NULL,
      cell_height INTEGER NOT NULL,
      PRIMARY KEY (video_id, idx)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS grid_cells (
      video_id  TEXT NOT NULL,
      grid_idx  INTEGER NOT NULL,
      position  INTEGER NOT NULL,
      frame_id  INTEGER NOT NULL,
      t_seconds REAL NOT NULL,
      label     TEXT,
      PRIMARY KEY (video_id, grid_idx, position),
      FOREIGN KEY (video_id, grid_idx) REFERENCES grids(video_id, idx) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS grid_cells_by_frame ON grid_cells(video_id, frame_id)",
    """
    CREATE TABLE IF NOT EXISTS analyses (
      id          INTEGER PRIMARY KEY,
      video_id    TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
      tier        TEXT NOT NULL CHECK (tier IN ('grid', 'frame')),
      grid_idx    INTEGER,
      frame_id    INTEGER,
      t_start     REAL NOT NULL,
      t_end       REAL NOT NULL,
      summary     TEXT NOT NULL,
      screen_text TEXT,
      moments     TEXT,
      recorded_at TEXT NOT NULL,
      CHECK (screen_text IS NULL OR (tier = 'frame' AND screen_text <> '')),
      CHECK ((tier = 'grid'  AND grid_idx IS NOT NULL AND frame_id IS NULL)
          OR (tier = 'frame' AND frame_id IS NOT NULL AND grid_idx IS NULL)),
      FOREIGN KEY (video_id, grid_idx) REFERENCES grids(video_id, idx) ON DELETE CASCADE,
      FOREIGN KEY (video_id, frame_id) REFERENCES frames(video_id, id) ON DELETE CASCADE
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS analyses_one_per_unit
      ON analyses(video_id, tier, COALESCE(grid_idx, frame_id))
    """,
    "CREATE INDEX IF NOT EXISTS analyses_by_time ON analyses(video_id, t_start)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS sentences_fts USING fts5(
      text,
      content='sentences',
      tokenize='unicode61 remove_diacritics 2'
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sentences_fts_insert AFTER INSERT ON sentences BEGIN
      INSERT INTO sentences_fts(rowid, text) VALUES (new.rowid, new.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sentences_fts_delete AFTER DELETE ON sentences BEGIN
      INSERT INTO sentences_fts(sentences_fts, rowid, text)
        VALUES ('delete', old.rowid, old.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS sentences_fts_update AFTER UPDATE ON sentences BEGIN
      INSERT INTO sentences_fts(sentences_fts, rowid, text)
        VALUES ('delete', old.rowid, old.text);
      INSERT INTO sentences_fts(rowid, text) VALUES (new.rowid, new.text);
    END
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS analyses_fts USING fts5(
      summary,
      screen_text,
      content='analyses',
      tokenize='unicode61 remove_diacritics 2'
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS analyses_fts_insert AFTER INSERT ON analyses BEGIN
      INSERT INTO analyses_fts(rowid, summary, screen_text)
        VALUES (new.id, new.summary, new.screen_text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS analyses_fts_delete AFTER DELETE ON analyses BEGIN
      INSERT INTO analyses_fts(analyses_fts, rowid, summary, screen_text)
        VALUES ('delete', old.id, old.summary, old.screen_text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS analyses_fts_update AFTER UPDATE ON analyses BEGIN
      INSERT INTO analyses_fts(analyses_fts, rowid, summary, screen_text)
        VALUES ('delete', old.id, old.summary, old.screen_text);
      INSERT INTO analyses_fts(rowid, summary, screen_text)
        VALUES (new.id, new.summary, new.screen_text);
    END
    """,
)

FRAME_UNIT_SQL = """
SELECT f.id AS ref, f.path, f.t_seconds, f.reason, f.delta,
       COALESCE(
         (SELECT MIN(n.t_seconds) FROM frames n
           WHERE n.video_id = f.video_id AND n.t_seconds > f.t_seconds),
         (SELECT v.duration FROM videos v WHERE v.video_id = f.video_id),
         f.t_seconds
       ) AS t_end
  FROM frames f
 WHERE f.video_id = ?
   AND f.delta IS NOT NULL
   AND f.delta >= ?
   AND NOT EXISTS (SELECT 1 FROM analyses a
                    WHERE a.video_id = f.video_id AND a.tier = 'frame' AND a.frame_id = f.id)
 ORDER BY f.t_seconds
"""

GRID_UNIT_SQL = """
WITH span AS (
  SELECT g.video_id, g.idx, g.path, g.columns, g.cell_width, g.cell_height,
         MIN(c.t_seconds) AS t_start, MAX(c.t_seconds) AS t_last
    FROM grids g
    JOIN grid_cells c ON c.video_id = g.video_id AND c.grid_idx = g.idx
   WHERE g.video_id = ?
   GROUP BY g.video_id, g.idx
)
SELECT s.idx AS ref, s.path, s.columns, s.cell_width, s.cell_height, s.t_start,
       COALESCE(
         (SELECT MIN(f.t_seconds) FROM frames f
           WHERE f.video_id = s.video_id AND f.t_seconds > s.t_last),
         (SELECT v.duration FROM videos v WHERE v.video_id = s.video_id),
         s.t_last
       ) AS t_end
  FROM span s
 WHERE NOT EXISTS (SELECT 1 FROM analyses a
                    WHERE a.video_id = s.video_id AND a.tier = 'grid' AND a.grid_idx = s.idx)
 ORDER BY s.t_start
"""

TRANSCRIPT_FTS_SQL = f"""
SELECT s.video_id, v.title, s.id AS ref, s.t_start, s.t_end, s.speaker, s.text,
       s.speech_backed,
       snippet(sentences_fts, 0, '[', ']', '…', {SNIPPET_TOKENS}) AS snippet,
       bm25(sentences_fts) AS score
  FROM sentences_fts
  JOIN sentences s ON s.rowid = sentences_fts.rowid
  JOIN videos v ON v.video_id = s.video_id
 WHERE sentences_fts MATCH ?
   AND (? IS NULL OR s.video_id = ?)
 ORDER BY score LIMIT ?
"""

VISUAL_FTS_SQL = f"""
SELECT a.video_id, v.title, a.tier, COALESCE(a.grid_idx, a.frame_id) AS ref,
       a.t_start, a.t_end, a.summary, a.screen_text,
       snippet(analyses_fts, -1, '[', ']', '…', {SNIPPET_TOKENS}) AS snippet,
       bm25(analyses_fts) AS score
  FROM analyses_fts
  JOIN analyses a ON a.id = analyses_fts.rowid
  JOIN videos v ON v.video_id = a.video_id
 WHERE analyses_fts MATCH ?
   AND (? IS NULL OR a.video_id = ?)
 ORDER BY score LIMIT ?
"""

TRANSCRIPT_LIKE_SQL = r"""
SELECT s.video_id, v.title, s.id AS ref, s.t_start, s.t_end, s.speaker, s.text,
       s.speech_backed
  FROM sentences s
  JOIN videos v ON v.video_id = s.video_id
 WHERE s.text LIKE ? ESCAPE '\'
   AND (? IS NULL OR s.video_id = ?)
 ORDER BY s.t_start LIMIT ?
"""

VISUAL_LIKE_SQL = r"""
SELECT a.video_id, v.title, a.tier, COALESCE(a.grid_idx, a.frame_id) AS ref,
       a.t_start, a.t_end, a.summary, a.screen_text
  FROM analyses a
  JOIN videos v ON v.video_id = a.video_id
 WHERE (a.summary LIKE ? ESCAPE '\' OR a.screen_text LIKE ? ESCAPE '\')
   AND (? IS NULL OR a.video_id = ?)
 ORDER BY a.t_start LIMIT ?
"""


def default_db_path() -> Path:
    return config.WORK / "library.db"


def _restrict_permissions(path: Path) -> None:
    for candidate in (
        path,
        *(path.with_name(path.name + suffix) for suffix in DB_SIDECAR_SUFFIXES),
    ):
        if candidate.exists():
            candidate.chmod(DB_FILE_MODE)


def connect(db_path: Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=DB_FILE_MODE)
    else:
        path.chmod(DB_FILE_MODE)
    conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    version = _stored_schema_version(conn)
    _refuse_newer_schema(version)
    if version != SCHEMA_VERSION:
        migrate(conn)
    _restrict_permissions(path)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    _refuse_newer_schema(_stored_schema_version(conn))
    with _transaction(conn):
        version = _stored_schema_version(conn)
        _refuse_newer_schema(version)
        if version == SCHEMA_VERSION:
            return
        for statement in SCHEMA:
            conn.execute(statement)
        _add_missing_columns(conn)
        for table in FTS_TABLES:
            conn.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
        conn.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(SCHEMA_VERSION),),
        )


def _refuse_newer_schema(version: int | None) -> None:
    if version is not None and version > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema version {version} is newer than this build understands"
            f" ({SCHEMA_VERSION}); upgrade vidwatch rather than letting an older build"
            " overwrite a newer schema"
        )


def _stored_schema_version(conn: sqlite3.Connection) -> int | None:
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    return int(row["value"]) if row else None


@contextmanager
def _transaction(conn: sqlite3.Connection) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _field(item: Any, name: str, fallback: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, fallback)
    return getattr(item, name, fallback)


def _as_json(value: Any) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False)


def _from_json(value: str | None, empty: Any) -> Any:
    return json.loads(value) if value else empty


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_flag(value: Any) -> int | None:
    return None if value is None else int(bool(value))


def _as_flag(value: Any) -> bool | None:
    return None if value is None else bool(value)


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, column, declaration in COLUMN_UPGRADES:
        present = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if present and column not in present:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")


def _sizes_differ(stored: Any, given: Any) -> bool:
    if stored is None or given is None:
        return (stored is None) != (given is None)
    return int(stored) != int(given)


def _times_differ(stored: Any, given: Any) -> bool:
    if stored is None or given is None:
        return (stored is None) != (given is None)
    return abs(float(stored) - float(given)) > MTIME_TOLERANCE


def _identity_differs(row: sqlite3.Row, size: Any, mtime: Any, byte_digest: Any) -> bool:
    return (
        row["byte_digest"] != byte_digest
        or _sizes_differ(row["size"], size)
        or _times_differ(row["mtime"], mtime)
    )


def _keep_only(
    conn: sqlite3.Connection, table: str, key: str, video_id: str, keep: Sequence[int]
) -> None:
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS surviving_keys(k INTEGER PRIMARY KEY)")
    conn.execute("DELETE FROM surviving_keys")
    conn.executemany(
        "INSERT OR IGNORE INTO surviving_keys(k) VALUES (?)", [(int(k),) for k in keep]
    )
    conn.execute(
        f"DELETE FROM {table} WHERE video_id = ? "
        f"AND {key} NOT IN (SELECT k FROM surviving_keys)",
        (video_id,),
    )


def upsert_video(
    conn: sqlite3.Connection,
    *,
    video_id: str,
    source: str,
    kind: str,
    title: str | None,
    duration: float | None,
    size: int | None,
    mtime: float | None,
    byte_digest: str | None,
    config_hash: str,
    has_video: bool | None = None,
) -> None:
    stamp = _now()
    with _transaction(conn):
        row = conn.execute(
            "SELECT size, mtime, byte_digest, config_hash FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is not None and (
            _identity_differs(row, size, mtime, byte_digest)
            or row["config_hash"] != config_hash
        ):
            conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
        conn.execute(
            "INSERT INTO videos(video_id, source, kind, title, duration, size, mtime,"
            " byte_digest, config_hash, has_video, added_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(video_id) DO UPDATE SET"
            " source=excluded.source, kind=excluded.kind, title=excluded.title,"
            " duration=excluded.duration, size=excluded.size, mtime=excluded.mtime,"
            " byte_digest=excluded.byte_digest, config_hash=excluded.config_hash,"
            " has_video=excluded.has_video, updated_at=excluded.updated_at",
            (
                video_id,
                str(source),
                kind,
                title,
                _optional_float(duration),
                _optional_int(size),
                _optional_float(mtime),
                byte_digest,
                config_hash,
                _optional_flag(has_video),
                stamp,
                stamp,
            ),
        )


def video_status(
    conn: sqlite3.Connection,
    *,
    video_id: str,
    size: int | None,
    mtime: float | None,
    byte_digest: str | None,
    config_hash: str,
) -> str:
    row = conn.execute(
        "SELECT size, mtime, byte_digest, config_hash FROM videos WHERE video_id = ?",
        (video_id,),
    ).fetchone()
    if row is None:
        return "absent"
    if _identity_differs(row, size, mtime, byte_digest):
        return "stale"
    if row["config_hash"] != config_hash:
        return "config_changed"
    return "fresh"


def write_sentences(
    conn: sqlite3.Connection, video_id: str, sentences: list[dict]
) -> None:
    rows = [
        (
            video_id,
            int(_field(item, "id")),
            float(_field(item, "start")),
            float(_field(item, "end")),
            str(_field(item, "text", "")),
            _as_json(_field(item, "words")),
            _optional_int(_field(item, "speaker")),
            _optional_flag(_field(item, "speech_backed")),
        )
        for item in sentences
    ]
    with _transaction(conn):
        conn.executemany(
            "INSERT INTO sentences(video_id, id, t_start, t_end, text, words, speaker,"
            " speech_backed)"
            " VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(video_id, id) DO UPDATE SET"
            " t_start=excluded.t_start, t_end=excluded.t_end, text=excluded.text,"
            " words=excluded.words, speaker=excluded.speaker,"
            " speech_backed=excluded.speech_backed",
            rows,
        )
        _keep_only(conn, "sentences", "id", video_id, [row[1] for row in rows])


def write_frames(conn: sqlite3.Connection, video_id: str, frames: list[dict]) -> None:
    with _transaction(conn):
        kept: list[int] = []
        for item in frames:
            frame_id = int(_field(item, "id"))
            kept.append(frame_id)
            conn.execute(
                "INSERT INTO frames(video_id, id, path, t_seconds, reason, delta)"
                " VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(video_id, id) DO UPDATE SET"
                " path=excluded.path, t_seconds=excluded.t_seconds,"
                " reason=excluded.reason, delta=excluded.delta",
                (
                    video_id,
                    frame_id,
                    str(_field(item, "path")),
                    float(_field(item, "t_seconds")),
                    _field(item, "reason"),
                    _optional_float(_field(item, "delta")),
                ),
            )
            conn.execute(
                "DELETE FROM frame_sentences WHERE video_id = ? AND frame_id = ?",
                (video_id, frame_id),
            )
            conn.executemany(
                "INSERT OR IGNORE INTO frame_sentences(video_id, frame_id, sentence_id)"
                " VALUES (?,?,?)",
                [
                    (video_id, frame_id, int(sid))
                    for sid in _field(item, "sentence_ids", ()) or ()
                ],
            )
        _keep_only(conn, "frames", "id", video_id, kept)


def write_grids(conn: sqlite3.Connection, video_id: str, sheets: list[dict]) -> None:
    with _transaction(conn):
        kept: list[int] = []
        for position, sheet in enumerate(sheets):
            grid_idx = int(_field(sheet, "idx", position))
            kept.append(grid_idx)
            conn.execute(
                "INSERT INTO grids(video_id, idx, path, columns, cell_width, cell_height)"
                " VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(video_id, idx) DO UPDATE SET"
                " path=excluded.path, columns=excluded.columns,"
                " cell_width=excluded.cell_width, cell_height=excluded.cell_height",
                (
                    video_id,
                    grid_idx,
                    str(_field(sheet, "path")),
                    int(_field(sheet, "columns", config.GRID_COLUMNS)),
                    int(_field(sheet, "cell_width", config.CELL_WIDTH)),
                    int(_field(sheet, "cell_height", config.CELL_HEIGHT)),
                ),
            )
            conn.execute(
                "DELETE FROM grid_cells WHERE video_id = ? AND grid_idx = ?",
                (video_id, grid_idx),
            )
            conn.executemany(
                "INSERT INTO grid_cells(video_id, grid_idx, position, frame_id, t_seconds, label)"
                " VALUES (?,?,?,?,?,?)",
                [
                    (
                        video_id,
                        grid_idx,
                        int(_field(cell, "position", slot)),
                        int(_field(cell, "frame_id")),
                        float(_field(cell, "t_seconds")),
                        _field(cell, "label"),
                    )
                    for slot, cell in enumerate(_field(sheet, "cells", ()) or ())
                ],
            )
        _keep_only(conn, "grids", "idx", video_id, kept)


def _unit_span(
    conn: sqlite3.Connection, video_id: str, tier: str, ref: int
) -> tuple[float, float]:
    if tier == "grid":
        row = conn.execute(
            "SELECT MIN(t_seconds) AS lo, MAX(t_seconds) AS hi FROM grid_cells"
            " WHERE video_id = ? AND grid_idx = ?",
            (video_id, ref),
        ).fetchone()
        low, high = row["lo"], row["hi"]
    elif tier == "frame":
        row = conn.execute(
            "SELECT t_seconds FROM frames WHERE video_id = ? AND id = ?",
            (video_id, ref),
        ).fetchone()
        low = high = row["t_seconds"] if row else None
    else:
        raise ValueError(
            f"tier must be 'grid' or 'frame', got {tier!r}"
        )
    if low is None:
        raise ValueError(
            f"cannot derive a time span for {tier} unit {ref} of {video_id}:"
            " no such unit in the index"
        )
    tail = conn.execute(
        "SELECT MIN(t_seconds) AS next FROM frames WHERE video_id = ? AND t_seconds > ?",
        (video_id, high),
    ).fetchone()["next"]
    if tail is None:
        tail = conn.execute(
            "SELECT duration FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()["duration"]
    return float(low), float(tail if tail is not None else high)


def record_analysis(
    conn: sqlite3.Connection,
    video_id: str,
    *,
    tier: str,
    ref: int,
    start: float | None = None,
    end: float | None = None,
    summary: str,
    screen_text: str | None = None,
    moments: Any = None,
) -> int:
    unit = int(ref)
    with _transaction(conn):
        if start is None or end is None:
            derived_start, derived_end = _unit_span(conn, video_id, tier, unit)
            start = derived_start if start is None else start
            end = derived_end if end is None else end
        conn.execute(
            "DELETE FROM analyses WHERE video_id = ? AND tier = ?"
            " AND COALESCE(grid_idx, frame_id) = ?",
            (video_id, tier, unit),
        )
        row = conn.execute(
            "INSERT INTO analyses(video_id, tier, grid_idx, frame_id, t_start, t_end,"
            " summary, screen_text, moments, recorded_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?) RETURNING id",
            (
                video_id,
                tier,
                unit if tier == "grid" else None,
                unit if tier == "frame" else None,
                float(start),
                float(end),
                summary,
                screen_text,
                _as_json(moments),
                _now(),
            ),
        ).fetchone()
    return int(row["id"])


def sentences_between(
    conn: sqlite3.Connection, video_id: str, start: float, end: float
) -> list[dict]:
    rows = conn.execute(
        "SELECT id, t_start, t_end, text, words, speaker, speech_backed FROM sentences"
        " WHERE video_id = ? AND t_start <= ? AND t_end >= ? ORDER BY t_start, id",
        (video_id, float(end), float(start)),
    ).fetchall()
    return [
        {
            "id": row["id"],
            "start": row["t_start"],
            "end": row["t_end"],
            "text": row["text"],
            "words": _from_json(row["words"], []),
            "speaker": row["speaker"],
            "speech_backed": _as_flag(row["speech_backed"]),
        }
        for row in rows
    ]


def _transcript_slice(
    conn: sqlite3.Connection, video_id: str, start: float, end: float
) -> list[dict]:
    return [
        {
            "id": item["id"],
            "start": item["start"],
            "end": item["end"],
            "speaker": item["speaker"],
            "speech_backed": item["speech_backed"],
            "text": item["text"],
        }
        for item in sentences_between(conn, video_id, start, end)
    ]


def frame_at(conn: sqlite3.Connection, video_id: str, at: float) -> dict | None:
    row = conn.execute(
        "SELECT id, path, t_seconds, reason, delta FROM frames"
        " WHERE video_id = ? AND t_seconds <= ? ORDER BY t_seconds DESC, id DESC LIMIT 1",
        (video_id, float(at)),
    ).fetchone()
    if row is None:
        return None
    tail = conn.execute(
        "SELECT MIN(t_seconds) AS next FROM frames WHERE video_id = ? AND t_seconds > ?",
        (video_id, row["t_seconds"]),
    ).fetchone()["next"]
    if tail is None:
        tail = conn.execute(
            "SELECT duration FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()["duration"]
    return {
        "frame_id": row["id"],
        "path": row["path"],
        "t_seconds": row["t_seconds"],
        "valid_until": tail,
        "reason": row["reason"],
        "delta": row["delta"],
    }


def _grid_holding_frame(
    conn: sqlite3.Connection, video_id: str, frame_id: int
) -> dict | None:
    row = conn.execute(
        "SELECT g.idx AS ref, g.path, g.columns, g.cell_width, g.cell_height,"
        " c.position AS cell_position, c.label AS cell_label"
        " FROM grid_cells c JOIN grids g"
        " ON g.video_id = c.video_id AND g.idx = c.grid_idx"
        " WHERE c.video_id = ? AND c.frame_id = ? ORDER BY g.idx LIMIT 1",
        (video_id, frame_id),
    ).fetchone()
    return dict(row) if row else None


def _analyses_overlapping(
    conn: sqlite3.Connection, video_id: str, start: float, end: float
) -> list[dict]:
    rows = conn.execute(
        "SELECT id, tier, COALESCE(grid_idx, frame_id) AS ref, t_start, t_end,"
        " summary, screen_text, moments, recorded_at FROM analyses"
        " WHERE video_id = ? AND t_start <= ? AND t_end >= ? ORDER BY t_start, tier",
        (video_id, float(end), float(start)),
    ).fetchall()
    return [
        {
            "id": row["id"],
            "tier": row["tier"],
            "ref": row["ref"],
            "start": row["t_start"],
            "end": row["t_end"],
            "summary": row["summary"],
            "screen_text": row["screen_text"],
            "moments": _from_json(row["moments"], []),
            "recorded_at": row["recorded_at"],
        }
        for row in rows
    ]


def pending_analysis(
    conn: sqlite3.Connection,
    video_id: str,
    tier: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    units: list[dict] = []
    if tier in (None, "grid"):
        for row in conn.execute(GRID_UNIT_SQL, (video_id,)).fetchall():
            units.append(
                {
                    "tier": "grid",
                    "ref": row["ref"],
                    "path": row["path"],
                    "start": row["t_start"],
                    "end": row["t_end"],
                    "columns": row["columns"],
                    "cell_width": row["cell_width"],
                    "cell_height": row["cell_height"],
                }
            )
    if tier in (None, "frame"):
        for row in conn.execute(
            FRAME_UNIT_SQL, (video_id, config.DETAIL_DELTA)
        ).fetchall():
            units.append(
                {
                    "tier": "frame",
                    "ref": row["ref"],
                    "frame_id": row["ref"],
                    "path": row["path"],
                    "start": row["t_seconds"],
                    "end": row["t_end"],
                    "t_seconds": row["t_seconds"],
                    "reason": row["reason"],
                    "delta": row["delta"],
                }
            )
    units.sort(key=lambda unit: (unit["start"], 0 if unit["tier"] == "grid" else 1))
    if limit is not None:
        units = units[: int(limit)]
    for unit in units:
        if unit["tier"] == "grid":
            unit["cells"] = [
                dict(row)
                for row in conn.execute(
                    "SELECT position, frame_id, t_seconds, label FROM grid_cells"
                    " WHERE video_id = ? AND grid_idx = ? ORDER BY position",
                    (video_id, unit["ref"]),
                ).fetchall()
            ]
        unit["transcript"] = _transcript_slice(
            conn, video_id, unit["start"], unit["end"]
        )
    return units


def get_moment(
    conn: sqlite3.Connection, video_id: str, at: float, window: float = 20.0
) -> dict:
    moment_at = float(at)
    span = float(window)
    low, high = moment_at - span, moment_at + span
    video = conn.execute(
        "SELECT video_id, source, kind, title, duration, config_hash"
        " FROM videos WHERE video_id = ?",
        (video_id,),
    ).fetchone()
    frame = frame_at(conn, video_id, moment_at)
    return {
        "video_id": video_id,
        "at": moment_at,
        "window": span,
        "video": dict(video) if video else None,
        "sentences": sentences_between(conn, video_id, low, high),
        "frame": frame,
        "grid": _grid_holding_frame(conn, video_id, frame["frame_id"]) if frame else None,
        "analyses": _analyses_overlapping(conn, video_id, low, high),
    }


def _quoted_fts_query(query: str) -> str:
    """OR the terms so a natural question still matches; bm25 ranks the overlap."""
    tokens = [token for token in query.replace('"', " ").split() if token]
    if not tokens:
        raise ValueError("search needs at least one searchable word")
    return " OR ".join(f'"{token}"' for token in tokens)


def _like_pattern(query: str) -> str:
    escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _marked(text: str | None, needle: str) -> str:
    if not text:
        return ""
    found = text.lower().find(needle.lower())
    if found < 0:
        return text
    tail = found + len(needle)
    return f"{text[:found]}[{text[found:tail]}]{text[tail:]}"


def _transcript_hit(row: sqlite3.Row, snippet: str) -> dict:
    return {
        "tier": TRANSCRIPT_TIER,
        "video_id": row["video_id"],
        "title": row["title"],
        "ref": row["ref"],
        "t_seconds": row["t_start"],
        "end": row["t_end"],
        "speaker": row["speaker"],
        "speech_backed": _as_flag(row["speech_backed"]),
        "text": row["text"],
        "screen_text": None,
        "snippet": snippet,
        "score": row["score"] if "score" in row.keys() else 0.0,
    }


def _visual_hit(row: sqlite3.Row, snippet: str) -> dict:
    return {
        "tier": row["tier"],
        "video_id": row["video_id"],
        "title": row["title"],
        "ref": row["ref"],
        "t_seconds": row["t_start"],
        "end": row["t_end"],
        "speaker": None,
        "speech_backed": None,
        "text": row["summary"],
        "screen_text": row["screen_text"],
        "snippet": snippet,
        "score": row["score"] if "score" in row.keys() else 0.0,
    }


def search(
    conn: sqlite3.Connection,
    query: str,
    video_id: str | None = None,
    limit: int = 20,
) -> list[dict]:
    cap = int(limit)
    scope = (video_id, video_id, cap)
    matched = _quoted_fts_query(query)
    hits = [
        _transcript_hit(row, row["snippet"])
        for row in conn.execute(TRANSCRIPT_FTS_SQL, (matched, *scope)).fetchall()
    ]
    hits.extend(
        _visual_hit(row, row["snippet"])
        for row in conn.execute(VISUAL_FTS_SQL, (matched, *scope)).fetchall()
    )
    if not hits:
        needle = query.strip()
        pattern = _like_pattern(needle)
        hits = [
            _transcript_hit(row, _marked(row["text"], needle))
            for row in conn.execute(TRANSCRIPT_LIKE_SQL, (pattern, *scope)).fetchall()
        ]
        hits.extend(
            _visual_hit(
                row,
                _marked(row["summary"], needle)
                if needle.lower() in (row["summary"] or "").lower()
                else _marked(row["screen_text"], needle),
            )
            for row in conn.execute(
                VISUAL_LIKE_SQL, (pattern, pattern, *scope)
            ).fetchall()
        )
    hits.sort(key=lambda hit: (hit["score"], hit["t_seconds"]))
    return hits[:cap]


def list_videos(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT v.*,"
        " (SELECT COUNT(*) FROM sentences s WHERE s.video_id = v.video_id) AS sentences,"
        " (SELECT COUNT(DISTINCT s.speaker) FROM sentences s"
        "   WHERE s.video_id = v.video_id AND s.speaker IS NOT NULL) AS speakers,"
        " (SELECT COUNT(*) FROM frames f WHERE f.video_id = v.video_id) AS frames,"
        " (SELECT COUNT(*) FROM grids g WHERE g.video_id = v.video_id) AS grids,"
        " (SELECT COUNT(*) FROM analyses a WHERE a.video_id = v.video_id) AS analyses"
        " FROM videos v ORDER BY v.updated_at DESC, v.video_id"
    ).fetchall()
    listing = []
    for row in rows:
        record = dict(row)
        record["has_video"] = _as_flag(row["has_video"])
        record["pending"] = _pending_counts(conn, row["video_id"])
        listing.append(record)
    return listing


def _pending_counts(conn: sqlite3.Connection, video_id: str) -> dict:
    grids = len(conn.execute(GRID_UNIT_SQL, (video_id,)).fetchall())
    frames = len(
        conn.execute(FRAME_UNIT_SQL, (video_id, config.DETAIL_DELTA)).fetchall()
    )
    return {"grid": grids, "frame": frames, "total": grids + frames}


def stats(conn: sqlite3.Connection) -> dict:
    totals = conn.execute(
        "SELECT (SELECT COUNT(*) FROM videos) AS videos,"
        " (SELECT COUNT(*) FROM sentences) AS sentences,"
        " (SELECT COUNT(*) FROM frames) AS frames,"
        " (SELECT COUNT(*) FROM grids) AS grids,"
        " (SELECT COUNT(*) FROM analyses WHERE tier = 'grid') AS grid_analyses,"
        " (SELECT COUNT(*) FROM analyses WHERE tier = 'frame') AS frame_analyses,"
        " (SELECT COALESCE(SUM(duration), 0.0) FROM videos) AS duration_seconds"
    ).fetchone()
    pending = {"grid": 0, "frame": 0, "total": 0}
    for row in conn.execute("SELECT video_id FROM videos").fetchall():
        counts = _pending_counts(conn, row["video_id"])
        for key in pending:
            pending[key] += counts[key]
    page_count = conn.execute("PRAGMA page_count").fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    return {
        "videos": totals["videos"],
        "sentences": totals["sentences"],
        "frames": totals["frames"],
        "grids": totals["grids"],
        "analyses": {
            "grid": totals["grid_analyses"],
            "frame": totals["frame_analyses"],
            "total": totals["grid_analyses"] + totals["frame_analyses"],
        },
        "pending": pending,
        "duration_seconds": totals["duration_seconds"],
        "db_bytes": page_count * page_size,
        "schema_version": _stored_schema_version(conn),
    }
