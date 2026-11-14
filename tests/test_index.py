from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vidwatch import config, index

VIDEO_ID = "9f2a17bd4c0e5511"
SOURCE = os.environ.get("VIDWATCH_TEST_RECORDING", "").strip() or "/videos/team-meeting.mp4"
TITLE = "Team meeting"
DURATION = 854.0
SIZE = 481_233_920
MTIME = 1_755_780_165.25
DIGEST = "e3b0c44298fc1c14"
CONFIG_HASH = "a1b2c3d4e5f6"

SENTENCES = [
    {
        "id": 1,
        "start": 0.0,
        "end": 4.0,
        "text": "hello everyone we are starting the integration meeting today",
        "words": [{"w": "hello", "start": 0.0, "end": 0.4}],
        "speaker": 0,
    },
    {
        "id": 2,
        "start": 4.0,
        "end": 9.5,
        "text": "let me open the purchase order page in the ERP first",
        "words": [{"w": "let", "start": 4.0, "end": 4.3}],
        "speaker": 0,
    },
    {
        "id": 3,
        "start": 12.4,
        "end": 18.0,
        "text": "invoice number two hundred three has arrived",
        "words": [{"w": "invoice", "start": 12.4, "end": 12.8}],
        "speaker": 1,
        "speech_backed": True,
    },
    {
        "id": 4,
        "start": 20.0,
        "end": 26.0,
        "text": "okay let me write that down",
        "words": [],
        "speaker": 0,
    },
    {
        "id": 5,
        "start": 310.0,
        "end": 316.0,
        "text": "now we move to the asset module",
        "words": [],
        "speaker": 1,
        "speech_backed": False,
    },
    {
        "id": 6,
        "start": 700.0,
        "end": 706.0,
        "text": "to conclude we continue next week",
        "words": [],
        "speaker": 0,
    },
]

FRAMES = [
    {"id": 0, "path": "/f/0.jpg", "t_seconds": 0.0, "reason": "sentence", "sentence_ids": [1, 2], "delta": 255.0},
    {"id": 1, "path": "/f/1.jpg", "t_seconds": 12.4, "reason": "sentence", "sentence_ids": [3, 4], "delta": 40.0},
    {"id": 2, "path": "/f/2.jpg", "t_seconds": 305.0, "reason": "scene", "sentence_ids": [5], "delta": 3.0},
    {"id": 3, "path": "/f/3.jpg", "t_seconds": 700.0, "reason": "sentence", "sentence_ids": [6], "delta": 30.0},
]

GRIDS = [
    {
        "idx": 0,
        "path": "/g/sheet_000.jpg",
        "columns": 3,
        "cell_width": 512,
        "cell_height": 288,
        "cells": [
            {"position": 0, "frame_id": 0, "t_seconds": 0.0, "label": "0:00:00"},
            {"position": 1, "frame_id": 1, "t_seconds": 12.4, "label": "0:00:12"},
            {"position": 2, "frame_id": 2, "t_seconds": 305.0, "label": "0:05:05"},
            {"position": 3, "frame_id": 3, "t_seconds": 700.0, "label": "0:11:40"},
        ],
    }
]

STATIC_STRETCH_AT = 200.0
LAST_FRAME_BEFORE = 12.4
NEAREST_FRAME_AFTER = 305.0


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, bool, str]] = []

    def add(self, point: str, label: str, passed: bool, detail: str = "") -> None:
        self.rows.append((point, label, passed, detail))

    def failed(self) -> int:
        return sum(1 for row in self.rows if not row[2])

    def show(self) -> None:
        width = max(len(row[0]) for row in self.rows)
        for point, label, passed, detail in self.rows:
            verdict = "PASS" if passed else "FAIL"
            suffix = f" -> {detail}" if detail else ""
            print(f"{verdict}  {point.ljust(width)}  {label}{suffix}")
        total = len(self.rows)
        bad = self.failed()
        print(f"\n{total - bad}/{total} checks passed")


def rejected_by_database(action) -> tuple[bool, str]:
    try:
        action()
    except sqlite3.IntegrityError as failure:
        return True, str(failure)
    return False, "database accepted the row"


def seed(conn: sqlite3.Connection) -> None:
    index.upsert_video(
        conn,
        video_id=VIDEO_ID,
        source=SOURCE,
        kind="local",
        title=TITLE,
        duration=DURATION,
        size=SIZE,
        mtime=MTIME,
        byte_digest=DIGEST,
        config_hash=CONFIG_HASH,
    )
    index.write_sentences(conn, VIDEO_ID, SENTENCES)
    index.write_frames(conn, VIDEO_ID, FRAMES)
    index.write_grids(conn, VIDEO_ID, GRIDS)


def check_migrate_is_idempotent(report: Report, db_path: Path) -> sqlite3.Connection:
    conn = index.connect(db_path)
    try:
        index.migrate(conn)
        index.migrate(conn)
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','trigger')"
            ).fetchall()
        }
        expected = {
            "videos",
            "sentences",
            "frames",
            "frame_sentences",
            "grids",
            "grid_cells",
            "analyses",
            "sentences_fts",
            "analyses_fts",
            "sentences_fts_insert",
            "sentences_fts_delete",
            "sentences_fts_update",
            "analyses_fts_insert",
            "analyses_fts_delete",
        }
        missing = expected - tables
        report.add(
            "point 1",
            "migrate() twice on a live connection does not error",
            not missing,
            f"missing {sorted(missing)}" if missing else "",
        )
    except sqlite3.Error as failure:
        report.add("point 1", "migrate() twice on a live connection does not error", False, str(failure))
    reopened = index.connect(db_path)
    report.add(
        "point 1",
        "reopening an existing database keeps journal_mode=wal",
        reopened.execute("PRAGMA journal_mode").fetchone()[0] == "wal",
    )
    conn.close()
    return reopened


def check_speech_backed_survives_storage(report: Report, conn: sqlite3.Connection) -> None:
    stored = {
        item["id"]: item["speech_backed"]
        for item in index.sentences_between(conn, VIDEO_ID, 0.0, DURATION)
    }
    report.add(
        "point 7",
        "speech_backed round-trips as True, False and None rather than being dropped",
        stored == {1: None, 2: None, 3: True, 4: None, 5: False, 6: None},
        str(stored),
    )
    moment = index.get_moment(conn, VIDEO_ID, 313.0, window=6.0)["sentences"]
    report.add(
        "point 7",
        "get_moment marks a caption that no speech backs",
        [item["id"] for item in moment] == [5] and moment[0]["speech_backed"] is False,
        str([(item["id"], item["speech_backed"]) for item in moment]),
    )
    queued = index.pending_analysis(conn, VIDEO_ID, tier="frame")
    lines = [
        line
        for unit in queued
        for line in unit["transcript"]
        if line["id"] in (3, 5)
    ]
    report.add(
        "point 7",
        "the visual work queue carries speech_backed with each transcript line",
        bool(lines) and all("speech_backed" in line for line in lines),
        str([(line["id"], line["speech_backed"]) for line in lines]),
    )
    unbacked = [
        hit
        for hit in index.search(conn, "asset module")
        if hit["tier"] == index.TRANSCRIPT_TIER
    ]
    report.add(
        "point 7",
        "a transcript search hit carries speech_backed so ask_video cannot quote silence",
        bool(unbacked) and unbacked[0]["speech_backed"] is False,
        str([(hit["ref"], hit["speech_backed"]) for hit in unbacked]),
    )
    backed = [
        hit
        for hit in index.search(conn, "invoice")
        if hit["tier"] == index.TRANSCRIPT_TIER
    ]
    report.add(
        "point 7",
        "a genuinely spoken hit reports speech_backed True",
        bool(backed) and backed[0]["speech_backed"] is True,
        str([(hit["ref"], hit["speech_backed"]) for hit in backed]),
    )
    visual = [
        hit for hit in index.search(conn, "form") if hit["tier"] != index.TRANSCRIPT_TIER
    ]
    report.add(
        "point 7",
        "visual rows keep the same keys with speech_backed None, never True",
        bool(visual) and visual[0]["speech_backed"] is None,
        str([(hit["tier"], hit["speech_backed"]) for hit in visual]),
    )


def check_old_database_gains_the_column(report: Report, work: Path) -> None:
    db = work / "upgrade.db"
    conn = index.connect(db)
    seed(conn)
    conn.execute("ALTER TABLE sentences DROP COLUMN speech_backed")
    conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(sentences)").fetchall()
    }
    conn.close()
    report.add(
        "point 7",
        "the simulated older database really lacks the column",
        "speech_backed" not in columns,
        str(sorted(columns)),
    )

    upgraded = index.connect(db)
    after = {
        row["name"] for row in upgraded.execute("PRAGMA table_info(sentences)").fetchall()
    }
    rows = index.sentences_between(upgraded, VIDEO_ID, 0.0, DURATION)
    report.add(
        "point 7",
        "reconnecting upgrades the older database instead of failing on a missing column",
        "speech_backed" in after
        and index.stats(upgraded)["schema_version"] == index.SCHEMA_VERSION,
        f"columns {sorted(after)}, version {index.stats(upgraded)['schema_version']}",
    )
    report.add(
        "point 7",
        "existing sentences survive the upgrade and read as unknown, not as backed",
        len(rows) == len(SENTENCES)
        and all(item["speech_backed"] is None for item in rows),
        f"{len(rows)} rows, flags {[item['speech_backed'] for item in rows]}",
    )
    report.add(
        "point 7",
        "search still works after the upgrade",
        any(
            hit["ref"] == 3
            for hit in index.search(upgraded, "invoice")
            if hit["tier"] == index.TRANSCRIPT_TIER
        ),
        str([(hit["tier"], hit["ref"]) for hit in index.search(upgraded, "invoice")]),
    )
    index.write_sentences(upgraded, VIDEO_ID, SENTENCES)
    rewritten = {
        item["id"]: item["speech_backed"]
        for item in index.sentences_between(upgraded, VIDEO_ID, 0.0, DURATION)
    }
    report.add(
        "point 7",
        "a re-run after the upgrade fills the new column",
        rewritten[3] is True and rewritten[5] is False,
        str(rewritten),
    )
    upgraded.close()


def check_connection_hardening(report: Report, db_path: Path, conn: sqlite3.Connection) -> None:
    report.add(
        "point 6",
        "foreign_keys is ON for every connection, so CASCADE really runs",
        conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1,
        str(conn.execute("PRAGMA foreign_keys").fetchone()[0]),
    )
    busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    report.add(
        "point 6",
        "busy_timeout is set so a contended writer waits instead of failing",
        busy == index.BUSY_TIMEOUT_MS,
        f"{busy} ms",
    )
    modes = {
        candidate.name: oct(candidate.stat().st_mode & 0o777)
        for candidate in (
            db_path,
            db_path.with_name(db_path.name + "-wal"),
            db_path.with_name(db_path.name + "-shm"),
        )
        if candidate.exists()
    }
    report.add(
        "point 6",
        "database and its sidecars are owner-only, transcripts may carry credentials",
        set(modes.values()) == {"0o600"} and db_path.name in modes,
        str(modes),
    )
    source = (ROOT / "src" / "vidwatch" / "index.py").read_text()
    report.add(
        "point 6",
        "migration never uses executescript, which would drop the enclosing transaction",
        "executescript" not in source,
    )


def check_migration_is_atomic(report: Report, work: Path) -> None:
    db = work / "atomic.db"
    intact = index.SCHEMA
    index.SCHEMA = intact + ("CREATE TABLE torn_migration (",)
    raised = ""
    try:
        index.connect(db)
    except sqlite3.OperationalError as failure:
        raised = str(failure)
    finally:
        index.SCHEMA = intact
    report.add(
        "point 6",
        "a broken statement aborts the migration",
        bool(raised),
        raised,
    )
    raw = sqlite3.connect(db)
    names = {
        row[0]
        for row in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    version_rows = 0
    if "meta" in names:
        version_rows = raw.execute(
            "SELECT COUNT(*) FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    raw.close()
    report.add(
        "point 6",
        "a torn migration commits neither the tables nor the version key",
        names == set() and version_rows == 0,
        f"tables {sorted(names)}, version rows {version_rows}",
    )
    healed = index.connect(db)
    report.add(
        "point 6",
        "the next connection retries the migration and succeeds",
        index.stats(healed)["schema_version"] == index.SCHEMA_VERSION,
        str(index.stats(healed)["schema_version"]),
    )
    healed.close()


def check_newer_schema_is_refused(report: Report, work: Path) -> None:
    db = work / "newer.db"
    conn = index.connect(db)
    ahead = index.SCHEMA_VERSION + 1
    conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(ahead),))
    conn.close()

    refused = ""
    try:
        index.connect(db)
    except RuntimeError as failure:
        refused = str(failure)
    report.add(
        "point 6",
        "connecting to a newer schema is refused instead of downgraded",
        bool(refused),
        refused,
    )

    raw = sqlite3.connect(db)
    still_ahead = raw.execute(
        "SELECT value FROM meta WHERE key = 'schema_version'"
    ).fetchone()[0]
    raw.close()
    report.add(
        "point 6",
        "the refusal leaves the newer version key untouched",
        int(still_ahead) == ahead,
        still_ahead,
    )

    settled = index.connect(work / "settled.db")
    index.migrate(settled)
    index.migrate(settled)
    report.add(
        "point 6",
        "migrate re-reads the version under the lock and returns when already current",
        index.stats(settled)["schema_version"] == index.SCHEMA_VERSION,
        str(index.stats(settled)["schema_version"]),
    )
    settled.close()


def check_has_video_flag(report: Report, work: Path) -> None:
    db = work / "has-video.db"
    audio_id = "5c0de1a2b3f40617"
    conn = index.connect(db)
    seed(conn)
    index.upsert_video(
        conn,
        video_id=audio_id,
        source="/voice/note.ogg",
        kind="local",
        title="Voice note",
        duration=8.7,
        size=20484,
        mtime=MTIME,
        byte_digest="a1b2c3d4e5f60718",
        config_hash=CONFIG_HASH,
        has_video=False,
    )
    flags = {row["video_id"]: row["has_video"] for row in index.list_videos(conn)}
    report.add(
        "has_video",
        "an audio-only video reads False and an upsert that never says reads None",
        flags.get(audio_id) is False and flags.get(VIDEO_ID) is None,
        str(flags),
    )
    conn.execute("ALTER TABLE videos DROP COLUMN has_video")
    conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
    conn.close()

    upgraded = index.connect(db)
    columns = {
        row["name"] for row in upgraded.execute("PRAGMA table_info(videos)").fetchall()
    }
    flags = {row["video_id"]: row["has_video"] for row in index.list_videos(upgraded)}
    report.add(
        "has_video",
        "a version 2 database gains the column on reconnect and its videos read as unflagged",
        "has_video" in columns
        and set(flags) == {VIDEO_ID, audio_id}
        and all(value is None for value in flags.values())
        and index.stats(upgraded)["schema_version"] == index.SCHEMA_VERSION,
        f"columns {sorted(columns)}, flags {flags}",
    )
    upgraded.close()


def check_fts_is_backfilled_by_migration(report: Report, work: Path) -> None:
    db = work / "backfill.db"
    conn = index.connect(db)
    seed(conn)
    matches = "SELECT COUNT(*) FROM sentences_fts WHERE sentences_fts MATCH 'invoice'"
    conn.execute("INSERT INTO sentences_fts(sentences_fts) VALUES('delete-all')")
    report.add(
        "point 6",
        "an emptied external-content index really is blind at the FTS layer",
        conn.execute(matches).fetchone()[0] == 0,
        str(conn.execute(matches).fetchone()[0]),
    )
    rescued = index.search(conn, "invoice")
    report.add(
        "point 6",
        "the LIKE fallback keeps search answering even while FTS is degraded",
        any(hit["ref"] == 3 and hit["score"] == 0.0 for hit in rescued),
        str([(hit["ref"], hit["score"]) for hit in rescued]),
    )
    conn.execute("DELETE FROM meta WHERE key = 'schema_version'")
    conn.close()

    reopened = index.connect(db)
    report.add(
        "point 6",
        "migration rebuilds the FTS index, so rows written before it stay searchable",
        reopened.execute(matches).fetchone()[0] == 1,
        str(reopened.execute(matches).fetchone()[0]),
    )
    scored = [hit for hit in index.search(reopened, "invoice") if hit["ref"] == 3]
    report.add(
        "point 6",
        "after the rebuild the hit comes from FTS ranking, not the fallback scan",
        bool(scored) and scored[0]["score"] < 0.0,
        str([(hit["ref"], hit["score"]) for hit in scored]),
    )
    reopened.close()


def check_short_and_wildcard_queries(report: Report, conn: sqlite3.Connection) -> None:
    index.write_sentences(
        conn,
        VIDEO_ID,
        SENTENCES
        + [
            {
                "id": 7,
                "start": 400.0,
                "end": 404.0,
                "text": "PO for Q3 was already sent to BA",
                "words": [],
                "speaker": 1,
            },
            {
                "id": 8,
                "start": 410.0,
                "end": 414.0,
                "text": "a 50% discount was applied to that number",
                "words": [],
                "speaker": 0,
            },
        ],
    )
    for jargon in ("PO", "Q3", "BA"):
        found = [
            hit["ref"]
            for hit in index.search(conn, jargon)
            if hit["tier"] == index.TRANSCRIPT_TIER
        ]
        report.add(
            "point 6",
            f"a two-character jargon token like {jargon!r} is findable",
            7 in found,
            str(found),
        )
    inside_word = [
        hit["ref"]
        for hit in index.search(conn, "voi")
        if hit["tier"] == index.TRANSCRIPT_TIER
    ]
    report.add(
        "point 6",
        "a fragment inside a word falls back to LIKE instead of returning nothing",
        3 in inside_word,
        str(inside_word),
    )
    report.add(
        "point 6",
        "an underscore in the query is escaped, so 'n_mber' does not match 'number'",
        index.search(conn, "n_mber") == [],
        str(index.search(conn, "n_mber")),
    )
    report.add(
        "point 6",
        "a percent in the query is escaped, so 'voi%ce' does not match 'invoice'",
        index.search(conn, "voi%ce") == [],
        str(index.search(conn, "voi%ce")),
    )
    report.add(
        "point 6",
        "a literal percent is still searchable",
        any(hit["ref"] == 8 for hit in index.search(conn, "50%")),
        str([(hit["tier"], hit["ref"]) for hit in index.search(conn, "50%")]),
    )
    report.add(
        "point 6",
        "a backslash in the query is escaped rather than raising",
        index.search(conn, "a\\b") == [],
        str(index.search(conn, "a\\b")),
    )
    blank = ""
    try:
        index.search(conn, "   ")
    except ValueError as failure:
        blank = str(failure)
    report.add(
        "point 6",
        "an empty query says so instead of scanning everything",
        bool(blank),
        blank,
    )
    index.write_sentences(conn, VIDEO_ID, SENTENCES)


def check_staleness_gate(report: Report, conn: sqlite3.Connection) -> None:
    identity = {
        "video_id": VIDEO_ID,
        "size": SIZE,
        "mtime": MTIME,
        "byte_digest": DIGEST,
        "config_hash": CONFIG_HASH,
    }
    fresh = index.video_status(conn, **identity)
    report.add("point 2", "unchanged identity and config reads fresh", fresh == "fresh", fresh)

    absent = index.video_status(conn, **{**identity, "video_id": "0000000000000000"})
    report.add("point 2", "unknown video reads absent", absent == "absent", absent)

    changed_digest = index.video_status(conn, **{**identity, "byte_digest": "ffffffffffffffff"})
    report.add(
        "point 2",
        "changed byte_digest reads stale",
        changed_digest == "stale",
        changed_digest,
    )

    changed_size = index.video_status(conn, **{**identity, "size": SIZE + 1})
    report.add("point 2", "changed size reads stale", changed_size == "stale", changed_size)

    changed_mtime = index.video_status(conn, **{**identity, "mtime": MTIME + 2.0})
    report.add("point 2", "changed mtime reads stale", changed_mtime == "stale", changed_mtime)

    changed_config = index.video_status(conn, **{**identity, "config_hash": "999999999999"})
    report.add(
        "point 2",
        "changed config_hash reads config_changed",
        changed_config == "config_changed",
        changed_config,
    )

    both = index.video_status(
        conn, **{**identity, "byte_digest": "ffffffffffffffff", "config_hash": "999999999999"}
    )
    report.add(
        "point 2",
        "changed bytes outrank changed config",
        both == "stale",
        both,
    )


def check_grid_tier_cannot_carry_screen_text(report: Report, conn: sqlite3.Connection) -> None:
    before = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]

    blocked, message = rejected_by_database(
        lambda: index.record_analysis(
            conn,
            VIDEO_ID,
            tier="grid",
            ref=0,
            summary="the screen moves from the list to the form",
            screen_text="Acme Integration",
        )
    )
    report.add(
        "point 3",
        "record_analysis with tier=grid and screen_text is rejected",
        blocked,
        message,
    )

    empty_blocked, empty_message = rejected_by_database(
        lambda: index.record_analysis(
            conn, VIDEO_ID, tier="grid", ref=0, summary="flow", screen_text=""
        )
    )
    report.add(
        "point 3",
        "tier=grid with an empty screen_text string is rejected too",
        empty_blocked,
        empty_message,
    )

    raw_blocked, raw_message = rejected_by_database(
        lambda: conn.execute(
            "INSERT INTO analyses(video_id, tier, grid_idx, frame_id, t_start, t_end,"
            " summary, screen_text, moments, recorded_at)"
            " VALUES (?, 'grid', 0, NULL, 0.0, 854.0, 'flow', 'Acme Integration', NULL, 'seed')",
            (VIDEO_ID,),
        )
    )
    report.add(
        "point 3",
        "raw INSERT bypassing python is rejected by the schema itself",
        raw_blocked,
        raw_message,
    )

    after = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    report.add(
        "point 3",
        "no partial row survives a rejected write",
        before == after,
        f"{before} -> {after}",
    )

    grid_id = index.record_analysis(
        conn,
        VIDEO_ID,
        tier="grid",
        ref=0,
        summary="the screen moves from the purchase order list to the asset form",
    )
    frame_id = index.record_analysis(
        conn,
        VIDEO_ID,
        tier="frame",
        ref=1,
        summary="purchase order page detail",
        screen_text="Acme Integration invoice 203 purchase order",
        moments=[{"at": 12.4, "note": "the ERP tab is open"}],
    )
    report.add(
        "point 3",
        "tier=frame may carry quoted screen text",
        grid_id > 0 and frame_id > 0,
        f"grid row {grid_id}, frame row {frame_id}",
    )

    span = conn.execute(
        "SELECT t_start, t_end FROM analyses WHERE id = ?", (grid_id,)
    ).fetchone()
    report.add(
        "point 3",
        "omitted start/end are derived from the unit span",
        span["t_start"] == 0.0 and span["t_end"] == DURATION,
        f"{span['t_start']}..{span['t_end']}",
    )


def check_applicable_frame_is_the_last_stored_one(report: Report, conn: sqlite3.Connection) -> None:
    moment = index.get_moment(conn, VIDEO_ID, STATIC_STRETCH_AT, window=20.0)
    frame = moment["frame"]
    got = frame["t_seconds"] if frame else None
    report.add(
        "point 4",
        f"at {STATIC_STRETCH_AT}s the applicable frame is the last stored one ({LAST_FRAME_BEFORE}s)",
        got == LAST_FRAME_BEFORE,
        f"got {got}",
    )
    report.add(
        "point 4",
        f"it is not the nearest later frame ({NEAREST_FRAME_AFTER}s)",
        got != NEAREST_FRAME_AFTER,
        f"got {got}",
    )
    report.add(
        "point 4",
        "the applicable frame reports how long it stayed on screen",
        bool(frame) and frame["valid_until"] == NEAREST_FRAME_AFTER,
        f"valid_until {frame['valid_until'] if frame else None}",
    )
    exact = index.get_moment(conn, VIDEO_ID, LAST_FRAME_BEFORE)["frame"]
    report.add(
        "point 4",
        "a second landing exactly on a frame resolves to that frame",
        bool(exact) and exact["t_seconds"] == LAST_FRAME_BEFORE,
        f"got {exact['t_seconds'] if exact else None}",
    )
    before_any = index.get_moment(conn, VIDEO_ID, -1.0)["frame"]
    report.add(
        "point 4",
        "a second before every stored frame yields no frame instead of guessing",
        before_any is None,
        f"got {before_any}",
    )
    report.add(
        "point 4",
        "the moment carries the sheet holding that frame",
        bool(moment["grid"]) and moment["grid"]["path"] == GRIDS[0]["path"],
        str(moment["grid"]),
    )
    frame_analysis = next(
        row for row in moment["analyses"] if row["tier"] == "frame"
    )
    report.add(
        "point 4",
        "the moment carries every analysis whose span covers that second, with its tier",
        {row["tier"] for row in moment["analyses"]} == {"grid", "frame"}
        and frame_analysis["start"] == LAST_FRAME_BEFORE
        and frame_analysis["end"] == NEAREST_FRAME_AFTER,
        f"{[(row['tier'], row['start'], row['end']) for row in moment['analyses']]}",
    )
    report.add(
        "point 4",
        "only the frame-tier analysis of that second offers quotable screen text",
        frame_analysis["screen_text"] is not None
        and all(
            row["screen_text"] is None
            for row in moment["analyses"]
            if row["tier"] == "grid"
        ),
        f"frame says {frame_analysis['screen_text']!r}",
    )
    spoken = index.get_moment(conn, VIDEO_ID, 14.0, window=6.0)["sentences"]
    report.add(
        "point 4",
        "sentences overlapping the window arrive with speaker labels and word timings",
        [item["id"] for item in spoken] == [2, 3, 4]
        and [item["speaker"] for item in spoken] == [0, 1, 0]
        and spoken[1]["words"] == SENTENCES[2]["words"],
        str([(item["id"], item["speaker"]) for item in spoken]),
    )


def check_full_text_search(report: Report, conn: sqlite3.Connection) -> None:
    hits = index.search(conn, "invoice")
    transcript = [hit for hit in hits if hit["tier"] == "transcript"]
    report.add(
        "point 5",
        "a spoken word is found through the sentence FTS index",
        any(hit["ref"] == 3 for hit in transcript),
        str([(hit["tier"], hit["ref"]) for hit in hits]),
    )
    report.add(
        "point 5",
        "a transcript hit carries seconds, speaker and a snippet",
        bool(transcript)
        and transcript[0]["t_seconds"] == 12.4
        and transcript[0]["speaker"] == 1
        and "[" in transcript[0]["snippet"],
        str(transcript[0]) if transcript else "no transcript hit",
    )
    visual = [hit for hit in index.search(conn, "form") if hit["tier"] == "grid"]
    report.add(
        "point 5",
        "a grid analysis is found and reports tier=grid so it cannot be quoted",
        bool(visual) and visual[0]["screen_text"] is None,
        str(visual[0]) if visual else "no grid hit",
    )
    quotable = [hit for hit in index.search(conn, "Acme") if hit["tier"] == "frame"]
    report.add(
        "point 5",
        "screen text is only reachable through a frame-tier hit",
        bool(quotable) and "Acme" in (quotable[0]["screen_text"] or ""),
        str(quotable[0]) if quotable else "no frame hit",
    )
    scoped = index.search(conn, "invoice", video_id="0000000000000000")
    report.add(
        "point 5",
        "scoping the search to another video returns nothing",
        scoped == [],
        str(scoped),
    )
    broken_syntax = index.search(conn, "asset module (")
    report.add(
        "point 5",
        "a query with FTS punctuation still searches instead of raising",
        any(hit["ref"] == 5 for hit in broken_syntax if hit["tier"] == "transcript"),
        str([(hit["tier"], hit["ref"]) for hit in broken_syntax]),
    )
    conn.execute("DELETE FROM sentences WHERE video_id = ? AND id = 3", (VIDEO_ID,))
    report.add(
        "point 5",
        "deleting a sentence removes it from the FTS index by trigger",
        index.search(conn, "invoice") == []
        or all(hit["tier"] != "transcript" for hit in index.search(conn, "invoice")),
    )
    index.write_sentences(conn, VIDEO_ID, SENTENCES)
    report.add(
        "point 5",
        "rewriting sentences restores the FTS index by trigger",
        any(
            hit["ref"] == 3
            for hit in index.search(conn, "invoice")
            if hit["tier"] == "transcript"
        ),
    )


def check_work_queue(report: Report, conn: sqlite3.Connection) -> None:
    frames_pending = index.pending_analysis(conn, VIDEO_ID, tier="frame")
    refs = sorted(unit["ref"] for unit in frames_pending)
    report.add(
        "extra",
        f"only frames with delta >= {config.DETAIL_DELTA} queue for detail reading",
        refs == [0, 3],
        f"queued {refs}, frame 1 already analysed and frame 2 has delta 3.0",
    )
    report.add(
        "extra",
        "an analysed grid leaves the queue",
        index.pending_analysis(conn, VIDEO_ID, tier="grid") == [],
    )
    unit = next(item for item in frames_pending if item["ref"] == 0)
    report.add(
        "extra",
        "a queued unit carries its path and overlapping transcript",
        unit["path"] == "/f/0.jpg"
        and [line["id"] for line in unit["transcript"]] == [1, 2, 3],
        f"{unit['path']} {[line['id'] for line in unit['transcript']]}",
    )
    limited = index.pending_analysis(conn, VIDEO_ID, limit=1)
    report.add(
        "extra",
        "limit truncates the queue",
        len(limited) == 1,
        str(len(limited)),
    )
    counts = index.list_videos(conn)[0]
    report.add(
        "extra",
        "list_videos reports counts and pending work",
        counts["sentences"] == 6
        and counts["frames"] == 4
        and counts["grids"] == 1
        and counts["speakers"] == 2
        and counts["pending"] == {"grid": 0, "frame": 2, "total": 2},
        f"{counts['sentences']}/{counts['frames']}/{counts['grids']} pending {counts['pending']}",
    )
    totals = index.stats(conn)
    report.add(
        "extra",
        "stats reports analyses per tier",
        totals["analyses"] == {"grid": 1, "frame": 1, "total": 2}
        and totals["duration_seconds"] == DURATION,
        str(totals["analyses"]),
    )


def check_stale_video_cannot_answer_from_old_rows(report: Report, conn: sqlite3.Connection) -> None:
    index.upsert_video(
        conn,
        video_id=VIDEO_ID,
        source=SOURCE,
        kind="local",
        title=TITLE,
        duration=DURATION,
        size=SIZE,
        mtime=MTIME,
        byte_digest="ffffffffffffffff",
        config_hash=CONFIG_HASH,
    )
    grandchildren = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("frame_sentences", "grid_cells")
    }
    remaining = index.stats(conn)
    report.add(
        "point 6",
        "a re-run deletes the parent row so CASCADE clears every child table",
        remaining["sentences"] == 0
        and remaining["frames"] == 0
        and remaining["grids"] == 0
        and remaining["analyses"]["total"] == 0,
        str(remaining),
    )
    report.add(
        "point 6",
        "no orphan frame or cell row survives to point at a deleted jpeg",
        grandchildren == {"frame_sentences": 0, "grid_cells": 0},
        str(grandchildren),
    )
    report.add(
        "point 6",
        "the video row itself survives the re-run with the new bytes",
        remaining["videos"] == 1,
        str(remaining["videos"]),
    )
    report.add(
        "extra",
        "the dropped rows are gone from FTS too",
        index.search(conn, "invoice") == [],
        str(index.search(conn, "invoice")),
    )


def check_idempotent_writes_keep_analyses(report: Report, db_path: Path) -> None:
    conn = index.connect(db_path.parent / "rerun.db")
    seed(conn)
    kept = index.record_analysis(
        conn, VIDEO_ID, tier="frame", ref=1, summary="detail", screen_text="invoice 203"
    )
    index.write_sentences(conn, VIDEO_ID, SENTENCES)
    index.write_frames(conn, VIDEO_ID, FRAMES)
    index.write_grids(conn, VIDEO_ID, GRIDS)
    survived = conn.execute(
        "SELECT COUNT(*) FROM analyses WHERE id = ?", (kept,)
    ).fetchone()[0]
    report.add(
        "extra",
        "re-running an unchanged stage does not destroy recorded analyses",
        survived == 1,
        f"{survived} row(s)",
    )
    index.write_frames(conn, VIDEO_ID, [frame for frame in FRAMES if frame["id"] != 1])
    dropped = conn.execute(
        "SELECT COUNT(*) FROM analyses WHERE id = ?", (kept,)
    ).fetchone()[0]
    report.add(
        "extra",
        "dropping a frame cascades away the analysis that pointed at it",
        dropped == 0,
        f"{dropped} row(s)",
    )
    conn.close()


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="vidwatch-index-"))
    report = Report()
    print(f"fixture source path: {SOURCE} (metadata only; no check in this file opens it)")
    try:
        db_path = work / "library.db"
        conn = check_migrate_is_idempotent(report, db_path)
        report.add(
            "extra",
            "default_db_path points at one shared library database",
            index.default_db_path().name == "library.db"
            and index.default_db_path().parent == config.WORK,
            str(index.default_db_path()),
        )
        check_connection_hardening(report, db_path, conn)
        seed(conn)
        check_staleness_gate(report, conn)
        check_grid_tier_cannot_carry_screen_text(report, conn)
        check_applicable_frame_is_the_last_stored_one(report, conn)
        check_full_text_search(report, conn)
        check_short_and_wildcard_queries(report, conn)
        check_work_queue(report, conn)
        check_idempotent_writes_keep_analyses(report, db_path)
        check_migration_is_atomic(report, work)
        check_newer_schema_is_refused(report, work)
        check_speech_backed_survives_storage(report, conn)
        check_old_database_gains_the_column(report, work)
        check_has_video_flag(report, work)
        check_fts_is_backfilled_by_migration(report, work)
        check_stale_video_cannot_answer_from_old_rows(report, conn)
        conn.close()
    finally:
        report.show()
        shutil.rmtree(work, ignore_errors=True)
    return 1 if report.failed() else 0


if __name__ == "__main__":
    raise SystemExit(main())
