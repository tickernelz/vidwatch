from __future__ import annotations

import bisect
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from . import audio, config, grid, index, speakers
from .asr import transcribe
from .frames import (
    Frame,
    dedup,
    extract,
    finalise,
    map_sentences,
    plan_candidates,
    scene_change_times,
    write_manifest,
)
from .source import config_hash, resolve

STAGES = ("probe", "audio", "asr", "diarize", "frames", "grids", "index")

STATE_NAME = "state.json"
TRANSCRIPT_NAME = "transcript.json"
FRAMES_NAME = "frames.json"
GRIDS_NAME = "grids.json"
AUDIO_NAME = "audio.wav"
ASR_DIR = "asr"
FRAMES_DIR = "frames"
GRIDS_DIR = "grids"
PRIVATE_DIR = 0o700
PRIVATE_FILE = 0o600
FIRST_FRAME_DELTA = 255.0
MAX_FAILED_FRACTION = 0.1


def load_state(work: Path) -> dict:
    path = Path(work) / STATE_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(work: Path, state: dict) -> None:
    directory = _private_dir(Path(work))
    path = directory / STATE_NAME
    staging = directory / f"{STATE_NAME}.writing"
    staging.write_text(json.dumps(state, indent=1), encoding="utf-8")
    staging.chmod(PRIVATE_FILE)
    os.replace(staging, path)


def probe_identity(source: str) -> dict:
    resolved = resolve(source, config.WORK)
    measured = audio.probe(resolved["video"])
    return {
        **resolved,
        "video": str(resolved["video"]),
        "duration": float(measured["duration"]),
        "width": int(measured["width"]),
        "height": int(measured["height"]),
        "config_hash": config_hash(),
    }


def run(
    source: str,
    *,
    force: bool = False,
    progress=None,
    num_speakers: int | None = None,
) -> dict:
    _private_dir(config.WORK)
    resolved = resolve(source, config.WORK)
    video = resolved["video"]
    video_id = resolved["video_id"]
    work = _private_dir(config.WORK / video_id)
    requested_clusters = config.NUM_SPEAKERS if num_speakers is None else int(num_speakers)
    clusters_are_people = requested_clusters >= 1
    settings = config_hash(requested_clusters)

    state = load_state(work)
    indexed = _indexed_status(resolved, settings)
    if force or not state or state.get("config_hash") != settings or indexed == "stale":
        state = _empty_state(resolved, settings)
        save_state(work, state)
    if state.get("source") != resolved["source"]:
        state["source"] = resolved["source"]
        save_state(work, state)

    notify = progress if callable(progress) else _ignore_progress
    resuming = any(_completed(state, name) for name in STAGES)
    ran_any_stage = False

    def stage(name: str, produce, restore, artifact: Path | None = None):
        nonlocal ran_any_stage
        reusable = (
            not ran_any_stage
            and _completed(state, name)
            and (artifact is None or artifact.exists())
        )
        if reusable:
            stored = state["stages"][name]["detail"]
            notify(name, {**stored, "skipped": True})
            return restore(stored)
        started = time.monotonic()
        try:
            detail, payload = produce()
        except Exception as failure:
            _record(
                state,
                work,
                name,
                False,
                {"error": f"{type(failure).__name__}: {failure}"},
            )
            raise
        detail = {
            **detail,
            "video_id": video_id,
            "seconds": round(time.monotonic() - started, 3),
        }
        _record(state, work, name, True, detail)
        ran_any_stage = True
        notify(name, detail)
        return payload

    def probe_stage():
        measured = audio.probe(video)
        detail = {
            "duration": float(measured["duration"]),
            "width": int(measured["width"]),
            "height": int(measured["height"]),
            "codec": measured.get("codec"),
            "has_audio": bool(measured.get("has_audio", True)),
            "has_video": bool(measured.get("has_video", True)),
            "kind": resolved["kind"],
            "title": resolved["title"],
            "byte_digest": resolved["byte_digest"],
            "size": resolved["size"],
            "mtime": resolved["mtime"],
        }
        return detail, detail

    probed = stage("probe", probe_stage, lambda stored: stored)
    duration = float(probed["duration"])
    if "has_video" in probed:
        has_video = bool(probed["has_video"])
    else:
        has_video = bool(audio.probe(video).get("has_video", True))

    report = {
        "video_id": video_id,
        "source": resolved["source"],
        "kind": resolved["kind"],
        "title": resolved["title"],
        "work_dir": str(work),
        "duration": duration,
        "has_video": has_video,
        "config_hash": settings,
        "reused": False,
        "voice_clusters_are_people": clusters_are_people,
    }
    if not clusters_are_people:
        report["voice_clusters_note"] = speakers.AUTO_CLUSTER_WARNING

    if not force and not resuming and indexed == "fresh":
        report.update(reused=True, stages=state["stages"])
        notify("done", dict(report))
        return report

    wav_path = work / AUDIO_NAME

    def audio_stage():
        written = Path(audio.extract_wav(video, wav_path))
        written.chmod(PRIVATE_FILE)
        return {"path": str(written), "bytes": written.stat().st_size}, written

    wav = stage(
        "audio",
        audio_stage,
        lambda stored: Path(stored["path"]),
        artifact=wav_path,
    )

    transcript_path = work / TRANSCRIPT_NAME

    def asr_stage():
        result = transcribe(wav, _private_dir(work / ASR_DIR))
        spoken = result["sentences"]
        if not spoken:
            raise RuntimeError(f"transcription of {wav} produced no sentences")
        _write_transcript(transcript_path, resolved, duration, spoken, result)
        detail = {
            "sentences": len(spoken),
            "backend": result.get("backend"),
            "language": result.get("language"),
            "realtime_factor": result.get("realtime_factor"),
            "word_timestamps": bool(result.get("word_timestamps", False)),
        }
        return detail, spoken

    sentences = stage(
        "asr",
        asr_stage,
        lambda stored: _read_sentences(transcript_path),
        artifact=transcript_path,
    )

    def diarize_stage():
        turns = speakers.diarize(
            wav,
            config.SEGMENTATION_MODEL,
            config.EMBEDDING_MODEL,
            num_speakers=requested_clusters,
            cluster_threshold=config.CLUSTER_THRESHOLD,
        )
        labelled = speakers.label_sentences(sentences, turns)
        unbacked = sum(1 for item in labelled if not item["speech_backed"])
        confidence = speakers.confidence_summary(labelled)
        _write_transcript(transcript_path, resolved, duration, labelled)
        detail = {
            "turns": len(turns),
            "voice_clusters": len({turn.speaker for turn in turns}),
            "voice_clusters_are_people": clusters_are_people,
            **confidence,
            "speaker_labels_note": speakers.LABEL_METHOD_NOTE,
            "num_speakers_requested": requested_clusters,
            "cluster_threshold": config.CLUSTER_THRESHOLD,
            "min_duration_on": speakers.MIN_DURATION_ON,
            "sentences_without_speech_backing": unbacked,
        }
        if not clusters_are_people:
            detail["voice_clusters_note"] = speakers.AUTO_CLUSTER_WARNING
        return detail, labelled

    sentences = stage(
        "diarize",
        diarize_stage,
        lambda stored: _read_sentences(transcript_path),
        artifact=transcript_path,
    )

    diarized = state["stages"]["diarize"]["detail"]
    for key in ("median_confidence", "min_confidence", "fraction_below_0_75"):
        report[key] = diarized.get(key)
    report["speaker_labels_note"] = diarized.get(
        "speaker_labels_note", speakers.LABEL_METHOD_NOTE
    )

    frames_path = work / FRAMES_NAME

    def frames_stage():
        anchors = [float(sentence["start"]) for sentence in sentences]
        inside = [anchor for anchor in anchors if 0.0 <= anchor < duration]

        if not has_video:
            _write_json(frames_path, [])
            return {
                "has_video": False,
                "reason": "no video stream, so there are no frames to extract",
                "scene_points": 0,
                "anchors": len(inside),
                "anchors_outside_duration": len(anchors) - len(inside),
                "requested": 0,
                "extracted": 0,
                "failed": 0,
                "kept": 0,
                "detail_candidates": 0,
            }, []

        scene_started = time.monotonic()
        scene_times = scene_change_times(video, config.SCENE_THRESHOLD)
        scene_seconds = round(time.monotonic() - scene_started, 3)

        plan = plan_candidates(inside, scene_times, duration, config.WITHIN_SEGMENT_GAP)
        extract_started = time.monotonic()
        extraction = extract(video, plan, work, config.FRAME_WIDTH)
        extract_seconds = round(time.monotonic() - extract_started, 3)
        if (
            not extraction.frames
            or extraction.failed > extraction.requested * MAX_FAILED_FRACTION
        ):
            raise RuntimeError(
                f"{extraction.failed} of {extraction.requested} planned frames"
                f" of {video} failed to extract"
            )
        _require_chronological(extraction.frames)

        kept = dedup(extraction.frames, config.DEDUP_THRESHOLD)
        _seal_deltas(kept)
        kept, mapping = map_sentences(kept, sentences)
        _bind_frames(sentences, mapping)
        kept = finalise(kept, work)
        _private_dir(work / FRAMES_DIR)
        _write_json(write_manifest(kept, work), _frame_records(kept))
        _write_transcript(transcript_path, resolved, duration, sentences)

        detail = {
            "scene_points": len(scene_times),
            "scene_seconds": scene_seconds,
            "anchors": len(inside),
            "anchors_outside_duration": len(anchors) - len(inside),
            "requested": extraction.requested,
            "extracted": len(extraction.frames),
            "failed": extraction.failed,
            "extract_seconds": extract_seconds,
            "kept": len(kept),
            "detail_candidates": _detail_candidates(kept),
        }
        return detail, kept

    kept = stage(
        "frames",
        frames_stage,
        lambda stored: _read_frames(frames_path),
        artifact=frames_path,
    )

    grids_path = work / GRIDS_NAME

    def grids_stage():
        sheet_dir = _private_dir(work / GRIDS_DIR)
        per_sheet = config.GRID_COLUMNS * config.GRID_ROWS
        sheets = []
        for start in range(0, len(kept), per_sheet):
            number = start // per_sheet
            sheet = grid.compose(
                kept[start : start + per_sheet],
                sheet_dir / f"sheet_{number:03d}.jpg",
                config.GRID_COLUMNS,
                config.CELL_WIDTH,
                config.CELL_HEIGHT,
            )
            sheets.append(_sheet_record(number, sheet))
        _write_json(grids_path, sheets)
        detail = {
            "sheets": len(sheets),
            "cell_width": config.CELL_WIDTH,
            "cell_height": config.CELL_HEIGHT,
            "per_sheet": per_sheet,
        }
        return detail, sheets

    grids = stage(
        "grids",
        grids_stage,
        lambda stored: json.loads(grids_path.read_text(encoding="utf-8")),
        artifact=grids_path,
    )

    frame_records = _frame_records(kept)

    def index_stage():
        connection = index.connect(index.default_db_path())
        try:
            index.upsert_video(
                connection,
                video_id=video_id,
                source=resolved["source"],
                kind=resolved["kind"],
                title=resolved["title"],
                duration=duration,
                size=resolved["size"],
                mtime=resolved["mtime"],
                byte_digest=resolved["byte_digest"],
                config_hash=settings,
                has_video=has_video,
            )
            index.write_sentences(connection, video_id, sentences)
            index.write_frames(connection, video_id, frame_records)
            index.write_grids(connection, video_id, grids)
        finally:
            connection.close()
        detail = {
            "sentences": len(sentences),
            "frames": len(frame_records),
            "grids": len(grids),
            "database": str(index.default_db_path()),
        }
        return detail, detail

    stage("index", index_stage, lambda stored: stored)

    report.update(
        reused=not ran_any_stage,
        sentences=len(sentences),
        voice_clusters=_voice_cluster_count(sentences),
        frames=len(frame_records),
        grids=len(grids),
        detail_candidates=_detail_candidates(kept),
        stages=state["stages"],
    )
    notify("done", dict(report))
    return report


def _ignore_progress(stage_name: str, detail: dict) -> None:
    return None


def _indexed_status(resolved: dict, settings: str) -> str:
    connection = index.connect(index.default_db_path())
    try:
        return index.video_status(
            connection,
            video_id=resolved["video_id"],
            size=resolved["size"],
            mtime=resolved["mtime"],
            byte_digest=resolved["byte_digest"],
            config_hash=settings,
        )
    finally:
        connection.close()


def _empty_state(resolved: dict, settings: str) -> dict:
    return {
        "video_id": resolved["video_id"],
        "source": resolved["source"],
        "stages": {},
        "config_hash": settings,
    }


def _completed(state: dict, name: str) -> bool:
    entry = state.get("stages", {}).get(name)
    return bool(entry and entry.get("done"))


def _record(state: dict, work: Path, name: str, done: bool, detail: dict) -> None:
    state["stages"][name] = {
        "done": done,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detail": detail,
    }
    save_state(work, state)


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(PRIVATE_DIR)
    return path


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    path.chmod(PRIVATE_FILE)
    return path


def _write_transcript(
    path: Path,
    resolved: dict,
    duration: float,
    sentences: list[dict],
    asr_result: dict | None = None,
) -> Path:
    previous = {}
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8")).get("asr", {})
    described = asr_result or {}
    return _write_json(
        path,
        {
            "video_id": resolved["video_id"],
            "source": resolved["source"],
            "title": resolved["title"],
            "duration": duration,
            "asr": {
                key: described.get(key, previous.get(key))
                for key in ("backend", "language", "realtime_factor", "word_timestamps")
            },
            "sentences": sentences,
        },
    )


def _read_sentences(path: Path) -> list[dict]:
    sentences = json.loads(path.read_text(encoding="utf-8"))["sentences"]
    if not sentences:
        raise RuntimeError(f"{path} carries no sentences")
    return sentences


def _require_chronological(candidates: list[Frame]) -> None:
    times = [frame.t_seconds for frame in candidates]
    if times != sorted(times):
        raise RuntimeError(
            "frame candidates reached dedup out of time order, so neighbours are wrong"
        )


def _seal_deltas(kept: list[Frame]) -> None:
    if not kept:
        raise RuntimeError("dedup kept no frame")
    opening = kept[0]
    if opening.delta is None:
        opening.delta = FIRST_FRAME_DELTA
    unmeasured = [frame.id for frame in kept[1:] if frame.delta is None]
    if unmeasured:
        raise RuntimeError(
            f"frames kept without a signature difference: {unmeasured[:10]}"
        )


def _detail_candidates(kept: list[Frame]) -> int:
    return sum(1 for frame in kept if float(frame.delta) >= config.DETAIL_DELTA)



def _voice_cluster_count(sentences: list[dict]) -> int:
    return len(
        {
            sentence["speaker"]
            for sentence in sentences
            if sentence.get("speaker") is not None
        }
    )


def _bind_frames(sentences: list[dict], mapping: dict[int, int]) -> None:
    unmapped = []
    for sentence in sentences:
        frame_id = mapping.get(int(sentence["id"]))
        if frame_id is None:
            unmapped.append(int(sentence["id"]))
            continue
        sentence["frame_id"] = int(frame_id)
    if unmapped:
        raise RuntimeError(f"sentences left without a frame: {unmapped[:10]}")


def _frame_records(kept: list[Frame]) -> list[dict]:
    return [
        {
            "id": frame.id,
            "path": str(frame.path),
            "t_seconds": frame.t_seconds,
            "reason": frame.reason,
            "sentence_ids": frame.sentence_ids,
            "delta": float(frame.delta),
        }
        for frame in kept
    ]


def _read_frames(path: Path) -> list[Frame]:
    return [
        Frame(
            id=int(record["id"]),
            path=Path(record["path"]),
            t_seconds=float(record["t_seconds"]),
            reason=record["reason"],
            sentence_ids=[int(value) for value in record["sentence_ids"]],
            delta=float(record["delta"]),
        )
        for record in json.loads(path.read_text(encoding="utf-8"))
    ]


def _sheet_record(number: int, sheet) -> dict:
    return {
        "idx": number,
        "path": str(sheet.path),
        "cells": [
            {
                "position": cell.position,
                "frame_id": cell.frame_id,
                "t_seconds": cell.t_seconds,
                "label": cell.label,
            }
            for cell in sheet.cells
        ],
        "cell_width": sheet.cell_width,
        "cell_height": sheet.cell_height,
        "columns": sheet.columns,
        "rows": sheet.rows,
    }
