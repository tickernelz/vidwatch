from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from . import asr, config, frames, speakers

HEAD_TAIL_BYTES = 1 << 20
VIDEO_ID_CHARS = 16
CONFIG_HASH_CHARS = 12

URL_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
MEDIA_SUFFIXES = (
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".m4v",
    ".avi",
    ".flv",
    ".ts",
    ".m4a",
    ".mp3",
    ".opus",
    ".wav",
)


def is_url(text: str) -> bool:
    return URL_SCHEME.match(text.strip()) is not None


def byte_identity(path: Path) -> dict:
    absolute = Path(path).expanduser().resolve()
    stat = absolute.stat()
    digest = hashlib.sha256(str(stat.st_size).encode())
    with absolute.open("rb") as handle:
        digest.update(handle.read(HEAD_TAIL_BYTES))
        if stat.st_size > HEAD_TAIL_BYTES:
            handle.seek(max(stat.st_size - HEAD_TAIL_BYTES, HEAD_TAIL_BYTES))
            digest.update(handle.read(HEAD_TAIL_BYTES))
    byte_digest = digest.hexdigest()
    return {
        "video_id": byte_digest[:VIDEO_ID_CHARS],
        "byte_digest": byte_digest,
        "size": stat.st_size,
        "mtime": round(stat.st_mtime, 3),
    }


def config_hash(num_speakers: int | None = None) -> str:
    knobs = {
        "beam_size": asr.BEAM_SIZE,
        "threads": asr.THREADS,
        "vad_model": config.VAD_MODEL.name,
        "cell_height": config.CELL_HEIGHT,
        "cell_width": config.CELL_WIDTH,
        "cluster_threshold": config.CLUSTER_THRESHOLD,
        "dedup_threshold": config.DEDUP_THRESHOLD,
        "detail_delta": config.DETAIL_DELTA,
        "frame_width": config.FRAME_WIDTH,
        "grid_columns": config.GRID_COLUMNS,
        "grid_rows": config.GRID_ROWS,
        "mapping_jitter": frames.MAPPING_JITTER,
        "min_duration_off": speakers.MIN_DURATION_OFF,
        "min_duration_on": speakers.MIN_DURATION_ON,
        "num_speakers": config.NUM_SPEAKERS if num_speakers is None else int(num_speakers),
        "scene_threshold": config.SCENE_THRESHOLD,
        "signature_side": frames.THUMB,
        "silence_floor_seconds": config.SILENCE_FLOOR_SECONDS,
        "whisper_model": config.WHISPER_MODEL.name,
        "whisper_model_bytes": (
            config.WHISPER_MODEL.stat().st_size if config.WHISPER_MODEL.is_file() else 0
        ),
        "within_segment_gap": config.WITHIN_SEGMENT_GAP,
    }
    serialised = json.dumps(knobs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialised.encode()).hexdigest()[:CONFIG_HASH_CHARS]


def resolve(source: str, work_root: Path) -> dict:
    if is_url(source):
        return _resolve_url(source, work_root)
    return _resolve_local(source)


def _resolve_local(source: str) -> dict:
    video = Path(source).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"not a readable video file: {video}")
    return {
        "kind": "local",
        "video": video,
        "source": str(video),
        "title": video.stem,
        **byte_identity(video),
    }


def _resolve_url(source: str, work_root: Path) -> dict:
    from . import audio

    url = _normalised(source)
    slot = _download_slot(work_root, url)
    video = _existing_media(slot) or _download(url, slot)
    info = _info_json(slot)
    duration = float(info.get("duration") or audio.probe(video)["duration"])
    digest = hashlib.sha256(f"{url}\n{duration:.3f}".encode()).hexdigest()
    stat = video.stat()
    return {
        "kind": "url",
        "video": video,
        "source": url,
        "title": info.get("title") or video.stem,
        "video_id": digest[:VIDEO_ID_CHARS],
        "byte_digest": digest,
        "size": stat.st_size,
        "mtime": round(stat.st_mtime, 3),
    }


def _normalised(url: str) -> str:
    parts = urlsplit(url.strip())
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def _download_slot(work_root: Path, url: str) -> Path:
    fingerprint = hashlib.sha256(url.encode()).hexdigest()[:VIDEO_ID_CHARS]
    slot = Path(work_root).expanduser().resolve() / "downloads" / fingerprint
    slot.mkdir(parents=True, exist_ok=True)
    slot.chmod(0o700)
    return slot


def _existing_media(slot: Path) -> Path | None:
    for path in sorted(slot.iterdir()):
        if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES:
            return path
    return None


def _download(url: str, slot: Path) -> Path:
    binary = shutil.which("yt-dlp")
    if binary is None:
        raise RuntimeError("URL sources need yt-dlp on PATH and it was not found")
    proc = subprocess.run(
        [
            binary,
            "--no-playlist",
            "--no-progress",
            "--write-info-json",
            "-f",
            "bv*+ba/b",
            "-o",
            str(slot / "source.%(ext)s"),
            "--",
            url,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    video = _existing_media(slot)
    if proc.returncode != 0 or video is None:
        raise RuntimeError(f"yt-dlp failed for {url}: {proc.stderr.strip()[:400]}")
    return video


def _info_json(slot: Path) -> dict:
    for path in sorted(slot.glob("*.info.json")):
        return json.loads(path.read_text(encoding="utf-8"))
    return {}
