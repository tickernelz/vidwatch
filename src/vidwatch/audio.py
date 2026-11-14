from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

from . import config

WAV_CHANNELS = 1
WAV_SAMPLE_RATE = 16000
WAV_SAMPLE_WIDTH = 2


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(video: Path) -> dict:
    source = Path(video).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"no such media file: {source}")

    done = _run(
        [
            config.resolve_ffprobe(),
            "-hide_banner",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(source),
        ]
    )
    if done.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {source}: {done.stderr.strip()}")

    parsed = json.loads(done.stdout)
    streams = parsed.get("streams", [])
    container = parsed.get("format", {})
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    picture = video_streams[0] if video_streams else {}

    duration = _first_duration(container, picture, audio_streams)
    if duration is None:
        raise RuntimeError(f"ffprobe reported no duration for {source}")

    return {
        "path": str(source),
        "duration": duration,
        "width": int(picture.get("width") or 0),
        "height": int(picture.get("height") or 0),
        "codec": picture.get("codec_name") or "",
        "has_video": bool(video_streams),
        "has_audio": bool(audio_streams),
        "size": int(container.get("size") or source.stat().st_size),
    }


def _first_duration(container: dict, picture: dict, audio_streams: list[dict]) -> float | None:
    for holder in (container, picture, *audio_streams):
        raw = holder.get("duration")
        if raw in (None, "", "N/A"):
            continue
        try:
            seconds = float(raw)
        except ValueError:
            continue
        if seconds > 0:
            return seconds
    return None


def extract_wav(video: Path, out_path: Path) -> Path:
    source = Path(video).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"no such media file: {source}")

    target = Path(out_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    done = _run(
        [
            config.resolve_ffmpeg(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            str(WAV_CHANNELS),
            "-ar",
            str(WAV_SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(target),
        ]
    )
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to extract audio from {source}: {done.stderr.strip()}")

    return _verified(target)


def _verified(wav_path: Path) -> Path:
    with wave.open(str(wav_path), "rb") as handle:
        shape = (handle.getnchannels(), handle.getsampwidth(), handle.getframerate())
    if shape != (WAV_CHANNELS, WAV_SAMPLE_WIDTH, WAV_SAMPLE_RATE):
        raise RuntimeError(
            f"{wav_path} is {shape[0]}ch/{shape[1] * 8}bit/{shape[2]}Hz, "
            f"needs {WAV_CHANNELS}ch/{WAV_SAMPLE_WIDTH * 8}bit/{WAV_SAMPLE_RATE}Hz"
        )
    return wav_path


def duration_seconds(wav_path: Path) -> float:
    with wave.open(str(Path(wav_path).resolve()), "rb") as handle:
        return handle.getnframes() / handle.getframerate()
