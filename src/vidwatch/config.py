from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CHECKOUT = ROOT if (ROOT / "pyproject.toml").is_file() else None
APP_DIR_NAME = "vidwatch"
SETUP_COMMAND = "vidwatch setup"


def _platform_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / APP_DIR_NAME
    base = os.environ.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / APP_DIR_NAME


DATA_DIR = Path(
    os.environ.get("VIDWATCH_DATA_DIR", "").strip() or _platform_data_dir()
).expanduser()


def _user_dir(variable: str, name: str) -> Path:
    override = os.environ.get(variable, "").strip()
    if override:
        return Path(override).expanduser()
    if CHECKOUT is not None and (CHECKOUT / name).is_dir():
        return CHECKOUT / name
    return DATA_DIR / name


MODELS = _user_dir("VIDWATCH_MODELS", "models")
WORK = _user_dir("VIDWATCH_WORK", "work")

SEGMENTATION_MODEL = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMBEDDING_MODEL = MODELS / "wespeaker_en_voxceleb_CAM++.onnx"
WHISPER_MODEL = Path(
    os.environ.get("VIDWATCH_WHISPER_MODEL", "").strip()
    or MODELS / "ggml-large-v3-turbo-q5_0.bin"
).expanduser()
VAD_MODEL = Path(
    os.environ.get("VIDWATCH_VAD_MODEL", "").strip()
    or MODELS / "ggml-silero-v6.2.0.bin"
).expanduser()


SETUP_FIX = f"run `{SETUP_COMMAND}` to download the missing assets into {MODELS}"


def missing_asset(path: Path, label: str) -> str:
    return f"missing {label} at {path}; {SETUP_FIX}"


FRAME_WIDTH = 1024
CELL_WIDTH = 768
CELL_HEIGHT = 432
GRID_COLUMNS = 3
GRID_ROWS = 3
SCENE_THRESHOLD = 0.12
DEDUP_THRESHOLD = 2.0

WITHIN_SEGMENT_GAP = 0.0
SILENCE_FLOOR_SECONDS = 10.0
DETAIL_DELTA = 12.0

NUM_SPEAKERS = int(os.environ.get("VIDWATCH_NUM_SPEAKERS", -1))
CLUSTER_THRESHOLD = float(os.environ.get("VIDWATCH_CLUSTER_THRESHOLD", 0.8))

FFMPEG_CANDIDATES = (
    "/usr/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
    "/opt/homebrew/bin/ffmpeg",
)
FFPROBE_CANDIDATES = (
    "/usr/bin/ffprobe",
    "/usr/local/bin/ffprobe",
    "/opt/homebrew/bin/ffprobe",
)

INSTALL_FFMPEG = (
    "install ffmpeg (debian/ubuntu: apt install ffmpeg, fedora: dnf install ffmpeg, "
    "macos: brew install ffmpeg, windows: winget install Gyan.FFmpeg) and make sure it is "
    "on PATH"
)
INSTALL_FONT = (
    "install DejaVu Sans (debian/ubuntu: apt install fonts-dejavu-core, "
    "fedora: dnf install dejavu-sans-fonts, macos: brew install --cask font-dejavu, "
    "windows: it ships with the system)"
)


def _font_candidates() -> tuple[str, ...]:
    linux = (
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    if sys.platform == "darwin":
        return (
            str(Path.home() / "Library" / "Fonts" / "DejaVuSans.ttf"),
            "/Library/Fonts/DejaVuSans.ttf",
            "/opt/homebrew/share/fonts/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
        )
    if sys.platform == "win32":
        system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
        fonts = Path(system_root or "C:\\Windows") / "Fonts"
        return (
            str(fonts / "DejaVuSans.ttf"),
            str(fonts / "arial.ttf"),
            str(fonts / "segoeui.ttf"),
        )
    return linux


FONT_CANDIDATES = _font_candidates()


def _binaries(explicit: tuple[str, ...], name: str) -> list[str]:
    found = [path for path in explicit if Path(path).is_file()]
    from_path = shutil.which(name)
    if from_path and from_path not in found:
        found.append(from_path)
    return found


@lru_cache(maxsize=8)
def resolve_ffmpeg(*required_filters: str) -> str:
    candidates = _binaries(FFMPEG_CANDIDATES, "ffmpeg")
    if not candidates:
        raise RuntimeError(f"no ffmpeg binary found; {INSTALL_FFMPEG}")
    if not required_filters:
        return candidates[0]

    rejected: list[str] = []
    for binary in candidates:
        listing = subprocess.run(
            [binary, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        available = {
            parts[1]
            for line in (listing or "").splitlines()
            if len(parts := line.split()) > 1
        }
        missing = [name for name in required_filters if name not in available]
        if not missing:
            return binary
        rejected.append(f"{binary} lacks {','.join(missing)}")
    raise RuntimeError(
        "no ffmpeg carries the required filters: "
        + "; ".join(rejected)
        + f"; {INSTALL_FFMPEG}"
    )


@lru_cache(maxsize=1)
def resolve_ffprobe() -> str:
    candidates = _binaries(FFPROBE_CANDIDATES, "ffprobe")
    if not candidates:
        raise RuntimeError(f"no ffprobe binary found; it ships with ffmpeg, so {INSTALL_FFMPEG}")
    return candidates[0]


def _fc_match() -> str | None:
    if not shutil.which("fc-match"):
        return None
    probe = subprocess.run(
        ["fc-match", "-f", "%{file}", "DejaVu Sans"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if probe.returncode == 0 and probe.stdout.strip():
        return probe.stdout.strip()
    return None


@lru_cache(maxsize=1)
def resolve_font() -> str:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return path
    matched = _fc_match()
    if matched:
        return matched
    raise RuntimeError(
        "no TrueType font found for timestamp labels; "
        + INSTALL_FONT
        + " so that one of these exists: "
        + ", ".join(FONT_CANDIDATES)
    )
