from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import config
from .audio import WAV_CHANNELS, WAV_SAMPLE_RATE, WAV_SAMPLE_WIDTH, duration_seconds

BACKENDS = ("windows-vulkan", "linux-vulkan", "cpu")
OPT_IN_BACKENDS: tuple[str, ...] = ("cpu",)

BACKEND_ENV = "VIDWATCH_ASR_BACKEND"
WHISPER_CLI_ENV = "VIDWATCH_WHISPER_CLI"
WINDOWS_STAGE_ENV = "VIDWATCH_WINDOWS_STAGE"

WINDOWS_HOST = sys.platform == "win32"
POSIX_EXECUTABLE = "whisper-cli"
WINDOWS_EXECUTABLE = "whisper-cli.exe"

BENCH_DIR_NAME = "bench"
BENCH_LAYOUT = {
    "windows-vulkan": ("win-vk", WINDOWS_EXECUTABLE),
    "linux-vulkan": ("lin-vk", "whisper-v1.8.4-linux-vulkan-x86_64", POSIX_EXECUTABLE),
    "cpu": ("lin-cpu", "whisper-v1.8.4-linux-cpu-x86_64", POSIX_EXECUTABLE),
}

WHISPER_CLI_CANDIDATES = (
    Path("/opt/homebrew/bin") / POSIX_EXECUTABLE,
    Path("/usr/local/bin") / POSIX_EXECUTABLE,
    Path("/usr/bin") / POSIX_EXECUTABLE,
)


def _whisper_cli_install() -> str:
    reach = f"then put {POSIX_EXECUTABLE} on PATH or point {WHISPER_CLI_ENV} at it"
    if sys.platform == "darwin":
        return (
            "whisper.cpp publishes no macos binary, so install it yourself with "
            "`brew install whisper-cpp` or build https://github.com/ggml-org/whisper.cpp, "
            + reach
        )
    return (
        "install whisper.cpp from https://github.com/ggml-org/whisper.cpp/releases or build "
        "it, " + reach
    )


WHISPER_CLI_INSTALL = _whisper_cli_install()

WINDOWS_MOUNT = Path("/mnt")
WINDOWS_STAGE_NAME = "vidwatch-work"
WINDOWS_SYSTEM_PROFILES = frozenset(
    {"all users", "default", "default user", "defaultaccount", "public", "devtoolsuser"}
)
WINDOWS_STAGE_MISSING = f"no windows user profile found under {WINDOWS_MOUNT}"
WINDOWS_STAGE_FIX = (
    f"set {WINDOWS_STAGE_ENV} to a staging directory on a mounted windows drive"
)
CPUS_ENV = "VIDWATCH_ASR_CPUS"
CPUS_ALL = "all"
HYBRID_EFFICIENCY_CPUS = Path("/sys/devices/cpu_atom/cpus")
LOW_PRIORITY = ("nice", "-n", "10") if shutil.which("nice") else ()
NOT_WSL = "windows-vulkan runs the windows build through WSL interop and this host is not WSL"
NOT_WSL_FIX = "use the linux-vulkan backend"
VAD_MODEL_SIZE = "885 KB"
WINDOWS_MODEL_NAME = "model.bin"
WINDOWS_VAD_NAME = "vad.bin"
STAGING_PREFIX = "vidwatch-"

DTW_MODEL_BY_FILENAME_MARKER = (
    ("large-v3-turbo", "large.v3.turbo"),
    ("large-v3", "large.v3"),
    ("large-v2", "large.v2"),
    ("medium", "medium"),
    ("small", "small"),
    ("base", "base"),
    ("tiny", "tiny"),
)
UNDER_WSL = bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()
DTW_UNAFFORDABLE_WITHOUT_FLASH_ATTENTION = ("linux-vulkan",) if UNDER_WSL else ()
GRAPH_UNSCHEDULABLE = {"linux-vulkan": ("large.v3",)} if UNDER_WSL else {}
GRAPH_UNSCHEDULABLE_FIX = (
    "use the windows-vulkan backend, or set VIDWATCH_WHISPER_MODEL to a turbo build"
)

BEAM_SIZE = 1
PLAUSIBLE_WORDS_PER_MINUTE_FLOOR = 60.0
THREADS = min(os.cpu_count() or 4, 8)
PROBE_TIMEOUT = 240.0
PROBE_CLIP_SECONDS = 1
RUN_TIMEOUT_FLOOR = 600.0
RUN_TIMEOUT_PER_AUDIO_SECOND = 8.0
PHANTOM_TOLERANCE = 1.0

SPECIAL_TOKEN = re.compile(r"^\[_.*\]$")
TOTAL_TIME = re.compile(r"total time\s*=\s*([0-9.]+)\s*ms")
DETECTED_LANGUAGE = re.compile(r"auto-detected language:\s*([a-zA-Z-]+)")
STAGED_BY_DEAD_RUN = re.compile(rf"^{STAGING_PREFIX}.+-(\d+)\.(?:wav|json)$")


def dtw_model_for(model_path: Path) -> str:
    name = model_path.name
    for marker, dtw in DTW_MODEL_BY_FILENAME_MARKER:
        if marker in name:
            return dtw
    raise RuntimeError(
        f"cannot derive a --dtw alignment model from {name}; word timestamps would be "
        f"silently disabled, so refusing to guess"
    )


@dataclass
class _Launch:
    argv: list[str]
    env: dict[str, str]
    cwd: str | None
    json_path: Path
    scratch: list[Path] = field(default_factory=list)


def _executable_names(name: str) -> tuple[str, ...]:
    if name == "windows-vulkan":
        return (WINDOWS_EXECUTABLE,)
    if WINDOWS_HOST:
        return (POSIX_EXECUTABLE, WINDOWS_EXECUTABLE)
    return (POSIX_EXECUTABLE,)


def _runnable_here(name: str, binary: Path) -> bool:
    windows_image = binary.name.lower().endswith(".exe")
    if name == "windows-vulkan":
        return windows_image
    return WINDOWS_HOST or not windows_image


def _override_binary() -> Path | None:
    raw = os.environ.get(WHISPER_CLI_ENV, "").strip()
    return Path(raw).expanduser() if raw else None


def _bench_binary(name: str) -> Path | None:
    if config.CHECKOUT is None:
        return None
    return config.CHECKOUT.joinpath(BENCH_DIR_NAME, *BENCH_LAYOUT[name])


def _binary(name: str) -> Path | None:
    if name not in BACKENDS:
        raise ValueError(
            f"unknown asr backend {name!r}, expected one of {', '.join(BACKENDS)}"
        )
    override = _override_binary()
    if override is not None and _runnable_here(name, override) and override.is_file():
        return override
    for candidate in _executable_names(name):
        found = shutil.which(candidate)
        if found:
            return Path(found)
    for prefixed in WHISPER_CLI_CANDIDATES:
        if _runnable_here(name, prefixed) and prefixed.is_file():
            return prefixed
    bench = _bench_binary(name)
    return bench if bench is not None and bench.is_file() else None


def _missing_binary(name: str) -> tuple[str, str]:
    override = _override_binary()
    if override is not None and not override.is_file():
        return (f"{WHISPER_CLI_ENV}={override} is not a file", WHISPER_CLI_INSTALL)
    wanted = " or ".join(_executable_names(name))
    return (f"no {wanted} found via {_searched(name)}", WHISPER_CLI_INSTALL)


def _searched(name: str) -> str:
    places = [WHISPER_CLI_ENV, "PATH"]
    places += [
        str(path.parent)
        for path in WHISPER_CLI_CANDIDATES
        if _runnable_here(name, path)
    ]
    bench = _bench_binary(name)
    if bench is not None:
        places.append(str(bench))
    return ", ".join(places[:-1]) + f" or {places[-1]}"


def _no_binary_reason(name: str) -> str:
    return "; ".join(_missing_binary(name))


def _opt_in_hint(name: str) -> str:
    return f"available but opt-in: run it with {BACKEND_ENV}={name}"


def _require_binary(name: str) -> Path:
    binary = _binary(name)
    if binary is None:
        raise RuntimeError(f"asr backend {name} is unusable: {_no_binary_reason(name)}")
    return binary


def _windows_user_profiles() -> list[Path]:
    profiles: list[Path] = []
    try:
        drives = sorted(item for item in WINDOWS_MOUNT.iterdir() if len(item.name) == 1)
    except OSError:
        return profiles
    for drive in drives:
        users = drive / "Users"
        try:
            entries = sorted(users.iterdir()) if users.is_dir() else []
        except OSError:
            continue
        profiles += [
            entry
            for entry in entries
            if entry.name.lower() not in WINDOWS_SYSTEM_PROFILES and entry.is_dir()
        ]
    return profiles


def windows_stage() -> Path | None:
    explicit = os.environ.get(WINDOWS_STAGE_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    profiles = _windows_user_profiles()
    return profiles[0] / WINDOWS_STAGE_NAME if len(profiles) == 1 else None


def _require_windows_stage() -> Path:
    stage = windows_stage()
    if stage is None:
        raise RuntimeError(f"{WINDOWS_STAGE_MISSING}; {WINDOWS_STAGE_FIX}")
    return stage


def _windows_drive(stage: Path) -> Path | None:
    parts = stage.parts
    if len(parts) < 3 or parts[1] != "mnt" or len(parts[2]) != 1:
        return None
    return Path(*parts[:3])


def _windows_path(path: Path) -> str:
    parts = Path(path).resolve().parts
    if len(parts) < 3 or parts[1] != "mnt" or len(parts[2]) != 1:
        raise RuntimeError(f"{path} is not on a mounted windows drive")
    return f"{parts[2].upper()}:\\" + "\\".join(parts[3:])


def _unavailable(name: str) -> tuple[str, str] | None:
    if _binary(name) is None:
        return _missing_binary(name)
    model = config.WHISPER_MODEL
    if not model.is_file():
        return (f"missing whisper model at {model}", config.SETUP_FIX)
    vad = config.VAD_MODEL
    if not vad.is_file():
        return (
            f"missing whisper VAD model at {vad} ({VAD_MODEL_SIZE}); without it whisper "
            "silently drops most speech in quiet stretches",
            config.SETUP_FIX,
        )
    if dtw_model_for(model) in GRAPH_UNSCHEDULABLE.get(name, ()):
        return (
            f"{name} aborts in ggml_backend_sched on {model.name}",
            GRAPH_UNSCHEDULABLE_FIX,
        )
    if name == "windows-vulkan":
        if not UNDER_WSL:
            return (NOT_WSL, NOT_WSL_FIX)
        stage = windows_stage()
        if stage is None:
            return (WINDOWS_STAGE_MISSING, WINDOWS_STAGE_FIX)
        drive = _windows_drive(stage)
        if drive is None:
            return (
                f"staging dir {stage} is not on a mounted windows drive",
                WINDOWS_STAGE_FIX,
            )
        if not drive.is_dir():
            return (
                f"no mounted windows drive at {drive} for staging dir {stage}",
                WINDOWS_STAGE_FIX,
            )
    return None


def _joined(blocked: tuple[str, str]) -> str:
    return "; ".join(part for part in blocked if part)


def _unavailable_reason(name: str) -> str | None:
    blocked = _unavailable(name)
    return None if blocked is None else _joined(blocked)


def _auto_order() -> list[str]:
    candidates = [name for name in BACKENDS if name not in OPT_IN_BACKENDS]
    return sorted(candidates, key=lambda name: not _word_timestamps_affordable(name))


def _upgrade_for(name: str, ready_opt_in: list[str]) -> str:
    if _word_timestamps_affordable(name) or not ready_opt_in:
        return ""
    return ready_opt_in[0]


def _available_note(name: str, upgrade: str) -> str:
    if name in OPT_IN_BACKENDS:
        return _opt_in_hint(name)
    if upgrade:
        return (
            f"no word timestamps on this backend; set {BACKEND_ENV}={upgrade} to get them"
        )
    return ""


def available_backends() -> list[dict]:
    blocked = {name: _unavailable(name) for name in BACKENDS}
    ready_opt_in = [
        name
        for name in OPT_IN_BACKENDS
        if blocked[name] is None and _word_timestamps_affordable(name)
    ]
    listing = []
    for name in BACKENDS:
        stopped = blocked[name]
        binary = _binary(name)
        upgrade = _upgrade_for(name, ready_opt_in)
        listing.append(
            {
                "name": name,
                "path": str(binary) if binary else "",
                "available": stopped is None,
                "reason": _joined(stopped) if stopped else _available_note(name, upgrade),
                "word_timestamps": _word_timestamps_affordable(name),
                "opt_in": name in OPT_IN_BACKENDS,
                "word_timestamp_upgrade": upgrade,
            }
        )
    return listing


def _word_timestamps_affordable(name: str) -> bool:
    return name not in DTW_UNAFFORDABLE_WITHOUT_FLASH_ATTENTION


def _sync_file(source: Path, target: Path) -> Path:
    if not target.is_file() or target.stat().st_size != source.stat().st_size:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return target


def _stage_windows_runtime(stage: Path) -> Path:
    build = _require_binary("windows-vulkan").parent
    staged_bin = stage / "bin"
    staged_bin.mkdir(parents=True, exist_ok=True)
    for item in build.iterdir():
        if item.name.endswith(".dll") or item.name == WINDOWS_EXECUTABLE:
            _sync_file(item, staged_bin / item.name)
    return staged_bin / WINDOWS_EXECUTABLE


def _sweep_abandoned_staging(stage: Path) -> None:
    for item in stage.glob(f"{STAGING_PREFIX}*"):
        owner = STAGED_BY_DEAD_RUN.match(item.name)
        if owner and not Path("/proc", owner.group(1)).exists():
            item.unlink(missing_ok=True)


def _silence_clip(path: Path) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(WAV_CHANNELS)
        handle.setsampwidth(WAV_SAMPLE_WIDTH)
        handle.setframerate(WAV_SAMPLE_RATE)
        handle.writeframes(b"\x00" * (WAV_SAMPLE_WIDTH * WAV_SAMPLE_RATE * PROBE_CLIP_SECONDS))
    return path


def _background_cpus() -> str:
    forced = os.environ.get(CPUS_ENV, "").strip()
    if forced:
        return "" if forced == CPUS_ALL else forced
    try:
        return HYBRID_EFFICIENCY_CPUS.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _background_prefix() -> list[str]:
    prefix = list(LOW_PRIORITY)
    cpus = _background_cpus()
    if cpus and shutil.which("taskset"):
        prefix += ["taskset", "-c", cpus]
    return prefix


def _launch(name: str, audio: Path, out_dir: Path, language: str, detect_only: bool) -> _Launch:
    words = not detect_only and _word_timestamps_affordable(name)
    options = ["-l", language, "-bs", str(BEAM_SIZE), "-t", str(THREADS)]
    if detect_only:
        options.append("-dl")
    else:
        options += ["-oj", "-ojf", "--vad"]
        if words:
            options += ["-dtw", dtw_model_for(config.WHISPER_MODEL), "-nfa"]
    if name == "cpu":
        options.append("-ng")

    stem = f"{STAGING_PREFIX}{audio.stem}-{os.getpid()}"
    if name == "windows-vulkan":
        stage = _require_windows_stage()
        _sweep_abandoned_staging(stage)
        binary = _stage_windows_runtime(stage)
        model = _sync_file(config.WHISPER_MODEL.resolve(), stage / WINDOWS_MODEL_NAME)
        staged_audio = stage / f"{stem}.wav"
        shutil.copyfile(audio, staged_audio)
        json_path = stage / f"{stem}.json"
        argv = [
            str(binary),
            "-m",
            _windows_path(model),
            "-f",
            _windows_path(staged_audio),
            *options,
        ]
        if not detect_only:
            staged_vad = _sync_file(config.VAD_MODEL.resolve(), stage / WINDOWS_VAD_NAME)
            argv += ["-vm", _windows_path(staged_vad)]
            argv += ["-of", _windows_path(stage / stem)]
        return _Launch(
            argv=argv,
            env=dict(os.environ),
            cwd=str(stage),
            json_path=json_path,
            scratch=[staged_audio, json_path],
        )

    binary = _require_binary(name).resolve()
    argv = [
        *_background_prefix(),
        str(binary),
        "-m",
        str(config.WHISPER_MODEL.resolve()),
        "-f",
        str(audio),
        *options,
    ]
    json_path = out_dir / f"{stem}.json"
    if not detect_only:
        argv += ["-vm", str(config.VAD_MODEL.resolve())]
        argv += ["-of", str(out_dir / stem)]
    env = dict(os.environ)
    inherited = env.get("LD_LIBRARY_PATH", "")
    own = str(binary.parent)
    env["LD_LIBRARY_PATH"] = f"{own}:{inherited}" if inherited else own
    return _Launch(
        argv=argv,
        env=env,
        cwd=None,
        json_path=json_path,
    )


def _discard(paths: list[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def _tail(log: str, lines: int = 12) -> str:
    cleaned = [line.strip() for line in log.replace("\r", "\n").splitlines() if line.strip()]
    return " | ".join(cleaned[-lines:])


def probe_backend(name: str) -> dict:
    reason = _unavailable_reason(name)
    if reason:
        return {"name": name, "ok": False, "seconds": 0.0, "message": reason}

    with tempfile.TemporaryDirectory(prefix="vidwatch-asr-probe-") as scratch:
        clip = _silence_clip(Path(scratch) / "probe.wav")
        launch = _launch(name, clip, Path(scratch), "auto", detect_only=True)
        started = time.perf_counter()
        try:
            done = subprocess.run(
                launch.argv,
                env=launch.env,
                cwd=launch.cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=PROBE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            _discard(launch.scratch)
            return {
                "name": name,
                "ok": False,
                "seconds": round(time.perf_counter() - started, 2),
                "message": f"probe exceeded {PROBE_TIMEOUT:.0f}s",
            }
        except OSError as failure:
            _discard(launch.scratch)
            return {"name": name, "ok": False, "seconds": 0.0, "message": str(failure)}

        elapsed = time.perf_counter() - started
        _discard(launch.scratch)
        log = done.stdout + done.stderr
        detected = DETECTED_LANGUAGE.search(log)
        ok = done.returncode == 0 and detected is not None
        return {
            "name": name,
            "ok": ok,
            "seconds": round(elapsed, 2),
            "message": f"detected {detected.group(1)}" if ok else _tail(log),
        }


def select_backend() -> str:
    forced = os.environ.get(BACKEND_ENV, "").strip()
    if forced:
        if forced not in BACKENDS:
            raise ValueError(
                f"{BACKEND_ENV}={forced!r} is not one of {', '.join(BACKENDS)}"
            )
        return forced
    return _first_working_backend()


@lru_cache(maxsize=1)
def _first_working_backend() -> str:
    causes: list[str] = []
    fixes: list[str] = []
    for name in _auto_order() + list(OPT_IN_BACKENDS):
        blocked = _unavailable(name)
        if blocked:
            causes.append(f"{name}: {blocked[0]}")
            if blocked[1] and blocked[1] not in fixes:
                fixes.append(blocked[1])
            continue
        if name in OPT_IN_BACKENDS:
            causes.append(f"{name}: {_opt_in_hint(name)}")
            continue
        outcome = probe_backend(name)
        if outcome["ok"]:
            return name
        causes.append(f"{name}: {outcome['message']}")
    raise RuntimeError(
        "no working whisper.cpp backend — "
        + "; ".join(causes)
        + (". fixes: " + "; ".join(fixes) if fixes else "")
    )


def transcribe(
    audio: Path,
    out_dir: Path,
    backend: str | None = None,
    language: str = "auto",
) -> dict:
    source = Path(audio).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"no such audio file: {source}")
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    chosen = backend or select_backend()
    reason = _unavailable_reason(chosen)
    if reason:
        raise RuntimeError(f"asr backend {chosen} is unusable: {reason}")

    audio_seconds = duration_seconds(source)
    launch = _launch(chosen, source, target_dir, language, detect_only=False)
    started = time.perf_counter()
    try:
        done = subprocess.run(
            launch.argv,
            env=launch.env,
            cwd=launch.cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(RUN_TIMEOUT_FLOOR, audio_seconds * RUN_TIMEOUT_PER_AUDIO_SECOND),
        )
    except subprocess.TimeoutExpired:
        _discard(launch.scratch)
        raise RuntimeError(
            f"whisper.cpp ({chosen}) exceeded its time budget on {source.name}"
        ) from None
    wall = time.perf_counter() - started
    log = done.stdout + done.stderr

    if done.returncode != 0 or not launch.json_path.is_file():
        _discard(launch.scratch)
        raise RuntimeError(f"whisper.cpp ({chosen}) failed: {_tail(log)}")

    raw = json.loads(launch.json_path.read_text(encoding="utf-8", errors="replace"))
    kept_json = target_dir / f"{source.stem}.json"
    if launch.json_path != kept_json:
        shutil.move(str(launch.json_path), str(kept_json))
    _discard(launch.scratch)

    sentences, anchored, dropped, phantom = _sentences(raw, audio_seconds)
    processing = _total_seconds(log) or wall
    spoken_words = sum(len(item["text"].split()) for item in sentences)
    words_per_minute = (
        round(spoken_words / (audio_seconds / 60.0), 1) if audio_seconds > 0 else 0.0
    )
    return {
        "backend": chosen,
        "language": (raw.get("result") or {}).get("language") or language,
        "realtime_factor": round(audio_seconds / processing, 2) if processing > 0 else 0.0,
        "seconds": round(processing, 3),
        "audio_seconds": round(audio_seconds, 3),
        "model": config.WHISPER_MODEL.name,
        "beam_size": BEAM_SIZE,
        "word_timestamps": anchored,
        "words": spoken_words,
        "words_per_minute": words_per_minute,
        "words_per_minute_implausible": words_per_minute
        < PLAUSIBLE_WORDS_PER_MINUTE_FLOOR,
        "dropped_segments": dropped,
        "dropped_phantom_segments": phantom,
        "json_path": str(kept_json),
        "sentences": sentences,
    }


def _total_seconds(log: str) -> float | None:
    found = TOTAL_TIME.findall(log)
    return float(found[-1]) / 1000.0 if found else None


def _sentences(raw: dict, audio_seconds: float) -> tuple[list[dict], bool, int, int]:
    segments = raw.get("transcription") or []
    anchored = any(
        token.get("t_dtw", -1) >= 0
        for segment in segments
        for token in segment.get("tokens") or []
    )
    beyond_audio = audio_seconds + PHANTOM_TOLERANCE
    sentences: list[dict] = []
    dropped = 0
    phantom = 0
    boundary = 0.0
    for segment in segments:
        offsets = segment.get("offsets") or {}
        start = float(offsets.get("from", 0)) / 1000.0
        end = min(float(offsets.get("to", 0)) / 1000.0, audio_seconds)
        text = (segment.get("text") or "").strip()
        if start > beyond_audio:
            phantom += 1
            continue
        if not text or end <= start:
            dropped += 1
            continue
        if sentences and start < sentences[-1]["start"]:
            dropped += 1
            continue
        words = (
            _words(_speech_tokens(segment), start, end, boundary) if anchored else []
        )
        if words:
            boundary = words[-1]["end"]
        sentences.append(
            {
                "id": len(sentences),
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text,
                "words": words,
                "speaker": None,
            }
        )
    kept_words = anchored and any(sentence["words"] for sentence in sentences)
    return sentences, kept_words, dropped, phantom


def _speech_tokens(segment: dict) -> list[dict]:
    return [
        token
        for token in segment.get("tokens") or []
        if token.get("text", "").strip() and not SPECIAL_TOKEN.match(token["text"].strip())
    ]


def _words(tokens: list[dict], start: float, end: float, boundary: float) -> list[dict]:
    groups = _group_into_words(tokens)
    if not groups:
        return []
    anchors = [_group_anchor(group) for group in groups]
    trailing = end
    for index in reversed(range(len(anchors))):
        if anchors[index] is None:
            anchors[index] = trailing
        else:
            trailing = anchors[index]

    words = []
    cursor = boundary
    for group, anchor in zip(groups, anchors):
        word_start = min(max(cursor, start), end)
        word_end = min(max(anchor, word_start), end)
        words.append(
            {
                "w": "".join(token["text"] for token in group).strip(),
                "start": round(word_start, 3),
                "end": round(word_end, 3),
            }
        )
        cursor = word_end
    return words


def _group_into_words(tokens: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for token in tokens:
        if not groups or token["text"][:1].isspace():
            groups.append([token])
        else:
            groups[-1].append(token)
    return groups


def _group_anchor(group: list[dict]) -> float | None:
    for token in reversed(group):
        anchor = token.get("t_dtw", -1)
        if anchor >= 0:
            return anchor / 100.0
    return None
