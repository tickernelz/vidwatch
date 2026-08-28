from __future__ import annotations

import bisect
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

MAPPING_JITTER = 0.05
THUMB = 16
SCENE_FILTERS = ("select", "metadata")
FRAME_FILTERS = ("split", "scale", "showinfo")


@dataclass
class Frame:
    id: int
    path: Path
    t_seconds: float
    reason: str
    sentence_ids: list[int] = field(default_factory=list)
    delta: float | None = None


@dataclass
class Extraction:
    frames: list[Frame]
    requested: int
    failed: int


def scene_change_times(
    video: Path, threshold: float = config.SCENE_THRESHOLD
) -> list[float]:
    cmd = [
        config.resolve_ffmpeg(*SCENE_FILTERS),
        "-hide_banner",
        "-nostats",
        "-i",
        str(Path(video).resolve()),
        "-vf",
        f"select='gt(scene,{threshold})',metadata=print:file=-",
        "-an",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"scene detection failed on {Path(video).name}: "
            f"{(proc.stderr or '').strip()[:400]}"
        )
    times: list[float] = []
    for line in (proc.stdout or "").splitlines():
        if "pts_time:" in line:
            try:
                times.append(float(line.split("pts_time:")[1].split()[0]))
            except (IndexError, ValueError):
                continue
    return sorted(set(times))


def plan_candidates(
    anchors: list[float],
    scene_times: list[float],
    duration: float,
    within_segment_gap: float = config.WITHIN_SEGMENT_GAP,
    silence_floor: float = config.SILENCE_FLOOR_SECONDS,
) -> list[tuple[float, str]]:
    boundaries = [0.0] + [t for t in scene_times if 0.0 < t < duration]
    planned: dict[float, str] = {}

    for boundary in boundaries:
        planned.setdefault(round(boundary, 3), "scene")

    if silence_floor > 0 and duration > 0:
        step = silence_floor
        at = step
        while at < duration:
            planned.setdefault(round(at, 3), "floor")
            at += step

    newest_anchor_per_segment: dict[int, float] = {}
    for anchor in sorted(anchors):
        if anchor < 0 or (duration and anchor >= duration):
            continue
        segment = bisect.bisect_right(boundaries, anchor) - 1
        previous = newest_anchor_per_segment.get(segment)
        if previous is None or anchor - previous >= within_segment_gap:
            planned.setdefault(round(anchor, 3), "sentence")
            newest_anchor_per_segment[segment] = anchor

    return sorted(planned.items())


def _grab_one(video: Path, at: float, out: Path, width: int) -> float | None:
    signature = out.with_suffix(".sig")
    cmd = [
        config.resolve_ffmpeg(*FRAME_FILTERS),
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-ss",
        f"{at:.3f}",
        "-copyts",
        "-i",
        str(video),
        "-filter_complex",
        f"[0:v]split=2[full][thumb];"
        f"[full]select='eq(n\\,0)',scale={width}:-2:flags=bicubic,showinfo[out];"
        f"[thumb]select='eq(n\\,0)',scale={THUMB}:{THUMB}:flags=area,format=gray[sig]",
        "-map",
        "[out]",
        "-frames:v",
        "1",
        "-y",
        str(out),
        "-map",
        "[sig]",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-y",
        str(signature),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        return None
    actual = signature.stat().st_size if signature.exists() else 0
    if actual != THUMB * THUMB:
        raise RuntimeError(
            f"signature {signature.name} is {actual} bytes, expected {THUMB * THUMB}"
        )
    stamps = [
        line.split("pts_time:")[1].split()[0]
        for line in (proc.stderr or "").splitlines()
        if "pts_time:" in line
    ]
    if len(stamps) != 1:
        raise RuntimeError(
            f"showinfo reported {len(stamps)} timestamps for a single frame at "
            f"{at:.3f}s in {video.name}; refusing to guess which one is real"
        )
    return round(float(stamps[0]), 3)


def extract(
    video: Path,
    plan: list[tuple[float, str]],
    out_dir: Path,
    width: int = config.FRAME_WIDTH,
    workers: int = 8,
) -> Extraction:
    resolved = Path(video).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    staged = out_dir / "staged"
    staged.mkdir(exist_ok=True)

    def capture(item: tuple[int, tuple[float, str]]) -> Frame | None:
        index, (at, reason) = item
        path = staged / f"cand_{index:06d}.jpg"
        landed = _grab_one(resolved, at, path, width)
        if landed is None:
            return None
        return Frame(id=index, path=path, t_seconds=landed, reason=reason)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        captured = list(pool.map(capture, enumerate(plan)))
    frames = [frame for frame in captured if frame is not None]
    frames.sort(key=lambda frame: frame.t_seconds)
    return Extraction(frames=frames, requested=len(plan), failed=len(plan) - len(frames))


def _signatures(frames: list[Frame]) -> np.ndarray | None:
    rows = []
    for frame in frames:
        try:
            raw = frame.path.with_suffix(".sig").read_bytes()
        except OSError:
            return None
        if len(raw) != THUMB * THUMB:
            return None
        rows.append(np.frombuffer(raw, dtype=np.uint8))
    return np.stack(rows).astype(np.float32)


def dedup(
    frames: list[Frame], threshold: float = config.DEDUP_THRESHOLD
) -> list[Frame]:
    if not frames:
        return []
    signatures = _signatures(frames)
    if signatures is None:
        return list(frames)

    frames[0].delta = None
    kept: list[Frame] = [frames[0]]
    reference = signatures[0]
    for index in range(1, len(frames)):
        frame = frames[index]
        change = float(np.abs(signatures[index] - reference).mean())
        if change <= threshold:
            continue
        frame.delta = round(change, 3)
        kept.append(frame)
        reference = signatures[index]
    return kept


def map_sentences(
    kept: list[Frame], sentences: list[dict]
) -> tuple[list[Frame], dict[int, int]]:
    times = [frame.t_seconds for frame in kept]
    mapping: dict[int, int] = {}
    for sentence in sentences:
        start = float(sentence["start"])
        index = max(0, bisect.bisect_right(times, start + MAPPING_JITTER) - 1)
        mapping[int(sentence["id"])] = kept[index].id
        kept[index].sentence_ids.append(int(sentence["id"]))
    return kept, mapping


def finalise(kept: list[Frame], out_dir: Path) -> list[Frame]:
    final_dir = out_dir / "frames"
    final_dir.mkdir(parents=True, exist_ok=True)
    for position, frame in enumerate(kept):
        target = final_dir / f"f{position:05d}_t{int(frame.t_seconds)}.jpg"
        shutil.move(str(frame.path), target)
        frame.path = target
    staged = out_dir / "staged"
    if staged.exists():
        shutil.rmtree(staged, ignore_errors=True)
    return kept


def write_manifest(kept: list[Frame], out_dir: Path) -> Path:
    path = out_dir / "frames.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": frame.id,
                    "path": str(frame.path),
                    "t_seconds": frame.t_seconds,
                    "reason": frame.reason,
                    "sentence_ids": frame.sentence_ids,
                    "delta": frame.delta,
                }
                for frame in kept
            ],
            indent=1,
        )
    )
    return path
