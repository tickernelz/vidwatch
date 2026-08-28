from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = Path(os.environ.get("VIDWATCH_WORK") or ROOT / "work")
TEST_WORK = WORK_ROOT / "pipeline_test"
CLIP = WORK_ROOT / "clip60.mp4"
RECORDING_ENV = "VIDWATCH_TEST_RECORDING"
CLIP_SECONDS = 60

os.environ["VIDWATCH_WORK"] = str(TEST_WORK)
sys.path.insert(0, str(ROOT / "src"))

from vidwatch import config, pipeline

results: list[bool] = []


def check(number: int, label: str, passed: bool, evidence: str) -> bool:
    print(f"[{'PASS' if passed else 'FAIL'}] {number}. {label} — {evidence}")
    results.append(bool(passed))
    return bool(passed)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def configured_recording() -> Path | None:
    raw = os.environ.get(RECORDING_ENV, "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    return candidate if candidate.is_file() else None


def ensure_clip() -> Path | None:
    if CLIP.is_file() and CLIP.stat().st_size > 0:
        return CLIP
    recording = configured_recording()
    if recording is None:
        return None
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    made = subprocess.run(
        [
            config.resolve_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(recording),
            "-t",
            str(CLIP_SECONDS),
            "-c",
            "copy",
            str(CLIP),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if made.returncode != 0 or not CLIP.is_file():
        raise RuntimeError(f"clip creation failed: {made.stderr.strip()[:400]}")
    return CLIP


def recorder():
    events: list[dict] = []
    previous = [time.monotonic()]

    def observe(stage: str, detail: dict) -> None:
        now = time.monotonic()
        events.append(
            {
                "stage": stage,
                "skipped": bool(detail.get("skipped")),
                "stage_seconds": detail.get("seconds"),
                "wall_seconds": round(now - previous[0], 3),
            }
        )
        previous[0] = now

    return observe, events


def executed(events: list[dict]) -> list[str]:
    return [
        event["stage"]
        for event in events
        if event["stage"] != "done" and not event["skipped"]
    ]


def timing_table(name: str, events: list[dict]) -> None:
    print(f"  stage times for {name}:")
    for event in events:
        if event["stage"] == "done":
            continue
        state = "skipped" if event["skipped"] else "ran"
        stage_seconds = event["stage_seconds"]
        measured = "-" if stage_seconds is None else f"{stage_seconds:.3f}s"
        print(
            f"    {event['stage']:<8} {state:<9} stage={measured:<9}"
            f" wall={event['wall_seconds']:.3f}s"
        )


def main() -> int:
    clip = ensure_clip()
    if clip is None:
        print(
            f"SKIP: no clip at {CLIP} and {RECORDING_ENV} is unset or points at a missing "
            "file, so none of the pipeline checks ran. Set it to a readable recording."
        )
        return 0
    shutil.rmtree(TEST_WORK, ignore_errors=True)

    first_observe, first_events = recorder()
    first_started = time.monotonic()
    first = pipeline.run(str(clip), progress=first_observe)
    first_wall = round(time.monotonic() - first_started, 3)

    work = Path(first["work_dir"])
    state = pipeline.load_state(work)
    finished = [
        name
        for name in pipeline.STAGES
        if state.get("stages", {}).get(name, {}).get("done")
    ]
    timing_table("run-1", first_events)
    check(
        1,
        "a run completes every stage",
        len(finished) == len(pipeline.STAGES),
        f"finished={finished} clip_seconds={first['duration']}s wall={first_wall}s",
    )

    second_observe, second_events = recorder()
    second_started = time.monotonic()
    second = pipeline.run(str(clip), progress=second_observe)
    second_wall = round(time.monotonic() - second_started, 3)
    timing_table("run-2", second_events)
    check(
        2,
        "a second run resumes instead of repeating work",
        executed(second_events) == [] and second["reused"] and second_wall < first_wall,
        f"re_ran={executed(second_events)} reused={second['reused']}"
        f" wall {first_wall}s -> {second_wall}s",
    )

    without_grids = pipeline.load_state(work)
    without_grids["stages"].pop("grids", None)
    pipeline.save_state(work, without_grids)

    third_observe, third_events = recorder()
    pipeline.run(str(clip), progress=third_observe)
    timing_table("run-3", third_events)
    check(
        3,
        "dropping the grids marker re-runs only grids and index",
        executed(third_events) == ["grids", "index"],
        f"ran={executed(third_events)}",
    )

    transcript = json.loads((work / "transcript.json").read_text(encoding="utf-8"))
    sentences = transcript["sentences"]
    without_frame = [
        sentence.get("id")
        for sentence in sentences
        if not isinstance(sentence.get("frame_id"), int)
    ]
    empty_text = [
        sentence.get("id")
        for sentence in sentences
        if not str(sentence.get("text", "")).strip()
    ]
    unbacked = [
        sentence.get("id")
        for sentence in sentences
        if not isinstance(sentence.get("speech_backed"), bool)
    ]
    check(
        4,
        "every sentence carries frame_id and speech_backed, and none is empty",
        bool(sentences) and not without_frame and not empty_text and not unbacked,
        f"sentences={len(sentences)} without_frame_id={without_frame[:5]}"
        f" empty_text={empty_text[:5]} without_speech_backed={unbacked[:5]}"
        f" not_speech_backed="
        f"{sum(1 for s in sentences if s.get('speech_backed') is False)}",
    )

    frames = json.loads((work / "frames.json").read_text(encoding="utf-8"))
    without_delta = [
        frame.get("id") for frame in frames if not _is_number(frame.get("delta"))
    ]
    deltas = [frame["delta"] for frame in frames if _is_number(frame.get("delta"))]
    check(
        5,
        "every stored frame carries a numeric delta",
        bool(frames) and not without_delta,
        f"frames={len(frames)} without_delta={without_delta[:5]}"
        f" delta={min(deltas):.3f}..{max(deltas):.3f}",
    )

    private = {
        directory: stat.S_IMODE(directory.stat().st_mode)
        for directory in (work, work / "frames", work / "grids")
    }
    check(
        6,
        "working directories are created 0700",
        set(private.values()) == {0o700},
        ", ".join(f"{path.name or path}={oct(mode)}" for path, mode in private.items()),
    )

    grids = json.loads((work / "grids.json").read_text(encoding="utf-8"))
    wrong_cells = [
        sheet["idx"]
        for sheet in grids
        if (sheet["cell_width"], sheet["cell_height"]) != (768, 432)
    ]
    check(
        7,
        "grid cells stay 768x432, the size the readability test settled on",
        bool(grids) and not wrong_cells,
        f"sheets={len(grids)} wrong_cells={wrong_cells[:5]}",
    )

    forced_observe, forced_events = recorder()
    forced = pipeline.run(str(clip), force=True, progress=forced_observe)
    timing_table("run-4 force", forced_events)
    check(
        8,
        "force bypasses the cache and re-runs every stage",
        executed(forced_events) == list(pipeline.STAGES) and not forced["reused"],
        f"ran={executed(forced_events)} reused={forced['reused']}",
    )

    passed = sum(1 for value in results if value)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
