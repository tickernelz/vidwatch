from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = Path(os.environ.get("VIDWATCH_WORK") or ROOT / "work")
TEST_WORK = WORK_ROOT / "speakers_test"
CLIP = WORK_ROOT / "clip60.mp4"
CACHE = TEST_WORK / "diarization_measurements.json"
RECORDING_ENV = "VIDWATCH_TEST_RECORDING"

SPEAKER_ENV = ("VIDWATCH_NUM_SPEAKERS", "VIDWATCH_CLUSTER_THRESHOLD")
PROBED_FLOORS = (0.3, 0.5)
UNLABELLED_REGRESSION_BUDGET = 5
MEETING_PARTICIPANTS = 2

TEST_WORK.mkdir(parents=True, exist_ok=True)
os.environ["VIDWATCH_WORK"] = str(TEST_WORK)
for name in SPEAKER_ENV:
    os.environ.pop(name, None)
sys.path.insert(0, str(ROOT / "src"))

from vidwatch import config, pipeline, server, source, speakers


def processed_recording_dir() -> Path | None:
    raw = os.environ.get(RECORDING_ENV, "").strip()
    if not raw:
        return None
    recording = Path(raw).expanduser()
    if not recording.is_file():
        return None
    return WORK_ROOT / source.byte_identity(recording)["video_id"]


PROCESSED = processed_recording_dir()
LONG_AUDIO = (PROCESSED or WORK_ROOT / "unprocessed") / "audio.wav"
LONG_TRANSCRIPT = (PROCESSED or WORK_ROOT / "unprocessed") / "transcript.json"

results: list[bool] = []


def check(label: str, passed: bool, evidence: str) -> bool:
    print(f"[{'PASS' if passed else 'FAIL'}] {label} — {evidence}")
    results.append(bool(passed))
    return bool(passed)


def skip(reason: str) -> int:
    print(f"SKIP: {reason}")
    return 0


def heading(title: str) -> None:
    print(f"\n=== {title}")


def _apply_env(values: dict[str, str | None]) -> None:
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    importlib.reload(config)


def hash_under(num_speakers: str | None, cluster_threshold: str | None) -> str:
    restore = {name: os.environ.get(name) for name in SPEAKER_ENV}
    _apply_env(
        {
            "VIDWATCH_NUM_SPEAKERS": num_speakers,
            "VIDWATCH_CLUSTER_THRESHOLD": cluster_threshold,
        }
    )
    digest = source.config_hash()
    _apply_env(restore)
    return digest


def load_cache() -> dict:
    if not CACHE.is_file():
        return {}
    stored = json.loads(CACHE.read_text(encoding="utf-8"))
    return stored if stored.get("audio") == str(LONG_AUDIO) else {}


def diarize_measured(
    sentences: list[dict],
    min_duration_on: float,
    num_speakers: int,
    cluster_threshold: float,
) -> dict:
    key = f"floor={min_duration_on}|clusters={num_speakers}|threshold={cluster_threshold}"
    stored = load_cache()
    runs = stored.get("runs", {})
    if key in runs:
        return dict(runs[key], reused=True)

    started = time.perf_counter()
    turns = speakers.diarize(
        LONG_AUDIO,
        config.SEGMENTATION_MODEL,
        config.EMBEDDING_MODEL,
        num_speakers=num_speakers,
        cluster_threshold=cluster_threshold,
        min_duration_on=min_duration_on,
    )
    elapsed = time.perf_counter() - started
    labelled = speakers.label_sentences(sentences, turns)
    measured = {
        "turns": len(turns),
        "voice_clusters": len({turn.speaker for turn in turns}),
        "sentences_unlabelled": sum(1 for row in labelled if row["speaker"] is None),
        "seconds": round(elapsed, 1),
    }
    runs[key] = measured
    CACHE.write_text(
        json.dumps({"audio": str(LONG_AUDIO), "runs": runs}, indent=1), encoding="utf-8"
    )
    CACHE.chmod(0o600)
    return dict(measured, reused=False)


def check_config_hash() -> None:
    heading("1. both knobs force reprocessing through config_hash")
    baseline = hash_under(None, None)
    with_speakers = hash_under("2", None)
    with_threshold = hash_under(None, "0.5")
    repeated = hash_under(None, None)

    check(
        "1a config_hash changes when VIDWATCH_NUM_SPEAKERS changes",
        with_speakers != baseline,
        f"default={baseline} num_speakers=2 -> {with_speakers}",
    )
    check(
        "1b config_hash changes when VIDWATCH_CLUSTER_THRESHOLD changes",
        with_threshold != baseline,
        f"default={baseline} threshold=0.5 -> {with_threshold}",
    )
    check(
        "1c config_hash is stable again once the env returns to its default",
        repeated == baseline,
        f"{repeated} == {baseline}",
    )
    check(
        "1d the num_speakers override on config_hash() gives the same hash as the env var",
        source.config_hash(2) == with_speakers
        and source.config_hash() == baseline,
        f"config_hash(2)={source.config_hash(2)} env={with_speakers} auto={source.config_hash()}",
    )


def check_negative_control() -> None:
    heading("5. negative control for label_sentences")
    synthetic = [
        {"id": 0, "start": 0.0, "end": 1.0, "text": "one", "words": [], "speech_backed": True},
        {"id": 1, "start": 5.0, "end": 6.0, "text": "two", "words": [], "speech_backed": True},
    ]
    no_turns = speakers.label_sentences(synthetic, [])
    far_turns = speakers.label_sentences(synthetic, [speakers.Turn(20.0, 25.0, 0)])
    overlapping = speakers.label_sentences(
        synthetic, [speakers.Turn(0.5, 5.2, 7), speakers.Turn(5.3, 6.5, 9)]
    )

    check(
        "5a an empty turn list leaves every sentence at speaker=None",
        [row["speaker"] for row in no_turns] == [None, None],
        f"{[row['speaker'] for row in no_turns]}",
    )
    check(
        "5b a turn that overlaps nothing still leaves speaker=None",
        [row["speaker"] for row in far_turns] == [None, None],
        f"turn 20.0-25.0 against sentences 0-1 and 5-6 -> {[row['speaker'] for row in far_turns]}",
    )
    check(
        "5c positive control: an overlapping turn really does apply a label",
        [row["speaker"] for row in overlapping] == [7, 9],
        f"{[row['speaker'] for row in overlapping]}",
    )
    check(
        "5d label_sentences leaves every other field intact",
        all(row["text"] == original["text"] and row["id"] == original["id"]
            for row, original in zip(no_turns, synthetic)),
        f"{[row['text'] for row in no_turns]}",
    )


def check_min_duration(sentences: list[dict]) -> float:
    heading(f"4. effect of MIN_DURATION_ON on {LONG_AUDIO.name}")
    measured = {
        floor: diarize_measured(sentences, floor, -1, config.CLUSTER_THRESHOLD)
        for floor in PROBED_FLOORS
    }
    for floor in PROBED_FLOORS:
        row = measured[floor]
        print(
            f"    min_duration_on={floor}: turns={row['turns']} "
            f"clusters={row['voice_clusters']} "
            f"unlabelled_sentences={row['sentences_unlabelled']} "
            f"({row['seconds']}s{', from cache' if row['reused'] else ''})"
        )

    low, high = PROBED_FLOORS
    regression = measured[high]["sentences_unlabelled"] - measured[low]["sentences_unlabelled"]
    chosen = high if regression <= UNLABELLED_REGRESSION_BUDGET else low
    print(
        f"    unlabelled sentences {low} -> {high}: {regression:+d} "
        f"(budget {UNLABELLED_REGRESSION_BUDGET}); the measurements choose {chosen}"
    )
    check(
        f"4 speakers.MIN_DURATION_ON uses the value the measurements justify ({chosen})",
        speakers.MIN_DURATION_ON == chosen,
        f"MIN_DURATION_ON={speakers.MIN_DURATION_ON}, chose {chosen} because "
        f"{high} moves unlabelled sentences by {regression:+d} "
        f"and cuts turns {measured[low]['turns']} -> {measured[high]['turns']}",
    )
    return chosen


def check_fixed_two(sentences: list[dict]) -> None:
    heading(f"2. num_speakers={MEETING_PARTICIPANTS} yields exactly {MEETING_PARTICIPANTS} voice clusters")
    row = diarize_measured(sentences, speakers.MIN_DURATION_ON, MEETING_PARTICIPANTS, config.CLUSTER_THRESHOLD)
    print(
        f"    fixed_2: turns={row['turns']} clusters={row['voice_clusters']} "
        f"unlabelled_sentences={row['sentences_unlabelled']} "
        f"({row['seconds']}s{', from cache' if row['reused'] else ''})"
    )
    check(
        "2 diarize with num_speakers=2 yields exactly 2 voice clusters",
        row["voice_clusters"] == MEETING_PARTICIPANTS,
        f"clusters={row['voice_clusters']} on {LONG_AUDIO.name} "
        f"with min_duration_on={speakers.MIN_DURATION_ON}",
    )


def check_summaries() -> None:
    heading("3. the summary claims no head count while in auto mode")
    fixed = pipeline.run(str(CLIP), force=True, num_speakers=MEETING_PARTICIPANTS)
    auto = pipeline.run(str(CLIP), force=True)

    check(
        "3a an explicit num_speakers summary carries voice_clusters_are_people=True",
        fixed.get("voice_clusters_are_people") is True
        and "voice_clusters_note" not in fixed,
        f"voice_clusters={fixed.get('voice_clusters')} "
        f"are_people={fixed.get('voice_clusters_are_people')} "
        f"note={'present' if 'voice_clusters_note' in fixed else 'absent'}",
    )
    check(
        "3b the auto-mode summary carries voice_clusters_are_people=False plus a warning",
        auto.get("voice_clusters_are_people") is False
        and "voice_clusters_note" in auto,
        f"voice_clusters={auto.get('voice_clusters')} "
        f"are_people={auto.get('voice_clusters_are_people')} "
        f"note={auto.get('voice_clusters_note', '')[:60]}...",
    )
    check(
        "3c the summary no longer uses the 'speakers' key",
        "speakers" not in auto and "speakers" not in fixed,
        f"auto keys={sorted(key for key in auto if 'speaker' in key or 'cluster' in key)}",
    )
    check(
        "3d auto mode and explicit mode differ in config_hash, so both are reprocessed",
        auto["config_hash"] != fixed["config_hash"],
        f"auto={auto['config_hash']} fixed={fixed['config_hash']}",
    )

    settled = server.watch_video(str(CLIP))
    check(
        "3e the watch_video summary uses voice_clusters and marks auto mode",
        settled.get("voice_clusters_are_people") is False
        and "voice_clusters" in settled
        and "speakers" not in settled,
        f"status={settled.get('status')} voice_clusters={settled.get('voice_clusters')} "
        f"are_people={settled.get('voice_clusters_are_people')}",
    )
    listed = next(
        row
        for row in server.list_watched()["videos"]
        if row["video_id"] == auto["video_id"]
    )
    check(
        "3f list_watched reports voice_clusters, not speakers",
        "voice_clusters" in listed and "speakers" not in listed,
        f"voice_clusters={listed['voice_clusters']}",
    )


def main() -> int:
    if PROCESSED is None:
        return skip(
            f"{RECORDING_ENV} is unset or points at a missing file, so no diarization "
            "check ran"
        )
    missing = [str(path) for path in (LONG_AUDIO, LONG_TRANSCRIPT, CLIP) if not path.is_file()]
    if missing:
        return skip(
            "the recording has not been processed yet, so no diarization check ran. "
            f"Run tests/test_pipeline.py and the audio stage first. Missing: {missing}"
        )
    sentences = json.loads(LONG_TRANSCRIPT.read_text(encoding="utf-8"))["sentences"]
    print(f"test audio: {LONG_AUDIO} ({len(sentences)} sentences)")

    check_config_hash()
    check_negative_control()
    check_min_duration(sentences)
    check_fixed_two(sentences)
    check_summaries()

    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    if failed:
        print(f"{failed} failed")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
