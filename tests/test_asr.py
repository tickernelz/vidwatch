from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vidwatch import asr, audio, config

CLIP_START = 60
CLIP_SECONDS = 30
WORK = config.WORK
FULL_AUDIO = WORK / "audio.wav"
CLIP = WORK / "asr_test" / "clip30.wav"
OUT_DIR = WORK / "asr_test"


def heading(title: str) -> None:
    print(f"\n=== {title}")


def skip(reason: str) -> int:
    print(f"\nSKIP: {reason}")
    return 0


def cut_clip() -> Path:
    if not FULL_AUDIO.is_file():
        raise SystemExit(f"missing {FULL_AUDIO}; run the audio stage first")
    CLIP.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        [
            config.resolve_ffmpeg(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(CLIP_START),
            "-t",
            str(CLIP_SECONDS),
            "-i",
            str(FULL_AUDIO.resolve()),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(CLIP.resolve()),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode != 0:
        raise SystemExit(f"clip cut failed: {done.stderr.strip()}")
    return CLIP


def show_backends() -> str:
    heading("backends")
    for entry in asr.available_backends():
        state = "available" if entry["available"] else f"unavailable: {entry['reason']}"
        words = "word timestamps" if entry["word_timestamps"] else "sentence timestamps only"
        print(f"{entry['name']:15} {state:60} {words}")
        print(f"{'':15} {entry['path']}")

    heading("probes in selection order")
    chosen = ""
    for name in asr.BACKENDS:
        if chosen:
            print(f"{name:15} skipped, {chosen} already won")
            continue
        outcome = asr.probe_backend(name)
        print(f"{name:15} ok={outcome['ok']!s:5} {outcome['seconds']:6.2f}s {outcome['message']}")
        if outcome["ok"]:
            chosen = name
    if not chosen:
        return ""
    print(f"selected: {chosen}")
    return chosen


def show_raw_shape(json_path: Path) -> None:
    heading("raw whisper.cpp json shape")
    raw = json.loads(Path(json_path).read_text(encoding="utf-8", errors="replace"))
    print("top keys:", list(raw.keys()))
    print("result:", json.dumps(raw.get("result"), ensure_ascii=False))
    print("params:", json.dumps(raw.get("params"), ensure_ascii=False))
    segments = raw["transcription"]
    print("segment keys:", list(segments[0].keys()))
    print("segment[0].offsets:", json.dumps(segments[0]["offsets"]))
    print("segment[0].timestamps:", json.dumps(segments[0]["timestamps"]))
    print("token keys:", list(segments[0]["tokens"][0].keys()))
    for token in segments[0]["tokens"][:6]:
        print(
            f"  token {token['text']!r:12} offsets {token['offsets']['from']:>7}"
            f"->{token['offsets']['to']:<7} t_dtw {token.get('t_dtw')}"
        )
    anchors = [
        token.get("t_dtw", -1)
        for segment in segments
        for token in segment["tokens"]
        if not asr.SPECIAL_TOKEN.match(token["text"].strip())
    ]
    print(
        f"real tokens {len(anchors)}, with t_dtw anchor "
        f"{sum(1 for value in anchors if value >= 0)} (t_dtw unit is 10 ms)"
    )


def check_sentences(result: dict, clip_seconds: float) -> None:
    heading("sentence invariants")
    sentences = result["sentences"]
    if not sentences:
        raise SystemExit("no sentences produced from a clip known to contain speech")

    previous = -1.0
    for sentence in sentences:
        if sentence["end"] <= sentence["start"]:
            raise SystemExit(f"sentence {sentence['id']} has end <= start: {sentence}")
        if sentence["start"] < previous:
            raise SystemExit(f"sentence {sentence['id']} starts before its predecessor")
        if sentence["end"] > clip_seconds + asr.PHANTOM_TOLERANCE:
            raise SystemExit(f"sentence {sentence['id']} ends past the audio: {sentence}")
        previous = sentence["start"]
    print(f"{len(sentences)} sentences: start non-decreasing, every end > start")
    print(f"ids contiguous from 0: {[s['id'] for s in sentences] == list(range(len(sentences)))}")
    print(f"speaker slot present and unset: {all(s['speaker'] is None for s in sentences)}")

    if not result["word_timestamps"]:
        print(f"word timestamps: ABSENT (words empty on every sentence, backend {result['backend']})")
        if any(sentence["words"] for sentence in sentences):
            raise SystemExit("word_timestamps is false but words were emitted")
        return

    total = 0
    for sentence in sentences:
        cursor = sentence["start"]
        for word in sentence["words"]:
            if word["start"] < sentence["start"] or word["end"] > sentence["end"]:
                raise SystemExit(f"word escapes its sentence: {word} vs {sentence['start']}-{sentence['end']}")
            if word["start"] < cursor:
                raise SystemExit(f"word starts before the previous word ended: {word}")
            if word["end"] < word["start"]:
                raise SystemExit(f"word has end < start: {word}")
            cursor = word["end"]
            total += 1
    print(f"word timestamps: PRESENT, {total} words, all inside their sentence and ordered")


def token(text: str, start_ms: int, end_ms: int, anchor: int) -> dict:
    return {
        "text": text,
        "timestamps": {"from": "", "to": ""},
        "offsets": {"from": start_ms, "to": end_ms},
        "id": 0,
        "p": 0.9,
        "t_dtw": anchor,
    }


def segment(start_ms: int, end_ms: int, text: str, tokens: list[dict]) -> dict:
    return {
        "timestamps": {"from": "", "to": ""},
        "offsets": {"from": start_ms, "to": end_ms},
        "text": text,
        "tokens": tokens,
    }


def check_hallucination_clamp() -> None:
    heading("hallucination clamp on synthetic whisper output")
    duration = 10.0
    raw = {
        "result": {"language": "id"},
        "transcription": [
            segment(0, 2000, " one two", [token(" one", 0, 800, 80), token(" two", 800, 1500, 150)]),
            segment(2000, 1500, " end before start", [token(" end", 2000, 2000, 190)]),
            segment(2500, 4000, "   ", [token(" ", 2500, 4000, 300)]),
            segment(9500, 12000, " past end", [token(" past", 9500, 11000, 1050), token(" end", 11000, 12000, 1180)]),
            segment(4000, 5000, " backward", [token(" backward", 4000, 5000, 450)]),
            segment(15000, 16000, " ghost", [token(" ghost", 15000, 16000, 1550)]),
        ],
    }
    sentences, anchored, dropped, phantom = asr._sentences(raw, duration)
    print(f"kept {len(sentences)}, dropped {dropped}, phantom {phantom}, anchored {anchored}")
    for sentence in sentences:
        print(f"  [{sentence['start']:6.2f} -> {sentence['end']:6.2f}] {sentence['text']!r} words {sentence['words']}")

    expected = {"kept": 2, "dropped": 3, "phantom": 1}
    actual = {"kept": len(sentences), "dropped": dropped, "phantom": phantom}
    if actual != expected:
        raise SystemExit(f"clamp behaved differently: {actual} != {expected}")
    if sentences[1]["end"] != duration:
        raise SystemExit(f"end past the audio was not clamped: {sentences[1]}")
    if sentences[1]["words"][-1]["end"] > duration:
        raise SystemExit(f"word past the audio was not clamped: {sentences[1]['words']}")
    if [s["id"] for s in sentences] != [0, 1]:
        raise SystemExit("ids were not renumbered after dropping")
    print("phantom past duration dropped, overrunning end clamped, degenerate/empty/out-of-order dropped")


def main() -> int:
    check_hallucination_clamp()

    if not FULL_AUDIO.is_file():
        return skip(
            f"no prepared audio at {FULL_AUDIO}, so the transcription checks did not run. "
            "Set VIDWATCH_TEST_RECORDING to a recording and run tests/test_pipeline.py first, "
            "or point VIDWATCH_WORK at a directory that already holds audio.wav."
        )

    clip = cut_clip()
    clip_seconds = audio.duration_seconds(clip)
    print(f"clip: {clip} ({clip_seconds:.2f}s cut at {CLIP_START}s from {FULL_AUDIO.name})")

    backend = show_backends()
    if not backend:
        return skip(
            "no usable whisper.cpp backend on this box, so the transcription checks did not run"
        )

    heading("transcribe")
    result = asr.transcribe(clip, OUT_DIR, backend=backend)
    print(f"backend           {result['backend']}")
    print(f"language          {result['language']}")
    print(f"audio_seconds     {result['audio_seconds']}")
    print(f"seconds           {result['seconds']}")
    print(f"realtime_factor   {result['realtime_factor']}x")
    print(f"sentences         {len(result['sentences'])}")
    print(f"word_timestamps   {result['word_timestamps']}")
    print(f"dropped_segments  {result['dropped_segments']}")
    print(f"phantom_segments  {result['dropped_phantom_segments']}")
    print(f"json_path         {result['json_path']}")

    show_raw_shape(Path(result["json_path"]))

    heading("first sentences")
    for sentence in result["sentences"][:4]:
        print(f"[{sentence['start']:7.2f} -> {sentence['end']:7.2f}] {sentence['text']}")
        for word in sentence["words"][:6]:
            print(f"      {word['start']:7.2f} -> {word['end']:7.2f} {word['w']!r}")

    check_sentences(result, clip_seconds)

    heading("windows staging left behind")
    stage = asr.windows_stage()
    if stage is not None and stage.is_dir():
        for item in sorted(stage.iterdir()):
            kind = "dir " if item.is_dir() else "file"
            size = "" if item.is_dir() else f"{item.stat().st_size:>12}"
            print(f"{kind} {size} {item.name}")
    else:
        print(f"nothing to inspect, windows_stage() resolved to {stage}")
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
