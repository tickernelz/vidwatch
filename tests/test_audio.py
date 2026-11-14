from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vidwatch import audio, config

RESULTS: list[tuple[str, bool]] = []
TONE = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
PICTURE = ["-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=1"]


def check(point: str, passed: bool, detail: str = "") -> bool:
    RESULTS.append((point, bool(passed)))
    print(f"{'PASS' if passed else 'FAIL'}  {point}", flush=True)
    if detail:
        print(f"        {detail}", flush=True)
    return bool(passed)


def synthesize(args: list[str], target: Path) -> Path:
    made = subprocess.run(
        [config.resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args, str(target)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if made.returncode != 0 or not target.is_file():
        raise RuntimeError(f"fixture creation failed: {made.stderr.strip()[:300]}")
    return target


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="vidwatch-audio-"))
    try:
        tone = synthesize([*TONE, "-c:a", "pcm_s16le"], work / "tone.wav")
        movie = synthesize(
            [*PICTURE, *TONE, "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-shortest"], work / "movie.mkv"
        )
        mute = synthesize([*PICTURE, "-c:v", "mpeg4"], work / "mute.mkv")
        heard = audio.probe(tone)
        seen = audio.probe(movie)
        silent = audio.probe(mute)
        check(
            "1 an audio-only file probes as has_video False with no picture size",
            heard["has_video"] is False
            and heard["has_audio"] is True
            and heard["width"] == 0
            and heard["duration"] > 0,
            str(heard),
        )
        check(
            "2 a file with a picture and sound probes as has_video True",
            seen["has_video"] is True and seen["has_audio"] is True and seen["width"] == 64,
            str(seen),
        )
        check(
            "3 a picture without sound probes as has_video True and has_audio False",
            silent["has_video"] is True and silent["has_audio"] is False,
            str(silent),
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    passed = sum(1 for _, outcome in RESULTS if outcome)
    print(f"\n{passed}/{len(RESULTS)} checks passed", flush=True)
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
