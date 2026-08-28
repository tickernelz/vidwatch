import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vidwatch import config  # noqa: E402
from vidwatch import frames as F  # noqa: E402
from vidwatch import source  # noqa: E402

SAMPLE_SIZE = 24
SEED = 20260821
RECORDING_ENV = "VIDWATCH_TEST_RECORDING"


def configured_run() -> tuple[Path, Path] | None:
    raw = os.environ.get(RECORDING_ENV, "").strip()
    if not raw:
        return None
    video = Path(raw).expanduser()
    if not video.is_file():
        return None
    return video, config.WORK / source.byte_identity(video)["video_id"]


def signature_of(image: Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as handle:
        target = Path(handle.name)
    cmd = [
        config.resolve_ffmpeg("scale"),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(image.resolve()),
        "-vf",
        f"scale={F.THUMB}:{F.THUMB}:flags=area,format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-y",
        str(target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    raw = target.read_bytes()
    target.unlink(missing_ok=True)
    if proc.returncode != 0 or len(raw) != F.THUMB * F.THUMB:
        raise RuntimeError(f"cannot fingerprint {image}: {proc.stderr.strip()[:200]}")
    return np.frombuffer(raw, dtype=np.uint8).astype(np.float32)


def mean_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.abs(left - right).mean())


def load_run(work: Path) -> tuple[list[dict], list[dict]]:
    transcript = json.loads((work / "transcript.json").read_text(encoding="utf-8"))
    manifest = json.loads((work / "frames.json").read_text(encoding="utf-8"))
    sentences = transcript["sentences"] if isinstance(transcript, dict) else transcript
    return sentences, manifest


def frame_for_sentence(manifest: list[dict], sentence_id: int) -> dict | None:
    for entry in manifest:
        if sentence_id in entry.get("sentence_ids", []):
            return entry
    return None


def main(video: Path, work: Path) -> int:
    sentences, manifest = load_run(work)
    by_time = sorted(manifest, key=lambda entry: entry["t_seconds"])
    random.seed(SEED)
    population = [s for s in sentences if frame_for_sentence(manifest, s["id"])]
    sample = random.sample(population, min(SAMPLE_SIZE, len(population)))

    scratch = work / "sync_check"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    scratch.chmod(0o700)

    rows = []
    for position, sentence in enumerate(sample):
        mapped = frame_for_sentence(manifest, sentence["id"])
        fresh = scratch / f"probe_{position:03d}.jpg"
        landed = F._grab_one(video.resolve(), float(sentence["start"]), fresh, config.FRAME_WIDTH)
        if landed is None:
            rows.append({"sentence_id": sentence["id"], "error": "grab failed"})
            continue
        difference = mean_difference(
            signature_of(fresh), signature_of(Path(mapped["path"]))
        )
        rows.append(
            {
                "sentence_id": sentence["id"],
                "sentence_start": sentence["start"],
                "mapped_frame_t": mapped["t_seconds"],
                "age_seconds": round(float(sentence["start"]) - mapped["t_seconds"], 3),
                "difference": round(difference, 3),
                "valid": difference <= config.DEDUP_THRESHOLD,
            }
        )

    control_rows = []
    for row in rows[:6]:
        if "difference" not in row:
            continue
        far = max(
            by_time,
            key=lambda entry: abs(entry["t_seconds"] - row["mapped_frame_t"]),
        )
        probe = scratch / f"probe_{rows.index(row):03d}.jpg"
        difference = mean_difference(signature_of(probe), signature_of(Path(far["path"])))
        control_rows.append(
            {
                "sentence_id": row["sentence_id"],
                "wrong_frame_t": far["t_seconds"],
                "difference": round(difference, 3),
                "correctly_rejected": difference > config.DEDUP_THRESHOLD,
            }
        )

    checked = [row for row in rows if "difference" in row]
    verdict = {
        "sentences_total": len(sentences),
        "sentences_with_frame": len(population),
        "sentences_without_frame": len(sentences) - len(population),
        "sampled": len(checked),
        "threshold": config.DEDUP_THRESHOLD,
        "valid_mappings": sum(1 for row in checked if row["valid"]),
        "invalid_mappings": [row for row in checked if not row["valid"]],
        "worst_difference": max((row["difference"] for row in checked), default=None),
        "worst_age_seconds": max((row["age_seconds"] for row in checked), default=None),
        "negative_control": {
            "checked": len(control_rows),
            "correctly_rejected": sum(
                1 for row in control_rows if row["correctly_rejected"]
            ),
            "rows": control_rows,
        },
        "rows": checked,
    }
    report_path = work / "sync_verification.json"
    report_path.write_text(json.dumps(verdict, indent=1))
    report_path.chmod(0o600)
    shutil.rmtree(scratch, ignore_errors=True)

    passed = (
        verdict["sentences_without_frame"] == 0
        and verdict["valid_mappings"] == verdict["sampled"]
        and verdict["negative_control"]["checked"] > 0
        and verdict["negative_control"]["correctly_rejected"]
        == verdict["negative_control"]["checked"]
    )
    print(json.dumps({k: v for k, v in verdict.items() if k != "rows"}, indent=1))
    print("SYNC PROOF PASSED" if passed else "SYNC PROOF FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
    configured = configured_run()
    if configured is None:
        print(
            f"SKIP: no arguments given and {RECORDING_ENV} is unset or points at a missing "
            "file, so no sync check ran. Usage: verify_sync.py <video> <work-dir>"
        )
        raise SystemExit(0)
    video, work = configured
    if not (work / "transcript.json").is_file() or not (work / "frames.json").is_file():
        print(
            f"SKIP: {work} has no transcript.json and frames.json yet, so no sync check ran. "
            "Run the pipeline over the recording first."
        )
        raise SystemExit(0)
    raise SystemExit(main(video, work))
