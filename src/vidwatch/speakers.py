from __future__ import annotations

import bisect
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config

MIN_DURATION_ON = 0.3
MIN_DURATION_OFF = 0.5
EXPECTED_SAMPLE_RATE = 16000

AUTO_CLUSTER_WARNING = (
    "voice_clusters came from automatic clustering and is not a count of people: on this recording the "
    "cluster total fell monotonically with the threshold and never settled, so any auto number is a "
    "threshold artefact. Pass num_speakers, or set VIDWATCH_NUM_SPEAKERS, to the number of participants."
)

CONTESTED_BELOW = 0.75
CONTESTED_LIMIT = 0.15
UNRELIABLE_LABEL_WARNING = (
    "speaker labels on this recording were measured unreliable: on too many sentences the "
    "winning speaker barely outvoted another, so a label is close to a coin flip. Read the "
    "transcript as unattributed speech and recover who spoke from what was said."
)


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: int


def read_mono16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        if (channels, width, rate) != (1, 2, EXPECTED_SAMPLE_RATE):
            raise ValueError(
                f"{path.name}: expected mono/16-bit/16kHz, got {channels}ch "
                f"{width * 8}bit {rate}Hz"
            )
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def diarize(
    audio_path: Path,
    segmentation_model: Path,
    embedding_model: Path,
    num_speakers: int | None = None,
    cluster_threshold: float | None = None,
    min_duration_on: float | None = None,
) -> list[Turn]:
    import sherpa_onnx

    for path in (segmentation_model, embedding_model):
        if not path.is_file():
            raise FileNotFoundError(path)

    clusters = config.NUM_SPEAKERS if num_speakers is None else int(num_speakers)
    threshold = (
        config.CLUSTER_THRESHOLD if cluster_threshold is None else float(cluster_threshold)
    )
    speech_floor = MIN_DURATION_ON if min_duration_on is None else float(min_duration_on)

    settings = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(segmentation_model)
            ),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(embedding_model)
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=clusters, threshold=threshold
        ),
        min_duration_on=speech_floor,
        min_duration_off=MIN_DURATION_OFF,
    )
    if not settings.validate():
        raise RuntimeError("sherpa-onnx rejected the diarization config")

    diarizer = sherpa_onnx.OfflineSpeakerDiarization(settings)
    if diarizer.sample_rate != EXPECTED_SAMPLE_RATE:
        raise RuntimeError(f"diarizer expects {diarizer.sample_rate}Hz")

    audio = read_mono16k(audio_path)
    result = diarizer.process(audio).sort_by_start_time()
    return [Turn(round(r.start, 3), round(r.end, 3), r.speaker) for r in result]


def label_sentences(sentences: list[dict], turns: list[Turn]) -> list[dict]:
    if not turns:
        return [
            dict(sentence, speaker=None, speech_backed=False) for sentence in sentences
        ]

    ordered = sorted(turns, key=lambda turn: turn.start)
    labelled: list[dict] = []
    for sentence in sentences:
        sentence_start = float(sentence["start"])
        sentence_end = float(sentence["end"])
        overlap_per_speaker: dict[int, float] = {}

        for turn in ordered:
            if turn.start >= sentence_end:
                break
            if turn.end <= sentence_start:
                continue
            overlap = min(sentence_end, turn.end) - max(sentence_start, turn.start)
            if overlap > 0:
                overlap_per_speaker[turn.speaker] = (
                    overlap_per_speaker.get(turn.speaker, 0.0) + overlap
                )

        total = sum(overlap_per_speaker.values())
        winner = (
            max(overlap_per_speaker.items(), key=lambda item: item[1])[0]
            if overlap_per_speaker
            else None
        )
        confidence = (
            round(overlap_per_speaker[winner] / total, 3)
            if winner is not None and total > 0
            else None
        )
        labelled.append(
            dict(
                sentence,
                speaker=winner,
                speech_backed=bool(overlap_per_speaker),
                speaker_confidence=confidence,
            )
        )
    return labelled


def confidence_summary(labelled: list[dict]) -> dict:
    """How decisive each sentence label was, measured from turn overlap alone."""
    scored = [
        item["speaker_confidence"]
        for item in labelled
        if item.get("speaker_confidence") is not None
    ]
    if not scored:
        return {"labelled_sentences": 0, "contested_fraction": None, "median_confidence": None}
    scored.sort()
    contested = sum(1 for value in scored if value < CONTESTED_BELOW)
    return {
        "labelled_sentences": len(scored),
        "median_confidence": round(scored[len(scored) // 2], 3),
        "contested_sentences": contested,
        "contested_fraction": round(contested / len(scored), 3),
    }


def labels_are_reliable(summary: dict) -> bool:
    share = summary.get("contested_fraction")
    return share is not None and share <= CONTESTED_LIMIT
