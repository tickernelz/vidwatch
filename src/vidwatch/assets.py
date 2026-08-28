from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Asset:
    key: str
    filename: str
    config_name: str
    url: str
    sha256: str
    size: int
    license: str
    required: bool
    note: str


ASSETS = (
    Asset(
        key="whisper",
        filename="ggml-large-v3-turbo-q5_0.bin",
        config_name="WHISPER_MODEL",
        url="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        sha256="394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        size=574041195,
        license="MIT",
        required=True,
        note="whisper.cpp ggml build of OpenAI Whisper large-v3-turbo, q5_0 quantised",
    ),
    Asset(
        key="vad",
        filename="ggml-silero-v6.2.0.bin",
        config_name="VAD_MODEL",
        url="https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
        sha256="2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
        size=885098,
        license="MIT",
        required=True,
        note="Silero VAD v6.2.0 in ggml form, used by whisper.cpp --vad",
    ),
    Asset(
        key="segmentation",
        filename="sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
        config_name="SEGMENTATION_MODEL",
        url="https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx",
        sha256="220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        size=5992913,
        license="MIT",
        required=True,
        note="pyannote segmentation-3.0 exported to ONNX by sherpa-onnx, redistribution is un-gated",
    ),
    Asset(
        key="embedding",
        filename="wespeaker_en_voxceleb_CAM++.onnx",
        config_name="EMBEDDING_MODEL",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_CAM%2B%2B.onnx",
        sha256="c46fad10b5f81e1aa4a60c162714208577093655076c5450f8c469e522ec54ef",
        size=29292684,
        license="UNSETTLED: its publishers state three different licences and the VoxCeleb "
        "training data carries a research-purposes clause. Downloaded from upstream on "
        "request only, never redistributed by this project. Read the upstream terms before "
        "any commercial use.",
        required=True,
        note="WeSpeaker CAM++ speaker embedding; every diarization number in docs/ was measured "
        "with this model, so it stays the default",
    ),
    Asset(
        key="titanet",
        filename="nemo_en_titanet_large.onnx",
        config_name="",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_large.onnx",
        sha256="d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77",
        size=101405493,
        license="CC BY 4.0",
        required=False,
        note="NVIDIA NeMo TitaNet-Large, a clearly licensed alternative to the embedding model; "
        "vidwatch does not use it by default and no measurement in docs/ was made with it",
    ),
)

USER_AGENT = "vidwatch-setup"
CHUNK_BYTES = 1 << 20
CONNECT_TIMEOUT = 60.0
PROGRESS_INTERVAL = 0.5
MEBIBYTE = 1 << 20


def by_key(key: str) -> Asset:
    for asset in ASSETS:
        if asset.key == key:
            return asset
    raise ValueError(f"unknown asset {key!r}, expected one of {', '.join(keys())}")


def keys() -> list[str]:
    return [asset.key for asset in ASSETS]


def target(asset: Asset) -> Path:
    configured = getattr(config, asset.config_name, None) if asset.config_name else None
    return Path(configured) if configured else config.MODELS / asset.filename


def state(asset: Asset) -> dict:
    destination = target(asset)
    present = destination.is_file()
    size = destination.stat().st_size if present else 0
    return {
        "key": asset.key,
        "path": str(destination),
        "present": present,
        "bytes": size,
        "expected_bytes": asset.size,
        "complete": present and size == asset.size,
        "required": asset.required,
        "url": asset.url,
        "sha256": asset.sha256,
        "license": asset.license,
        "note": asset.note,
    }


def report() -> list[dict]:
    return [state(asset) for asset in ASSETS]


def selection(only: str | None = None) -> list[Asset]:
    if only:
        return [by_key(only)]
    return [asset for asset in ASSETS if asset.required]


def megabytes(size: int) -> str:
    return f"{size / MEBIBYTE:.1f} MiB"


def _draw(name: str, done: int, total: int, started: float) -> None:
    elapsed = max(time.perf_counter() - started, 1e-6)
    share = f"{done * 100.0 / total:5.1f}%" if total > 0 else "     "
    print(
        f"\r  {name} {share} {done / MEBIBYTE:8.1f}/{total / MEBIBYTE:.1f} MiB"
        f" {done / elapsed / MEBIBYTE:6.2f} MiB/s",
        end="",
        file=sys.stderr,
        flush=True,
    )


def _open(asset: Asset):
    request = urllib.request.Request(asset.url, headers={"User-Agent": USER_AGENT})
    try:
        return urllib.request.urlopen(request, timeout=CONNECT_TIMEOUT)
    except urllib.error.HTTPError as failure:
        raise RuntimeError(
            f"{asset.key}: upstream returned HTTP {failure.code} for {asset.url}"
        ) from None
    except OSError as failure:
        raise RuntimeError(f"{asset.key}: cannot reach {asset.url}: {failure}") from None


def fetch(asset: Asset, force: bool = False) -> dict:
    destination = target(asset)
    if destination.is_file() and not force:
        return {
            "key": asset.key,
            "path": str(destination),
            "action": "kept",
            "bytes": destination.stat().st_size,
            "seconds": 0.0,
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, scratch_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part"
    )
    os.close(handle)
    scratch = Path(scratch_name)
    digest = hashlib.sha256()
    written = 0
    started = time.perf_counter()
    try:
        with open(scratch, "wb") as sink, _open(asset) as stream:
            declared = int(stream.headers.get("content-length") or 0) or asset.size
            drawn = 0.0
            while chunk := stream.read(CHUNK_BYTES):
                sink.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if time.perf_counter() - drawn >= PROGRESS_INTERVAL:
                    drawn = time.perf_counter()
                    _draw(destination.name, written, declared, started)
        _draw(destination.name, written, declared, started)
        print(file=sys.stderr, flush=True)

        if written != asset.size:
            raise RuntimeError(
                f"{asset.key}: expected {asset.size} bytes from {asset.url}, received {written}"
            )
        actual = digest.hexdigest()
        if actual != asset.sha256:
            raise RuntimeError(
                f"{asset.key}: sha256 mismatch, expected {asset.sha256}, received {actual}; "
                f"the file behind {asset.url} is not the one vidwatch was verified against"
            )
        os.replace(scratch, destination)
    except BaseException:
        scratch.unlink(missing_ok=True)
        raise

    return {
        "key": asset.key,
        "path": str(destination),
        "action": "downloaded",
        "bytes": written,
        "sha256": actual,
        "seconds": round(time.perf_counter() - started, 2),
    }
