from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import config

REQUIRED_FILTERS = ("drawtext", "drawbox", "hstack", "vstack", "scale", "pad")


@dataclass(frozen=True)
class Cell:
    position: int
    frame_id: int
    t_seconds: float
    label: str


@dataclass(frozen=True)
class Sheet:
    path: Path
    cells: list[Cell]
    cell_width: int
    cell_height: int
    columns: int
    rows: int


def clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")


def _fontfile(path: str) -> str:
    return path.replace("\\", "/").replace(":", r"\:")


def compose(
    frames: list,
    out_path: Path,
    columns: int = config.GRID_COLUMNS,
    cell_width: int = config.CELL_WIDTH,
    cell_height: int = config.CELL_HEIGHT,
    font: str | None = None,
) -> Sheet:
    if not frames:
        raise ValueError("no frames to compose")
    font = font or config.resolve_font()
    ffmpeg = config.resolve_ffmpeg(*REQUIRED_FILTERS)

    rows = -(-len(frames) // columns)
    blanks = rows * columns - len(frames)

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for frame in frames:
        cmd += ["-i", str(frame.path)]
    if blanks:
        cmd += ["-f", "lavfi", "-i", f"color=c=black:s={cell_width}x{cell_height}:d=1"]

    steps: list[str] = []
    cells: list[Cell] = []
    for position, frame in enumerate(frames):
        label = clock(frame.t_seconds)
        cells.append(
            Cell(
                position=position,
                frame_id=frame.id,
                t_seconds=frame.t_seconds,
                label=label,
            )
        )
        steps.append(
            f"[{position}:v]"
            f"scale={cell_width}:{cell_height}:force_original_aspect_ratio=decrease,"
            f"pad={cell_width}:{cell_height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"drawtext=fontfile='{_fontfile(font)}':text='{_escape(label)}':"
            f"x=6:y=6:fontsize=22:fontcolor=white:"
            f"box=1:boxcolor=black@0.65:boxborderw=5,"
            f"drawbox=x=0:y=0:w=iw:h=ih:color=gray@0.8:t=2"
            f"[c{position}]"
        )

    filler = len(frames)
    for row in range(rows):
        inputs = ""
        for column in range(columns):
            index = row * columns + column
            inputs += f"[c{index}]" if index < len(frames) else f"[{filler}:v]"
        steps.append(f"{inputs}hstack=inputs={columns}[r{row}]")

    if rows == 1:
        steps.append("[r0]copy[sheet]")
    else:
        steps.append(
            "".join(f"[r{row}]" for row in range(rows)) + f"vstack=inputs={rows}[sheet]"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd += [
        "-filter_complex",
        ";".join(steps),
        "-map",
        "[sheet]",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"contact sheet failed: {proc.stderr.strip()[:400]}")

    return Sheet(
        path=out_path,
        cells=cells,
        cell_width=cell_width,
        cell_height=cell_height,
        columns=columns,
        rows=rows,
    )
