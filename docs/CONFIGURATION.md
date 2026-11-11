# Configuration

Every setting is an environment variable. There is no configuration file. The values below were
read from the running code, not from the design notes.

## Where files go

Three variables decide where vidwatch keeps models and intermediate work.

| Variable | Default | Effect |
|---|---|---|
| `VIDWATCH_DATA_DIR` | the platform user-data directory | Root for everything vidwatch stores. Only used when `VIDWATCH_MODELS` or `VIDWATCH_WORK` is unset and no repo-local directory applies. |
| `VIDWATCH_MODELS` | `<data dir>/models`, or a repo-local `models/` when running from a source checkout | Directory holding the model files. |
| `VIDWATCH_WORK` | `<data dir>/work`, or a repo-local `work/` when running from a source checkout | Directory holding extracted audio, frames, grids and `index.db`. |

Platform user-data directory:

| Platform | Path |
|---|---|
| Linux, BSD | `$XDG_DATA_HOME/vidwatch`, or `~/.local/share/vidwatch` when `XDG_DATA_HOME` is unset |
| macOS | `~/Library/Application Support/vidwatch` |
| Windows | `%LOCALAPPDATA%\vidwatch` |

### Precedence, which surprises people

For `models/` and `work/` the order is:

1. The explicit variable (`VIDWATCH_MODELS`, `VIDWATCH_WORK`) if it is set and not empty.
2. The repo-local directory, **if this is a source checkout and that directory already exists**.
3. `<data dir>/<name>`.

Step 2 exists only in a source checkout. vidwatch decides that by looking for a `pyproject.toml`
next to the package's own parent directory; if there is none, there is no repo-local layer at all
and step 2 is skipped. So an installed copy — `uvx`, `pip install`, a wheel in a virtualenv —
always resolves to step 1 or step 3, and no stray `models/` directory in some unrelated parent can
capture it.

Inside a checkout, step 2 outranks `VIDWATCH_DATA_DIR`. That is deliberate: an existing developer
checkout keeps working with no migration. It also means that inside a checkout that already has a
`models/` directory, setting `VIDWATCH_DATA_DIR` alone will not move the models. Set
`VIDWATCH_MODELS` directly if you want to move them. Outside a checkout `VIDWATCH_DATA_DIR` is
obeyed immediately.

## Model overrides

| Variable | Default | Effect |
|---|---|---|
| `VIDWATCH_WHISPER_MODEL` | `<models>/ggml-large-v3-turbo-q5_0.bin` | Absolute path to the GGML whisper model. |
| `VIDWATCH_VAD_MODEL` | `<models>/ggml-silero-v6.2.0.bin` | Absolute path to the GGML Silero VAD model. |

Both are expanded with `~`. Both follow `VIDWATCH_MODELS` when unset, so moving the model
directory moves them too.

Changing the whisper model changes the transcript, and every ASR number in
`MEASUREMENTS.md` was measured with the default. The same applies to the diarization models:
do not swap them and then read the diarization tables as if they still held.

## Transcription backend

| Variable | Default | Effect |
|---|---|---|
| `VIDWATCH_WHISPER_CLI` | unset | Absolute path to a whisper.cpp `whisper-cli` binary. Checked before `PATH`. |
| `VIDWATCH_ASR_BACKEND` | unset, meaning a backend is chosen by preference order and then probed | Force one backend. Accepts `windows-vulkan`, `linux-vulkan`, `cpu`. Any other value raises `ValueError` naming the three. |
| `VIDWATCH_ASR_CPUS` | unset, meaning the efficiency cores listed in `/sys/devices/cpu_atom/cpus` on a hybrid Intel CPU, otherwise no pinning | CPU list passed to `taskset -c` for every whisper.cpp launch, for example `12-15`. `all` disables pinning. |
| `VIDWATCH_WINDOWS_STAGE` | unset, inferred from a single Windows user profile under `/mnt` | Staging directory on a mounted Windows drive, used only by the `windows-vulkan` backend under WSL. Required when zero or several Windows profiles are found. |

Binary search order for a backend: `VIDWATCH_WHISPER_CLI`, then `PATH`, then
`/opt/homebrew/bin`, `/usr/local/bin`, `/usr/bin`, then a `bench/` build in the checkout. The last
step, like the repo-local `models/` layer above, exists only in a source checkout; an installed
copy stops at `/usr/bin`. `bench/` is a developer convenience and is not committed, so a fresh
clone has no such build either and the search ends at `/usr/bin` there too.

### How a backend is chosen when you do not force one

The order is built first, then each candidate is probed with a one-second clip and the first that
succeeds wins:

1. Opt-in backends are removed. Today that is `cpu`, so automatic selection never returns it.
   When no GPU backend works, selection fails with the reason of each candidate instead of
   silently transcribing on the CPU.
2. Of what is left, backends that can afford word timestamps come first.

On a native Linux host the probe order is `windows-vulkan` (reported unavailable, it needs WSL
interop) and then `linux-vulkan`, which runs on the GPU through Mesa Vulkan and gives word
timestamps with `ggml-large-v3.bin`.

`cpu` is opt-in: set `VIDWATCH_ASR_BACKEND=cpu` to use it. `MEASUREMENTS.md` records it at
0.23x realtime on WSL.

Inside WSL, `linux-vulkan` runs on Dozen and cannot produce word timestamps (DTW alignment needs
flash attention off and that costs 29x on the encode), and it aborts on `ggml-large-v3.bin`.
There `windows-vulkan` is the capable backend. Both limits are applied only when WSL is detected
(`WSL_DISTRO_NAME` or a kernel release containing `microsoft`).

All whisper.cpp backends are launched under `nice -n 10` when `nice` is on `PATH`, and pinned with
`taskset` to the CPUs named by `VIDWATCH_ASR_CPUS`. The pin caps the CPU the transcription can take,
so the desktop stays responsive; it costs about 30 percent of wall time on the reference machine,
see `MEASUREMENTS.md`.

## Diarization

| Variable | Default | Effect |
|---|---|---|
| `VIDWATCH_NUM_SPEAKERS` | `-1`, meaning automatic clustering | Fixed number of speakers. Set it when you know the number. |
| `VIDWATCH_CLUSTER_THRESHOLD` | `0.8` | Clustering threshold, used only in automatic mode. |

The speaker sweep in `MEASUREMENTS.md` found no stable cluster count on the test audio: the count
falls monotonically as the threshold rises. So a number produced by automatic mode is an artefact
of the threshold, not a finding about how many people were present. Prefer setting
`VIDWATCH_NUM_SPEAKERS` when you know it.

## Returning images inline

| Variable | Default | Effect |
|---|---|---|
| `VIDWATCH_INLINE_IMAGES` | unset, meaning off | When set to `1`, `true`, `yes` or `on`, the `next_analysis` and `get_moment` tools return real MCP image blocks in addition to the paths. For harnesses that cannot open a local path. |

Paths are the default, and they are the better setting for most callers: they cost no tokens and
they let the agent decide what is worth looking at. Turn inline mode on when your harness cannot
read a local file.

Four bounds are enforced, read from `server.py`:

| Bound | Value |
|---|---|
| Images per result | 4 |
| Bytes per file | 2,097,152 (2 MiB) |
| Long edge | 1568 px. A grid over it is downscaled to fit rather than refused; see below. |
| `mimeType` | Derived from the file's magic bytes, never from the extension. A file that is neither JPEG nor PNG is refused. |

The bounds fail closed. Anything refused degrades to a path with the measured reason attached
under `inline_images.path_only`; the call still succeeds. Paths are returned either way.

Measured on this project's own artefacts: a full frame is 1024x576 and is attached untouched. A
grid contact sheet is composed at 2304x1296, which is over the 1568 px long edge, so a grid is not
attached as it stands. It is downscaled to 1568x882 first, with ffmpeg's `scale` filter, and the
downscaled copy is what gets attached.

The downscaled copy is written into an `inline/` directory inside that video's work directory,
with the source size and mtime in its filename, so it is produced once and reused afterwards and a
regenerated grid never serves a stale copy. The directory is created `0700`.

That downscale makes each cell 522x294, and the text block placed in front of the image says so:
it gives the new size and the cell size, then places it "just above the cell 512 shape where the
readability test found timestamps and the order of changes still legible while page contents were
not and participant names came back misread: layout, ordering and change only". 522x294 was never
itself measured. Cell 512 was, in `MEASUREMENTS.md`, where it still gave the timestamp and the
order of changes but misread participant names, and it is the nearest measured shape. Nothing about the rule changes: quoted on-screen
text is admissible from a frame, never from a grid, and the database still enforces it.

The downscale is attempted for grids only, and only after the raw file has already been refused
for being oversized. If it cannot be done — no ffmpeg with `scale`, an unwritable work directory,
a failing ffmpeg — the grid degrades to a path with that reason attached, exactly as before.

One consequence worth knowing: in inline mode only, `next_analysis` and `get_moment` register
without a structured output schema, because the installed `mcp` API rejects a list result against
a dict schema. In the default mode all seven tools are structured.

Leave it off for Continue. Continue is a verified hard failure: a non-text block becomes the
literal string `Error: tool call received unsupported item of type "image"` in the model's
context. See the README for the full verified list.

## Values that are not environment variables

The thresholds that the measurements justify are constants in `src/vidwatch/config.py`, not
settings: `FRAME_WIDTH`, `CELL_WIDTH`, `CELL_HEIGHT`, `GRID_COLUMNS`, `GRID_ROWS`,
`SCENE_THRESHOLD`, `DEDUP_THRESHOLD`, `WITHIN_SEGMENT_GAP`, `SILENCE_FLOOR_SECONDS`,
`DETAIL_DELTA`. Each one has a measured reason in `DESIGN.md`. Changing one invalidates the
tables in `MEASUREMENTS.md`, and the index records a config hash so a video processed under
different thresholds is reported as `config_changed` rather than silently reused.

## External tools

vidwatch does not configure these; it finds them the first time it needs them and fails with a
named error if they are missing. None of them is probed at import or during MCP initialize, which
is why an MCP client's discovery timeout is never spent on them. `vidwatch doctor` runs the same
resolution deliberately, so you can see the answer before a job depends on it.

| Tool | How it is found |
|---|---|
| `ffmpeg` | `/usr/bin`, `/usr/local/bin`, `/opt/homebrew/bin`, then `PATH`. Chosen by the filters it actually carries, not by `PATH` order, so a build without `drawtext` is rejected with a named error instead of failing later. |
| `ffprobe` | The same three directories, then `PATH`. |
| A TrueType font | Platform-specific DejaVu Sans locations first, then `fc-match` on Linux. Used only for the timestamp labels drawn on grid cells. |
