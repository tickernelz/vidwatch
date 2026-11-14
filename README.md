# vidwatch

vidwatch turns a long meeting recording into replayable evidence an agent can query. It
transcribes locally with whisper.cpp, labels speakers with sherpa-onnx diarization, extracts
frames, drops the duplicates, and puts everything in a SQLite index with full-text search. The one
guarantee that makes it different: the second a sentence was spoken and the second its frame was
captured come from the same source. The frame's time is read back out of ffmpeg's `showinfo`
after the seek, not stored as the time that was requested, so "what was on screen while he said
this" is answered from a measured timestamp rather than an approximation.

Everything stays on the machine. vidwatch never sends audio or video anywhere, and it never calls
a vision model itself: it prepares images and returns their paths, and the calling agent decides
which ones are worth looking at.

## Why not the obvious alternative

The existing tools dump every frame into the agent's conversation context. A two-hour meeting is
then impossible: the context fills up long before the questions start. They also pick frames by
image change and attach the transcript afterwards, so a frame has no real relationship to the
second a sentence was spoken.

vidwatch inverts the pipeline. The transcript decides when a frame is taken: every sentence
anchors a capture at its own start second, a second path catches screen changes during silence,
and a coverage floor captures every 10 seconds regardless. Then it returns paths instead of
pixels. The agent asks for the next thing worth looking at, looks at that one image, and writes
back what it read. The reasoning behind each of these choices, with the numbers, is in
[docs/DESIGN.md](docs/DESIGN.md).

## Requirements

| Requirement | Notes |
|---|---|
| Python 3.10 or newer | Declared in `pyproject.toml` as `requires-python = ">=3.10"`. Run on 3.10, 3.11 and 3.12, which are also the only versions in the `pyproject.toml` classifiers. 3.13 and 3.14 are permitted by that floor and every dependency publishes wheels for them, but neither was run here. |
| `ffmpeg` with the `drawtext` filter | Used for frame extraction and for the timestamp labels on grid cells. A build without it is rejected with an error that names the missing filter, at the moment the filter is needed rather than at import; `vidwatch doctor` reports it up front. Some Homebrew builds lack `drawtext`. |
| `ffprobe` | Ships with ffmpeg |
| A whisper.cpp `whisper-cli` binary | See below; this is the one dependency with a platform catch |
| A TrueType font | DejaVu Sans is looked for first; on Linux `fc-match` is the fallback |
| `yt-dlp` | Optional, only needed to process an http(s) URL instead of a local file |
| About 580 MiB of disk for models | See the table below |

### The whisper.cpp binary, per platform

| Platform | How to get `whisper-cli` |
|---|---|
| Linux x86-64, Linux arm64, Windows x64 | Upstream publishes prebuilt release archives at <https://github.com/ggml-org/whisper.cpp/releases> |
| macOS | **whisper.cpp publishes no macOS CLI binary.** The only Apple artifact in its releases is an xcframework, which is a library, not a command. Install it yourself with `brew install whisper-cpp`, or with `pixi global install whisper.cpp`, or build from source. |

Point vidwatch at it with `VIDWATCH_WHISPER_CLI`, or put `whisper-cli` on `PATH`.

### Models

| File | Size | Purpose |
|---|---|---|
| `ggml-large-v3-turbo-q5_0.bin` | 547 MiB | Transcription |
| `ggml-silero-v6.2.0.bin` | 864 KiB | Voice activity detection. Not optional: without it, measured word output on this project's reference recording collapsed to about a quarter of the speech, with clean-looking output that simply stopped containing most of the meeting. |
| `sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 5.7 MiB | Speaker segmentation |
| `wespeaker_en_voxceleb_CAM++.onnx` | 28 MiB | Speaker embedding |

Roughly 580 MiB in total, dominated by the whisper model.

## Install

This project is **not on PyPI**. `pip install vidwatch` and `uvx vidwatch` do not work. Install
from the git URL:

```bash
uvx --from git+https://github.com/tickernelz/vidwatch vidwatch-mcp
```

Or into an environment you control:

```bash
git clone https://github.com/tickernelz/vidwatch
cd vidwatch
uv sync
```

Two console scripts are installed: `vidwatch` (the CLI) and `vidwatch-mcp` (the MCP server).

### Setup

`vidwatch setup` downloads the four required models into the models directory, verifying each
against a recorded SHA-256.

```bash
vidwatch setup --dry-run    # print every asset, its URL, its hash and its licence; download nothing
vidwatch setup              # download whatever is missing
```

| Flag | Effect |
|---|---|
| `--dry-run` | Show what would be downloaded, and where, without downloading |
| `--force` | Re-download even when the file is already present |
| `--only {whisper,vad,segmentation,embedding,titanet}` | Fetch one asset. `titanet` is the optional CC BY 4.0 speaker-embedding alternative described under Licence; it is not downloaded by default. |
| `--json` | Print the plan or the results as JSON instead of the readable summary. Progress still goes to stderr. |

`vidwatch setup` does **not** fetch the whisper.cpp `whisper-cli` binary. That is not in the asset
table and has to be on `PATH`, or pointed at with `VIDWATCH_WHISPER_CLI`.

### Check the machine

`vidwatch doctor` reports the ffmpeg and ffprobe it resolved, which of the required ffmpeg filters
that build actually carries, the font, whether `yt-dlp` is present, every model with its size, and
which transcription backends are usable. It exits `0` when everything required is in place and `1`
when something is missing, and each problem names the fix.

```bash
vidwatch doctor
vidwatch doctor --json      # same result as machine-readable JSON
vidwatch doctor --strict    # advisory findings count as problems, so exit 1 instead of 0
```

A finding is something that is not broken but will cost you quality. There is one today: the ASR
backend that would be selected automatically cannot produce word timestamps while another
available backend can. Word timestamps are what anchors frames to speech, so the finding names
`VIDWATCH_ASR_BACKEND` and the backend to set it to. By default a finding is printed under its own
heading and the exit code stays `0`; with `--strict` the same text moves into the problem list and
the exit code becomes `1`. Nothing else about `doctor` changes.

## Use it from your agent

vidwatch speaks MCP over stdio. Everything below comes from the harness's own documentation;
where a config path could not be verified from a primary source, it is not printed here.

Claude Code can do it in one command, with no file to edit:

```bash
claude mcp add vidwatch --scope user -- uvx --from git+https://github.com/tickernelz/vidwatch vidwatch-mcp
```

`--scope user` makes it available in every project; `--scope project` writes it to `.mcp.json` and
shares it with the repository. Without a scope flag it is added at `local` scope, which is private
to you and only in the current project. The `--` is required: everything after it is the command
that starts the server, so Claude Code passes `--from` to `uvx` instead of reading it as its own
option.

For every other harness it is a config file, in the shape that harness actually uses. Most take
the `mcpServers` shape:

```json
{
  "mcpServers": {
    "vidwatch": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "git+https://github.com/tickernelz/vidwatch", "vidwatch-mcp"]
    }
  }
}
```

| Harness | Config file |
|---|---|
| Claude Code | `.mcp.json` in the project, `~/.claude.json` for user scope |
| Claude Desktop | macOS `~/Library/Application Support/Claude/claude_desktop_config.json`, Windows `%APPDATA%\Claude\claude_desktop_config.json`, Linux `~/.config/Claude/claude_desktop_config.json` |
| Cursor | `.cursor/mcp.json`, `~/.cursor/mcp.json` |
| Devin Local | `.devin/mcp_config.json`, `~/.config/devin/mcp_config.json` — this is the current default for Windsurf users |
| Windsurf (legacy Cascade) | `~/.codeium/windsurf/mcp_config.json` — still valid, but legacy; prefer Devin Local above |
| Cline | `~/.cline/data/settings/cline_mcp_settings.json`; Cline's own docs also give `~/.cline/mcp.json`, and the two pages disagree |
| Gemini CLI | `~/.gemini/settings.json`, `.gemini/settings.json` |
| Warp | `~/.warp/.mcp.json`, `.warp/.mcp.json`. Warp's working-directory key is `working_directory`, not `cwd` |

Four harnesses need a different shape.

**VS Code** (Copilot agent mode) uses `servers`, in `.vscode/mcp.json`:

```json
{
  "servers": {
    "vidwatch": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "git+https://github.com/tickernelz/vidwatch", "vidwatch-mcp"]
    }
  }
}
```

**Zed** uses `context_servers`, in `~/.config/zed/settings.json`:

```json
{
  "context_servers": {
    "vidwatch": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/tickernelz/vidwatch", "vidwatch-mcp"]
    }
  }
}
```

**Goose** uses `extensions` and calls the command `cmd`, in `~/.config/goose/config.yaml`:

```yaml
extensions:
  vidwatch:
    type: stdio
    cmd: uvx
    args: ["--from", "git+https://github.com/tickernelz/vidwatch", "vidwatch-mcp"]
    timeout: 300
```

**opencode** uses `mcp`, and the command is one argv array, in `opencode.json`:

```json
{
  "mcp": {
    "vidwatch": {
      "type": "local",
      "enabled": true,
      "command": ["uvx", "--from", "git+https://github.com/tickernelz/vidwatch", "vidwatch-mcp"],
      "timeout": 30000
    }
  }
}
```

opencode's default tool-discovery timeout is 5000 ms. Raise it, as above, or a cold `uvx`
resolve will look like a broken server.

**Codex CLI** uses TOML, in `~/.codex/config.toml`. It can also be scoped to a project with
`.codex/config.toml`, which Codex reads for trusted projects only:

```toml
[mcp_servers.vidwatch]
command = "uvx"
args = ["--from", "git+https://github.com/tickernelz/vidwatch", "vidwatch-mcp"]
startup_timeout_sec = 30
tool_timeout_sec = 300
```

**Continue** wants a block file at `.continue/mcpServers/vidwatch.yaml`, and its `mcpServers` is a
list, not an object:

```yaml
name: vidwatch
version: 0.0.1
schema: v1
mcpServers:
  - name: vidwatch
    type: stdio
    command: uvx
    args:
      - "--from"
      - "git+https://github.com/tickernelz/vidwatch"
      - "vidwatch-mcp"
```

**JetBrains AI Assistant** and **LM Studio** take the `mcpServers` JSON above through an in-app
dialog. Neither documents an on-disk config path, so none is given here.

**Aider has no MCP support at all.** Use the CLI below instead.

### A note on timeouts

Transcription takes minutes, not seconds. vidwatch is built for this: `watch_video` returns
immediately with a `video_id` and a status, the work runs on a background thread, and you call it
again with the same source to see progress. Nothing heavy loads during MCP initialize. Still, set
a generous per-tool timeout where your harness exposes one, as shown above.

## CLI

A harness that cannot speak MCP can shell out. `watch`, `moment`, `pending`, `status`, `ask` and
`search` print JSON on stdout; progress goes to stderr, so piping stdout into a JSON parser is
safe. `doctor` and `setup` print a readable report by default and the same content as JSON with
`--json`.

```bash
vidwatch setup                             # download the models
vidwatch doctor                            # check binaries, filters, models, backends
vidwatch watch /path/to/recording.mp4      # process a file or an http(s) URL
vidwatch status                            # list indexed videos and their freshness
vidwatch pending <video_id>                # next grid and next frame that still need looking at
vidwatch moment <video_id> <seconds>       # everything known about one second
vidwatch ask <video_id> <question...>      # answer from indexed evidence
vidwatch search <query...>                 # search across every indexed video
```

`watch` takes `--force` to reprocess a video that is already indexed, and `--poll` to change how
often it re-checks the running job. `pending` and `search` take `--limit`. `doctor` and `setup`
both print a readable report by default and JSON with `--json`. `doctor` also takes `--strict`,
and `setup` takes `--force`, `--only` and `--dry-run`.

Exit codes: `0` success, `1` the watch job failed or `doctor` found a missing requirement, `2` the
input was refused, `3` something the environment could not provide, such as a missing binary or
model.

## MCP tools

| Tool | What it does |
|---|---|
| `watch_video` | Process a local file or http(s) URL into the index. Returns a `video_id`, a status and counts; never a list of frames. Call it again with the same source to poll progress. Audio-only files such as voice notes skip the frame and grid stages and index the transcript only; `has_video` in the result says which. |
| `next_analysis` | Hand back the next picture that still needs looking at, with its time range and the transcript spoken over it. Units already recorded are never returned twice. |
| `record_analysis` | Store what was seen in a picture. `screen_text` is rejected for a grid, because downscaled cells were measured misreading small text. |
| `get_moment` | Everything known about one second: surrounding sentences with speaker labels, the frame on screen, the grids containing it, and any analysis already recorded. |
| `ask_video` | Answer a question about one video from indexed evidence, citing seconds and speakers. When nothing matches, the status is `inconclusive` and no answer is invented. |
| `search_library` | Search transcripts and recorded analyses across every indexed video. |
| `list_watched` | List indexed videos with their freshness: `fresh`, `stale`, `config_changed` or `missing`. |

`next_analysis` and `get_moment` return file paths, not image data. That is the default on
purpose: paths cost no tokens and let the agent decide what is worth opening. If your harness
cannot read a local file, set `VIDWATCH_INLINE_IMAGES=1` and those two tools will also return
real MCP image blocks. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for the bounds, and read
the limitation below before you turn it on.

## How it works

The transcript decides when a frame is taken; the frame's timestamp is read back from ffmpeg
rather than assumed; near-identical frames are dropped without breaking the sentence-to-frame
mapping. Every threshold in the pipeline was chosen from a measurement on one real 854-second
recording, and both the reasoning and the numbers are written down:

- [docs/DESIGN.md](docs/DESIGN.md) — why each decision is what it is, including the ones that were
  tried and reversed
- [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) — the numbers themselves, including the sweeps that
  did not support the change they were meant to justify
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — every environment variable, its default and its
  effect

## Limitations

**Scope.** vidwatch does not edit or cut video, does not stream, and does not analyse a meeting
while it is running. It answers questions about a recording that already exists.

**Speaker labels are not identities.** Labels are `speaker_00`, `speaker_01` and so on. There is
no face recognition and no name matching. Worse, the number of clusters found in automatic mode is
not a finding about how many people were in the room: on the reference recording the cluster count
fell monotonically as the threshold rose, with no stable point, so any automatic number is an
artefact of the threshold. Set `VIDWATCH_NUM_SPEAKERS` when you know the count.

**Whisper invents speech over silence.** This is measured, not theoretical: on the reference
recording, whisper.cpp produced a sentence inside three seconds of complete silence. Clamping to
the file duration only catches the inventions that land outside the duration. The gate that exists
for the rest uses the diarization speech map: a sentence overlapping no speaker turn at all is
marked `speech_backed: false`, and the count is reported. Those sentences are kept rather than
dropped, because diarization also misses very short speech, and deleting real meeting content is
the worse error. Treat `speech_backed: false` as a flag to check, not as proof of either.

**Grids are for structure, frames are for text.** A 3x3 contact sheet is nine times cheaper in
calls. At the composed cell size of 768 px it still lost table contents, the URL and the tab
title; at 512 px cells two participant names came back misread, each wrong by one or two letters:
close enough to look correct. Inline mode hands over 522 px cells, which is that weaker shape. So
a claim taken from a grid may only concern layout, order and change. Quoted on-screen text is
admissible only from a single full frame, and the database enforces that with a CHECK rather than
trusting the caller.

**Inline images are opt-in for a reason.** Continue is a verified hard failure: a non-text block
becomes the literal string `Error: tool call received unsupported item of type "image"` in the
model's context. Passing tool-result images through to the model was verified to work in Gemini
CLI, Cursor, Claude Code, Codex CLI, Cline and VS Code. It is unverified in Claude Desktop, Zed,
Windsurf, LM Studio and Goose. Paths always work, everywhere.

Inline mode is also bounded, and the bounds fail closed: at most 4 images per result, 2 MiB per
file, a 1568 px long edge, and a `mimeType` read from magic bytes rather than the extension.
Anything refused comes back as a path with the measured reason, so the call still succeeds.

A full frame is 1024x576 and is attached untouched. A grid sheet is composed at 2304x1296, which
is over the long edge, so inline mode attaches a downscaled copy at 1568x882 instead, written once
into a cache directory beside the grids and reused after that. That leaves each cell at 522x294,
and the text block in front of the image says so rather than leaving you to work it out: it gives
the downscaled size and the cell size and places it "just above the cell 512 shape where the
readability test found timestamps and the order of changes still legible while page contents were
not and participant names came back misread: layout, ordering and change only". That wording is
careful on purpose. 522x294 was never itself measured; cell 512 was, and it is the nearest
measured shape, recorded in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md). Quote on-screen text
from a frame, never from a downscaled grid.

**Not on PyPI.** Install from the git URL. Any instruction telling you to run `pip install
vidwatch` or `uvx vidwatch` is wrong.

**The numbers come from one recording.** Every measurement in `docs/` was taken on a single
854-second, 1920x1080 Google Meet screen share of an ERP application. They are real, they are
reproducible, and they are one sample. A webcam grid or a field recording may well need different
thresholds.

## Licence

The vidwatch code is MIT; see [LICENSE](LICENSE).

The models are a separate matter and are **not uniformly MIT**. whisper.cpp, the GGML whisper
models, the Silero VAD model and the sherpa-onnx pyannote segmentation model are all MIT. The
default speaker-embedding model, `wespeaker_en_voxceleb_CAM++.onnx`, is not clean: its publishers
state three different licences for weights from the same recipe, and it inherits a VoxCeleb
"research purposes" clause. It is never vendored; it is downloaded on request. If that clause
matters to you, `nemo_en_titanet_large.onnx` is an explicitly CC BY 4.0 alternative from the same
sherpa-onnx model host. Note that every diarization number in `docs/` was measured with the
wespeaker model, so switching invalidates those numbers.
