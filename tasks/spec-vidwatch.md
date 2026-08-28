# Spec: vidwatch — analysing long meeting recordings for OMP

This is the original approved spec, preserved as written. It records what was decided before the
work started, not what the project became; its checkboxes and its technology choices are left
exactly as they were. For what was actually built and measured, read `docs/DESIGN.md` and
`docs/MEASUREMENTS.md`.

Status: approved through an interview on 2026-08-21.

## The problem

OMP cannot watch video. The tools that exist on the internet (`claude-video`,
`claude-real-video`) dump every frame into the agent's conversation context, so a 2 hour meeting
is impossible to process: the context fills up and the cost is large. On top of that, not one of
them guarantees that the frame shown really matches the second of the sentence being spoken.

## Main use case

Meeting recordings, from tens of minutes to several hours. Questions it has to be able to answer:

- "At minute 47, what did he say, and what was on his screen?"
- "When he was explaining the pricing, which part was he pointing at?"
- "Who proposed moving to PostgreSQL, and at what second?"

Absolute requirement: **the second of the sentence and the second of the frame must genuinely
come from the same source**, not from an approximation.

## Decisions already locked

| Item | Decision | Reason |
|---|---|---|
| Transcript | Local Whisper, per-word timestamps | Meeting content is sensitive; the timestamped DashScope path requires the audio to be downloadable from the internet |
| Visual side | DashScope `qwen3-vl-flash` | 262k context, $0.05 per million input tokens; only the selected frames leave |
| Speaker labels | In the first version | For meeting minutes, "who said it" matters |
| Re-query index | In the first version | Without it, every question means reprocessing for hours |
| OMP skill | In the first version | So OMP knows by itself when it should watch |
| Test material | The reference recording (14 minutes, 1080p) | A real recording belonging to the user |

A correction to what I said during the interview: diarization does **not** need a 2 GB torch.
`sherpa-onnx` runs it through onnxruntime with two small ONNX models, with no account and no
token. The install size is far smaller than I estimated.

## Architecture

The pipeline is inverted from the common approach: **the transcript decides when a frame is
taken.**

1. **Fetch the source** — `yt-dlp` for URLs, copy for local files.
2. **Audio** — `ffmpeg` to mono 16 kHz WAV (the format whisper and sherpa-onnx need).
3. **Transcript** — `faster-whisper`, per-word and per-sentence timestamps.
4. **Speakers** — `sherpa-onnx` diarization; every sentence gets a speaker label from the largest
   time overlap.
5. **Sentence-driven frames** — for every sentence, take a frame at its start second.
6. **Screen-change frames** — a second path catches slide changes while nobody is speaking.
7. **Drop twin frames** — a frame nearly identical to the previously kept frame is dropped, but
   the sentence-to-frame mapping stays intact. One slide talked over by 300 sentences stays one
   frame, and all 300 sentences point at that frame.
8. **Visual pass** — frames are grouped by time window and sent to `qwen3-vl-flash` together with
   that window's transcript slice, producing per-window notes plus the text readable on screen.
9. **Index** — all of it goes into SQLite with full-text search.

## Output contract

Evidence is kept whole on disk and is never summarised away:

| File | Contents |
|---|---|
| `transcript.json` | sentences: `start`, `end`, `text`, `words[]`, `speaker` |
| `frames.json` | frames: `path`, `t_seconds` (original PTS), `reason`, `sentence_ids[]` |
| `frames/` | JPEG files |
| `windows/NNN.json` | per-window notes + on-screen text as read by the model |
| `index.db` | SQLite: sentences, frames, windows, FTS5 |

Only the final answer is summarised. Any second can be reopened without reprocessing.

## MCP tools

| Tool | Function |
|---|---|
| `watch_video` | Process one video into a full analysis; return a `video_id` + a short summary |
| `ask_video` | Ask about one video; the answer cites seconds and speakers |
| `get_moment` | Given a second, return the surrounding sentences + the frame in effect at that time |
| `search_library` | Search across every video ever processed |
| `list_watched` | List the videos already in the index |

`get_moment` returns frame paths, not images, so OMP decides for itself when to call
`inspect_image`.

## Acceptance criteria

In scope:

- [ ] Local videos and URLs supported by `yt-dlp` can be processed
- [ ] Word-timestamped transcript from local whisper, without sending audio out
- [ ] A speaker label on every sentence
- [ ] Every sentence has the frame that was in effect at that second
- [ ] Screen changes during silence are still captured
- [ ] Twin frames are dropped without breaking the sentence-to-frame mapping
- [ ] Per-window visual pass with `qwen3-vl-flash`, slide text readable
- [ ] SQLite index; asking again does not reprocess
- [ ] MCP server with the five tools above, registered in OMP
- [ ] A thin OMP skill through `manage_skill`
- [ ] Sync proof: tested on a real recording, with the sentence second and the frame second matched

Out of scope for this version:

- Sending meeting audio to any service
- Timestamps from DashScope
- Face recognition or real identities (speaker labels are only `speaker_00` and so on)
- Editing or cutting video
- Streaming, or live analysis while the meeting is running

## Known risks

| Risk | Handling |
|---|---|
| Whisper speed on CPU for 2 hours of audio | Measure it on the test recording before writing the pipeline |
| Whisper quality for Indonesian | Measure it on the test recording; if it is weak, raise the model size |
| Slide text not readable | Frames raised to 1024 px wide, proven on the test recording |
| Frame count exploding on a long meeting | Dedup measures real pixel difference; measured on the test recording |
| Visual window context limit | Windows capped by frame count, not only by duration |
