# vidwatch measurements

Every number here was measured on this machine, not estimated. Test file: the reference
recording — 854.4 seconds, 1920x1080, a Google Meet screen share of an ERP application, two
participants.

Machine: 12th Gen Intel i5-12600K (16 threads), AMD RX 6800 XT, WSL2, 34 GB RAM.

## Full pipeline, one run

| Stage | Time | Result |
|---|---|---|
| probe | < 1 second | byte identity, duration, config hash |
| audio | ~3 seconds | mono 16 kHz WAV, 27.3 MB |
| asr | 26.5 seconds | 302 sentences, language `id`, word timestamps present |
| diarize | 99 to 160 seconds | 350 turns |
| frames | ~150 seconds | 449 candidates, 0 failures, 97 kept |
| grids | ~3 seconds | 11 sheets of 3x3, cell 768x432 |
| index | < 1 second | SQLite + FTS5 |
| **total** | **~5 minutes** | for a 14 minute recording |

Second run with nothing changed: 0.004 seconds, `reused=True`.

## ASR

| Path | Speed | Word timestamps |
|---|---|---|
| Windows Vulkan through WSL interop | 32.19x realtime | yes |
| Vulkan inside WSL through Dozen | 20.68x realtime | no |
| CPU, 16 threads | 0.23x realtime | — |

CPU means about 62 minutes for 14 minutes of audio. The CPU benchmark was stopped after 20
minutes because it was contaminating every other measurement.

ROCm is not available: the official build ships only gfx110X, gfx1150, gfx1151, gfx120X. The
RX 6800 XT is gfx1030. So Vulkan is not the result of a comparison; it is the only GPU path.

Two measured traps:
- `-dtw` is accepted without error but every `t_dtw = -1` while flash attention is on. It has to
  be paired with `-nfa`. Measured: 0 of 44 tokens anchored with flash attention, 30 of 38 without.
- The per-token ranges from `-ojf` are wrong: the first token is always pinned to the start of the
  segment. Speech onset measured from RMS energy at 0.84 seconds, while the offsets reported 0.0.

## ASR on native Linux (Fedora 44, 2026-11-11)

Machine: i5-12600K (6 P-cores, 4 E-cores, 16 threads), RX 6800 XT through Mesa RADV, 62 GB RAM, no
WSL. Backend `linux-vulkan`, whisper.cpp v1.8.4, `ggml-large-v3.bin` f16, `-bs 1`, VAD on,
`-dtw large.v3 -nfa`. The machine was in normal desktop use, load average 6 to 15, so these are
not clean-room numbers.

| Recording | Audio | Unpinned | Pinned to E-cores 12-15 under `nice -n 10` |
|---|---|---|---|
| Meeting clip | 259.4 s | 22.4 s (11.6x) | 23.6 s (11.0x) through `asr.transcribe` |
| Slice of the long recording | 600 s | 40.1 s (15.0x), 31.0 CPU seconds | 54.4 s (11.0x), 47.7 CPU seconds |
| Long recording | 2137.3 s | 164.1 s (13.0x) | 203.7 s (10.5x) through `asr.transcribe` |

- Word timestamps are present and `ggml-large-v3.bin` finishes the long recording. Both fail
  under WSL through Dozen, so those guards apply only when WSL is detected.
- The long unpinned run used 1,597 CPU seconds, about 9.7 cores on average, while the 600 second
  slice used 0.8 core. The cause is not established. It is the reason the default launch pins
  whisper to the efficiency cores: it caps the CPU at 4 cores however the process behaves. The
  pinned long run was not measured for CPU seconds.
- Where the time goes on the slice: VAD 6.7 s on the CPU, encode 4.0 s on the GPU, decode 22.9 s
  for 2,558 tokens at about 9 ms each. Pinning raises VAD to 15.9 s.
- `-t 2` against `-t 8` on the slice: 40.8 s against 40.1 s.
- `ggml-large-v3-turbo-q5_0.bin` on the meeting clip: 7.4 s without DTW, 10.4 s with it.
- Same recording as the earlier `windows-vulkan` large-v3 transcript: 113 sentences in both, word
  level similarity 0.982 (582 words against 595).

## Sentence-to-frame synchronisation proof

Method: take 24 random sentences with a fixed seed, capture a NEW frame exactly at the sentence's
`start` second, compare its 16x16 greyscale fingerprint against the mapped frame. Valid if the
mean difference is below the dedup threshold of 2.0. A negative control compares the same probe
frames against clearly wrong frames and demands rejection.

| Configuration | Valid | Worst difference | Verdict |
|---|---|---|---|
| within-segment gap 15 seconds, no floor, nudge 0.15 | 22 of 24 | 85.8 | FAIL |
| gap 4 seconds + floor 10 seconds, nudge 0.15 | 23 of 24 | 13.5 | FAIL |
| gap 0 (every sentence), nudge 0.15, pick the frame inside the range | 22 of 24 | 52.4 | FAIL |
| gap 0, **nudge 0.0**, mapping tolerance 0.05 | **24 of 24** | **1.496** | **PASS** |

Negative control on the final configuration: 6 of 6 wrong frames rejected, difference 41 to 80.

Three failures this test found, all of them real:
1. The screen changed during silence and nothing captured it, because anchors only come from
   sentences. Closed by the unconditional coverage floor.
2. Two sentences 0.68 seconds apart shared a frame because of the within-segment gap
   optimisation. Closed by giving every sentence its own frame; extraction really is cheap.
3. A frame belonging to a sentence was excluded from that very sentence because it landed 0.003
   seconds after the `start + 0.15` boundary. Root cause: capturing 0.15 seconds after the
   sentence starts and then demanding a match at the start second are two inconsistent things.
   Closed with `ANCHOR_NUDGE = 0`.

## Dedup

| Criterion | Frames kept |
|---|---|
| Single channel, 16x16 mean, threshold 2.0 | 77 |
| + strongest 32x32 cell > 96 | 81 |
| + strongest 32x32 cell > 24 | 105 |
| + at least 3 strong cells >= 45 | 89 |
| + at least 5 strong cells | 84 |
| + at least 8 strong cells | 80 |

The five frames kept only by the second channel were inspected in pairs against their reference
frames. All five were nothing but cursor movement and browser hover URL previews. One inspection
concluded "No meaningful meeting-content difference". The second channel was deleted.

## Grid readability

The same question on three shapes, answered by the calling agent's vision model (claude-opus-5).

| Shape | Read correctly | Failed |
|---|---|---|
| Single frame 1024x576 | full URL, tab title, button labels, participant names, taskbar text | — |
| Grid 3x3, cell 768 | timestamp, application title, large numbers, participant names correct | table contents, URL, tab title |
| Grid 3x3, cell 512 | timestamp, order of changes | page contents; participant names misread |

At cell 512, two participant names came back misread, each wrong by one or two letters — close
enough to look right, wrong enough to be false evidence.

## Speaker clustering

This meeting had two people. Sweep on the same audio:

| Mode | Turns | Clusters | Sentences with no label |
|---|---|---|---|
| auto 0.4 | 349 | 47 | 17 |
| auto 0.5 | 350 | 33 | 19 |
| auto 0.6 | 344 | 25 | 17 |
| auto 0.7 | 335 | 16 | 16 |
| auto 0.8 | 315 | 10 | 14 |
| auto 0.9 | 319 | 5 | 16 |
| fixed 2 | 253 | 2 | 20 |
| fixed 3 | 250 | 3 | 18 |

There is no stable point: the cluster count falls monotonically with the threshold. That means
the voice fingerprints have no natural cluster structure on this audio, and any number out of
auto mode is an artefact of the threshold, not a finding about how many people were there. So the
participant count is better set by the operator, and the summary must not claim a number of
people while running automatically.

## ASR hallucination

On the test file, 2 of 302 sentences were dropped for falling outside the duration. It is also
proven that whisper.cpp invents "Thank you." inside 3 seconds of full silence, which is INSIDE
the duration, where clamping cannot see it. The gate uses the speech map from diarization: 16 of
302 sentences were backed by no turn at all and were marked `speech_backed: false` without being
dropped.

## Other

| Measure | Value |
|---|---|
| Screen-change detection, idle machine | 15.9 seconds, 62 points |
| Screen-change detection, busy machine | 96 to 126 seconds |
| Reading the source file across the Windows filesystem mount | 155 MB/s, not a bottleneck |
| Size of 97 frames @1024px | about 7 MB |
| Diarization models | 35 MB total, not 2 GB |

## ASR quality: completeness, not just speed

The first round of measurement only judged speed, and it missed the more important failure. The
synchronisation proof passed 24 of 24 while most of the speech in one region was never
transcribed at all — because that proof tests the MAPPING, not the COMPLETENESS.

A 300 second clip from second 360, all with `-l id`:

| Configuration | Time | Words | wpm | "hai" artefacts |
|---|---|---|---|---|
| turbo greedy, no VAD | 6.1 s | 146 | 29 | 0 |
| turbo beam 5, no VAD | 9.4 s | 218 | 43 | 0 |
| large-v3 greedy, no VAD | 8.6 s | 435 | 87 | 12 |
| large-v3 beam 5, no VAD | 34.3 s | 609 | 121 | 6 |
| large-v3 beam 5 + VAD | 18.5 s | 521 | 104 | 0 |
| turbo beam 5 + VAD | 25.3 s | 521 | 104 | 0 |
| large-v3 greedy + VAD | 12.6 s | 520 | 104 | 0 |
| turbo greedy + VAD | 12.3 s | 520 | 104 | 0 |

Normal conversational Indonesian runs at 120-160 wpm, so 29 wpm means about three quarters of the
speech was lost. What was lost did not look like damage: the output was clean, artefact-free,
just far shorter.

Two findings that changed the decision:

1. **The turbo collapse is not about model capability.** With VAD on, turbo produced text
   IDENTICAL word for word to large-v3 across the same 520 words (checked with diff: zero
   differences). So 29 wpm was a hallucination wrecking a long decode loop, not a model that was
   not good enough. The 1.1 GB model bought nothing on this audio; VAD bought it.
2. **Beam search bought nothing once VAD was on** but cost twice the time (18.5 seconds against
   12.3 seconds for the same result).

Chosen configuration: turbo, greedy, Silero VAD v6.2.0 (868 KB, already present in the
whisper.cpp runtime and previously unused).

Result on the full 854 second file after VAD:

| Measure | Without VAD | With VAD |
|---|---|---|
| Sentences | 302 | 73 |
| Words | 1,429 | 1,353 |
| Word timestamps | present | present, 1,353 of 1,353 |
| Speech coverage | not measured | 849 of 854 seconds (99 percent) |
| Processing time | 26.5 s | 16.0 s (57.7x realtime) |
| Sentences starting with "Hai" | 12 | 0 |

Sentences became fewer and longer (median 11.1 seconds, longest 39.8 seconds) because VAD merges
speech. That does NOT reduce the precision of the frame anchors, because the 10 second coverage
floor still supplies a frame every 10 seconds regardless of sentence length. The synchronisation
proof still passes 24 of 24, with a worst difference of 1.621.

Word density per 100 second block after VAD: 54, 81, 96, 118, 113, 84, 109, 106, 46 wpm. No dead
region. Before VAD, the 360-660 second region produced only 29 wpm while the whole-file average
was 100 wpm — the average was hiding a region that was almost entirely lost.

## Rejected ASR alternatives, with the reasons

| Candidate | Why it fell out |
|---|---|
| Qwen3-ASR 0.6B/1.7B through transcribe.cpp | Its runtime documentation states that timestamps are NOT supported. Our whole architecture anchors frames to seconds, so this is an absolute disqualification |
| Dolphin | Looks superior in general, but for Indonesian it loses to Whisper large-v3: FLEURS 11.7 against 6.5, and CommonVoice17 8.7 against 7.8 |
| Whisper Indonesian fine-tune | Nothing available in ready-made GGML form, so it would need converting. Not yet tested |
| Any API service | Meeting audio must not leave the machine |

The last two were later tested and rejected on measurements; see the two sections below. What
genuinely remains untested: `cahya/whisper-large-id` (WER 6.25 on Common Voice 11 id, large-v1
base, needs `-dtw large.v1`), and Whisper large-v3 f16 without quantisation, to separate the
quantisation loss from the distillation loss.

## VAD tuning: tested, rejected

The VAD defaults were kept because tuning gave no improvement that holds. A sweep on one window
looked promising, then fell apart when tested on other windows.

Single-window sweep (360s, 300 second clip, turbo greedy):

| Parameter | Words | wpm |
|---|---|---|
| default | 481 | 96 |
| `--vad-min-silence-duration-ms 200` | 568 | 113 |
| `--vad-min-silence-duration-ms 400` | 153 | 30 |
| `--vad-min-silence-duration-ms 800` | 466 | 93 |
| `--vad-min-silence-duration-ms 1500` | 260 | 52 |
| `--vad-threshold 0.20` | 340 | 68 |
| `--vad-threshold 0.35` | 481 | 96 |
| `--vad-threshold 0.65` | 343 | 68 |
| `--vad-speech-pad-ms 600` | 482 | 96 |
| `-sns` (suppress non-speech tokens) | 481 | 96 |

The result is NOT monotonic: 200 ms gives 568 words, 400 ms only 153, 800 ms back to 466. That is
the signature of a long decode that is fragile against segmentation boundaries, not a clean
parameter effect. `-sns` had no effect at all.

Cross-window validation, two runs per configuration (identical results, so the decode is
deterministic):

| Window | Default | silence 200 ms |
|---|---|---|
| 60s | 423 | 275 |
| 360s | 481 | 568 |
| 660s | 215 | 253 |
| **total** | **1,119** | **1,096** |

That 568 is specific to one window. Across three windows the default is slightly better. Tuning
rejected.

## Indonesian fine-tune: tested, rejected

`cahya/whisper-medium-id` has a WER of 3.83 on Common Voice 11 id versus 12.x for the original
whisper-medium — a large and real drop. A GGML conversion already exists
(`rafdiraf/whisper-medium-id-ggml`, Q5_0, 515 MB), so there was no need to install torch.

Tested side by side with turbo, both with VAD:

| Window | turbo | medium-id |
|---|---|---|
| 60s | 423 words | 162 words |
| 360s | 481 words | 371 words |
| 660s | 215 words | 162 words |
| **total** | **1,119** | **695** |

The fine-tune caught 62 percent of what turbo caught. And its text is worse, not merely shorter.
On the same audio, wherever turbo transcribed an English technical term correctly, the fine-tune
produced an Indonesian phonetic spelling of it instead. Two of the term pairs the two models
produced:

| turbo | medium-id |
|---|---|
| sales order | seles order |
| inventory | inventorin |

Those are the mangled term pairs, not a full verbatim passage.

That model was trained on monolingual Indonesian, so it forces English technical terms into
Indonesian phonetics. This meeting contains 71 occurrences of English terms, so that weakness
disqualifies it. This is also exactly the pattern the research warns about: a WER of 3.83 was
measured on read speech, one speaker, clean, while a meeting recording is an entirely different
regime.

## A correction to our reading of the flags

`-nfa` is `--no-flash-attn`, NOT no-fallback. The no-fallback flag is `-nf`. So temperature
fallback (`temperature_inc = 0.2`), whisper.cpp's main anti-hallucination mechanism, is still
active in our configuration and needs no change.

Operational note: adding `-dtw` makes whisper-cli stop writing text to stdout. Our pipeline is
unaffected because it reads the JSON output, but any manual comparison that uses stdout has to be
run without `-dtw`.
