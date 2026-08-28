# The design of vidwatch, and the reasons behind it

The code in `src/vidwatch/` carries no comments — that is a project rule. The reason for every
decision that cannot be read off a function name lives here, together with the numbers under it.

Every number in this document was measured on one real recording: the reference recording,
854 seconds, 1920x1080, a Google Meet screen share of an ERP application (Odoo). Not an estimate.

## Why the pipeline is inverted

The common approach picks frames from image change, then attaches the transcript. For meetings
that order fails on the question that gets asked most: "when he was explaining A, what was on
his screen". A frame picked because the image changed has no relationship at all to the second
the sentence was spoken.

So the transcript decides: every sentence anchors one frame at its `start` second. A second
path, screen-change detection, catches the changes that happen while nobody is speaking.

## Why frame time comes from showinfo, not from the requested time

`-ss` before `-i` is a fast seek that snaps to a keyframe, so the frame you get is almost never
exactly at the requested second. Storing the requested time would make the whole synchronisation
guarantee a lie with no symptom.

`-copyts` preserves the source timestamps, so `showinfo` reports absolute time. Two traps that
have already bitten:

1. `-loglevel error` SILENCES `showinfo`. At that level the read fails quietly and falls back to
   the requested time. The level must be `info`.
2. `showinfo` reports every frame that passes the filter, not only the ones written. On the first
   attempt it reported 2 timestamps for 1 output frame. That is why `select='eq(n,0)'` sits before
   `showinfo`, and why a timestamp count other than one now raises an error instead of guessing.

## Dedup: one channel, and why the second one was rejected

The channel in use: a 16x16 greyscale fingerprint, mean absolute difference against the **last
frame kept**, not against the previous frame. Comparing against the kept frame catches gradual
change that never crosses the threshold between two consecutive frames.

A second channel was once built, because the mean channel is structurally blind to small
subjects: an object the size of 0.4 percent of the frame cannot possibly move 8 percent of the
pixels. Two criteria were tried and measured:

| Criterion | Frames kept |
|---|---|
| Single channel (16x16 mean, threshold 2.0) | 77 |
| + strongest 32x32 cell > 96 | 81 |
| + strongest 32x32 cell > 24 | 105 |
| + at least 3 strong cells (>= 45) | 89 |
| + at least 5 strong cells | 84 |
| + at least 8 strong cells | 80 |

Then the five frames kept ONLY by the second channel were inspected in pairs against their
reference frames. The result: all five were cursor movement and browser hover URL previews. One
inspection concluded flatly "No meaningful meeting-content difference".

So the second channel added 9 to 36 percent more frames for zero meaningful captures, and it was
deleted. If it is ever used for other content — webcam grids, field recordings — it may deserve
to be switched back on, but that decision has to be measured again, not assumed.

## Why dedup must not fail closed

A fingerprint that cannot be read makes `dedup` keep EVERY frame. Losing evidence is worse than
paying for duplicates.

## Why a sentence still has a frame when its frame was thrown away

Dedup throws away redundant images, not the guarantee. A sentence whose frame was dropped maps to
the last frame kept before its second — and that is genuinely the image that was on screen while
the sentence was spoken.

The consequence: the metric "time distance from sentence to frame" is NOT useful as a measure of
correctness. On the test recording that distance reaches 79.8 seconds, and it is correct, because
the screen genuinely did not change for 80 seconds. The right measure is to compare the image at
the sentence's own second against the mapped frame.

## Grid: why it is used, and the limit that was proven

The vision model in use belongs to the calling agent (claude-opus-5, reached through whatever
image-viewing action that agent has) and runs on a subscription, not on a per-token API. So the
scarce resource is the NUMBER OF CALLS, not the token price. A 3x3 grid cuts the number of calls
ninefold.

The grid does NOT save tokens: image cost follows the pixel count, not the image count.

Readability was measured by asking the same question of three shapes:

| Shape | Read correctly | Failed |
|---|---|---|
| Single frame 1024x576 | full URL, tab title, button labels, participant names, small taskbar text | — |
| Grid 3x3, cell 768 (2304x1296) | timestamp, application title, large numbers, participant names correct | table contents, URL, tab title |
| Grid 3x3, cell 512 (1536x864) | timestamp, order of changes | page contents; participant names MISREAD |

At cell 512, two participant names came back misread, each wrong by one or two letters: close
enough to look right, wrong enough to be false evidence. That is why cell 768 is the one in use,
and that is why there is a hard rule: a claim from a grid may only concern layout, order, and
change. Quoted text is admissible only from a single frame. The rule is enforced by a CHECK in
the database, not by good intentions.

## ASR: why whisper.cpp, and two expensive traps

`faster-whisper` only supports CUDA, and the GPU in this machine is an AMD RX 6800 XT. ROCm is
not an option either: the official whisper.cpp-rocm build ships only gfx110X, gfx1150, gfx1151
and gfx120X — all RDNA3 or RDNA4. The RX 6800 XT is gfx1030, RDNA2. So Vulkan is not the winner
of a speed comparison; it is the only GPU path that exists.

Measured on 854 seconds of audio:

| Path | Speed | Word timestamps |
|---|---|---|
| Windows Vulkan through WSL interop | 32.19x realtime (26.5 seconds) | yes |
| Vulkan inside WSL through Dozen | 20.68x realtime | no |
| CPU, 16 threads | 0.23x realtime | — |

CPU means about 62 minutes for 14 minutes of audio. The CPU benchmark was stopped after 20
minutes because it was contaminating every other measurement on this machine.

Two measured traps:

1. `-dtw large.v3.turbo` is ACCEPTED without error but produces `t_dtw = -1` for every token
   while flash attention is on, which is the default. It has to be paired with `-nfa`. Measured:
   0 of 44 tokens anchored with flash attention, 30 of 38 without.
2. The per-token ranges from `-ojf` are WRONG: the first token is always pinned to the start of
   the segment. Speech onset measured from RMS energy at 0.84 seconds, while the offsets reported
   the first token starting at 0.0 — inside silence. Word times must be built from `t_dtw`.

Inside WSL, turning flash attention off makes the encode 29x slower, so that path runs without
DTW and returns `words=[]` with `word_timestamps=false`. That is honest degradation, not an
invented timestamp.

## Whisper hallucination, and the gate we already have

Whisper invents sentences over silence. Clamping to the duration catches the ones that land
OUTSIDE the duration — on the test file there were 2 such segments out of 302 sentences. But it
is also proven that whisper invents "Thank you." inside 3 seconds of full silence, which is
INSIDE the duration, where clamping cannot see it. A meeting recording is mostly silence, so this
is the normal case, not the edge case.

The gate exists already, with no new model: diarization produces a speech map. A sentence that
overlaps no turn at all is marked `speech_backed: false` and the count is reported. Those
sentences are not dropped, because diarization can also miss very short speech, and throwing away
meeting content is worse than keeping one doubtful sentence.

## Why the speaker label is picked from the largest overlap

Picking by the midpoint of the sentence is wrong for a sentence that crosses a speaker change.
The largest overlap gives that sentence to the person who actually said most of it.

## Why ffmpeg is chosen by capability, not by PATH order

This machine has two ffmpeg builds with different filter sets: the one from brew does NOT have
`drawtext`, so grid building failed with "No such filter". Choosing the binary by the filters
actually needed turns that failure into a startup error instead of a surprise in the middle of
the pipeline.

## The sentence-to-frame mapping rule, and why it has that shape

Every sentence anchors a capture exactly at its `start` second — `ANCHOR_NUDGE = 0`. A nudge of
0.15 seconds was used for a while, meant to avoid the boundary, and it became the bug instead:
capturing 0.15 seconds AFTER the sentence starts and then demanding the frame match the state of
the screen AT the start second are two inconsistent claims. The synchronisation proof caught it,
and the worst difference fell from 52.4 to 1.496 once the nudge was zeroed.

The mapping uses `bisect_right(times, start + 0.05) - 1`: the most recent frame at or before the
sentence's second, with a tolerance of 0.05 seconds. That tolerance has to exist because
extraction always lands on the next available frame, so the frame captured FOR a sentence can
land a few milliseconds after the sentence's second. Without the tolerance, a frame belonging to
a sentence is excluded from that very sentence — measured excluded over a difference of 0.003
seconds.

A rule of "pick the earliest frame INSIDE the sentence range" was tried. It got worse: 22 of 24
valid with a worst difference of 52.4, because a frame inside the range can fall after the screen
changed in the middle of the sentence.

## Why every sentence gets its own capture

There was an optimisation that skipped anchors close together inside one visual segment. It was
removed: two sentences 0.68 seconds apart shared a frame, and the screen changed between them.
Extracting 449 candidates costs only about 150 seconds for a 14 minute recording, while dedup
still squeezes the result down to 97 frames. So the optimisation was saving something cheap at
the price of something expensive.

## Why there is an unconditional coverage floor

Anchors come from sentences, so during silence there are no anchors at all and the only source of
frames is screen-change detection. The synchronisation proof found the case: the screen changed
during silence, the nearest frame was 35.9 seconds old, difference 85.8. That is why there is a
capture every 10 seconds whether or not anybody is speaking.

## Numbers

Every measured number is in `MEASUREMENTS.md`, including the sweeps behind each threshold and the
history of four synchronisation-proof configurations up to the one that passed.
