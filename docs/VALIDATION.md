# Validation record

Validated locally on Windows, Python 3.13, 2026-09-10.

| Check | Result |
|---|---|
| Fresh project virtual environment and dependency installation | Passed |
| `pip check` | Passed |
| Ruff lint and formatting | Passed |
| CPU tests | 63 passed, including summary finalization, citation repair, library cleanup and ingestion notifications |
| Actual video decoding and playable evidence clip | Passed in CPU integration tests |
| Direct HTTPS video download through guarded proxy | Passed; MDN CC0 flower sample, 1,128,375 bytes |
| YouTube lecture download through guarded proxy | Passed; MIT lecture 2, 257,321,033 bytes, 3017.53 seconds, English subtitles |
| Pinned BGE-small model download and CPU encoding | Passed; output shape (2, 384) |
| FastAPI + mounted Gradio HTTP smoke checks | Passed |
| OpenAI Responses request serialization and accounting | Passed with real SDK and mocked HTTP transport |
| Hosted OpenAI generation | Passed after key configuration: two ingestion captions and one agent answer with frame inspection |
| Hosted Claude generation | Not run |
| Browser visual / interaction inspection | Not run: browser connection unavailable |
| Docker build, dependency check and Compose startup | Passed locally with Docker Desktop; healthy on port 8010 |
| Linux CPU tests inside the built Docker image | 63 passed; PyTorch 2.14.0+cpu, no CUDA packages |
| Docker front end, API and storage permissions | Passed; HTTP 200, custom theme loaded, non-root user, writable model cache |
| Remote Linux CI execution | Not run locally |
| Human-reviewed held-out quality benchmark | Not run: annotations and hosted generation pending |

The downloaded media and model weights are local runtime artifacts excluded from Git.
The software tests use scripted or mocked model responses and are not evidence of answer
quality, model safety, prompt-injection resistance, or a completed 40-question benchmark.
The initial CPU validation made no paid calls. A subsequent live OpenAI smoke test
ingested a 45-second MIT lecture excerpt, searched and inspected it, and returned a
supported answer with a playable 30-second citation and eight frame endpoints (all HTTP
200). The answer correctly identified arrays and pointer-based/linked data structures
against the supplied lecture transcript. Answer latency was 16.42 seconds over three
model calls. Total estimated ingestion plus answer cost was EUR 0.015290352, including
the configured conversion and safety margin. This is one smoke test, not a benchmark.

The ready excerpt remains in the local demo library. Its timestamps are relative to the
excerpt; 0 seconds corresponds to 05:00 in the original lecture. See the recorded
[live session](LIVE_SESSION.md).

## Summary regression

The question `Summarize the video` originally failed for the user-added YouTube video
`1QNsdr-Qx_I`: the agent requested a fourth inspection after reaching its three-inspection
limit. Exhausted tools are now removed and the final answer is forced after three
inspections. Repair feedback reports exact validation issues and allowed citation IDs.

The live regression returned HTTP 200 with status `partial`, three inspected source
intervals, six model calls including one citation repair, and a 61.26-second latency.
Estimated request cost was EUR 0.066571296. Only part of the 162.93-second video was
inspected, so this result deliberately does not claim full-video coverage. This is a
functional regression check, not a manually scored benchmark or a claim about all summaries.

To reproduce tests within a restricted workspace, create `runtime` and use a new test
directory: `pytest -q --basetemp=runtime/pytest-local`. Pytest removes an existing
`--basetemp` directory on startup; reserve that directory exclusively for test artifacts.

Docker validation used a separate persistent library and no paid inference calls.
Hosted generation in Docker and first-time model downloads were not exercised.

## Optional GPU implementation (2026-09-11)

| Check | Result |
|---|---|
| Windows CPU regression tests | 74 passed |
| GPU Docker image build and `pip check` | Passed; PyTorch 2.11.0+cu128, setuptools 78.1.0 |
| CPU regression tests inside GPU image | 74 passed; one upstream Starlette/AnyIO deprecation warning |
| Device/precision selection and execution limits | Mocked tests cover independent backends, invalid settings, single CPU retry and explicit CUDA errors |
| Real local models on Windows in `auto` mode | BGE returned two 384-dimensional vectors on CPU; Whisper transcribed synthetic speech after a CUDA failure and CPU retry |
| Real local models in GPU image with `auto` | Passed on CPU after CUDA was detected as unavailable; BGE shape (2, 384) and correct synthetic-speech transcription |
| Docker GPU visibility | NVIDIA RTX 500 Ada Generation Laptop GPU, 4094 MiB, visible through `nvidia-smi` |
| Real CUDA model execution | Blocked by host/container driver initialization; not verified |

The CUDA smoke test failed before loading models: `cudaGetDeviceCount` returned
error 500 (`named symbol not found`). Calling `libcuda.so.1`'s `cuInit(0)` in a
separate, unmodified `python:3.13-slim` GPU container also returned 500. This isolates
the failure from FrameCite and its PyTorch installation. Tested environment:
Windows NVIDIA driver 596.58, Docker Engine 26.1.1, WSL 2.4.12.0,
kernel 5.15.167.4-1. Successful `nvidia-smi` alone does not verify CUDA computation.

No GPU throughput, GPU memory benchmark, or speedup is claimed. These checks made
no hosted inference calls and used cached model weights plus synthetic speech.
The existing CPU environment and private `.env` were preserved. See
[GPU setup and troubleshooting](GPU.md) before enabling explicit CUDA locally.

## Workspace, v0.2 (2026-12-27)

Checked on Linux, Python 3.13, CPU, with headless Chromium 161 and Firefox 162.

| Check | Result |
|---|---|
| Ruff lint and formatting; CPU tests | Passed; 112 tests |
| `framecite serve` without an API key | Upload, real Whisper transcription and real BGE/BM25 moment search worked in the browser |
| Browser flow with a scripted model | Upload, captions, chapters, streamed answer, citation seeking, follow-up, stop, history, copy, delete |
| Quote verification | An invented quote was removed; a real one opened at its transcript cue |
| Firefox | Asking, evidence cards, citation seeking and icons |
| Two browsers asking about the same section at once | Exposed a frame sent while being rewritten; fixed, with a regression test |
| 40-minute transcript (600 cues) | Followed playback without noticeable work per update |
| Server stopped while the page was open | The page said so |
| Desktop, dark theme and 390 px mobile layouts | Inspected |
| Text contrast over all-black, white and saturated videos | At least 4.6:1 in seven sampled places, light and dark |
| Video format the browser cannot play (ProRes MOV) | Citations played as converted clips |
| Real YouTube and direct HTTPS downloads on an IPv4-only network | Passed after two fixes: FFmpeg path resolution and trying every validated address |
| Intermittent YouTube refusals (HTTP 403) | 12 of 12 real downloads finished; two needed fresh links |
| Wheel contents | Web interface files included |
| Hosted model (GPT-4.1 mini) on a YouTube video | Two questions on transcripts alone: verified quotes on 0 of 9 claims before the quote changes, 6 of 6 after. Three more with frame inspection: 4 of 5 claims, the other being purely visual. Results vary between runs: with frame inspection, the earlier code kept no quotes in two runs and all three in a third. About EUR 0.10 for the five test questions |
| GPU and Docker | Not run for this version |
| Windows | Automated tests only, in CI |

No answer-quality claim is made: apart from that small run, the model responses in these checks were scripted.

## Precise evidence and blind review (2026-12-27)

Checked on Linux, Python 3.13, CPU, with a scripted model. No hosted model was called, so how often
a real model cites the right frame is not known yet.

| Check | Result |
|---|---|
| Ruff lint and formatting; CPU tests | Passed; 131 tests |
| Claim citing two frames of a 30-second section | Cards, pins and playback used each frame's own time in Chromium and Firefox |
| Claim whose quote was invented | Marked as having no exact quote or frame, on its card, its pin, the summary line and in copied text |
| Answers saved before this change | Opened from History |
| Phone layout, light and dark themes | Inspected |
| Evaluation from run to report | Two questions, six scripted answers, scored in the reviewer page with Chromium and Firefox |
| Revision of claims without exact evidence | Automated tests only |

## Development check (2026-12-27)

Five questions about one MIT lecture, answered by all three modes (15 answers) with GPT-4.1 mini and
scored by the author with AI help. Three lectures were searched.

| Mode | Right | Claims supported by the cited section | Mean cost per answer |
|---|---|---|---|
| Speech only | 2 of 5 | 7 of 9 | EUR 0.0011 |
| Speech and descriptions | 4 of 5 | 13 of 14 | EUR 0.0027 |
| Thorough | 3 of 5 | 10 of 11 | EUR 0.0253 |

Speech and descriptions answered 4 of 5 correctly, Thorough 3, at about nine times the cost, so the
cheaper mode became the default. The check guided development. It was not blind or independent, and is
too small to measure accuracy. The [held-out study](#held-out-study-2026-12-30) gave much lower results.

- Speech only missed the labels on the board; the other two read them.
- A transcription error ("get ad and set ad" for `get_at` and `set_at`) became an "add" operation in
  one answer.
- Asking the agent to search again when it reported missing evidence was tried and removed. It ran
  three times, added about EUR 0.09 and improved no answer.

## Cited frames (2026-12-27)

An AI assistant looked at every frame that Thorough cited, for the five questions above and three more
visual ones.

| Cited frames shown to the user | Clearly show the claim | Partly | Do not |
|---|---|---|---|
| Up to three frames for any claim, eight questions | 17 | 9 | 12 |
| One frame, only without a verified quote, same questions | 3 | 2 | 1 |
| The same with IDs printed on the pictures, three questions, two of them twice | 4 | 0 | 1 |

- Most of the drop in wrong frames comes from no longer showing frames beside verified quotes.
- The effect of printing IDs is not established: the last two rows cover different questions.
- The answers in the check above were made before these changes. Right answers in Thorough did not rise
  after them (3 of 5 again).

## Full transcripts (2026-12-31)

A development comparison of versions of the default mode, on the 20 questions of the study below and
six development questions, about 2.6 hours of lectures. [An AI model](EVALUATION.md#automatic-scoring)
scored every answer. **These questions guided the changes, so this is not an independent result.**

| Version | Correct answers (of 26) | Required facts stated (of 50) | Misleading answers | Claims supported | Mean cost per answer |
|---|---|---|---|---|---|
| GPT-4.1 mini, search | 5 | 10 | 10 | 52 of 58 | EUR 0.0039 |
| GPT-4.1 mini, search, told to be complete | 8 | 10 | 6 | 56 of 60 | EUR 0.0042 |
| GPT-6 Luna, search | 5 | 13 | 4 | 67 of 68 | EUR 0.0013 |
| GPT-6 Luna, search, told to be complete | 6 | 14 | 5 | 66 of 70 | EUR 0.0013 |
| GPT-6 Luna, full transcripts | 12 | 28 | 5 | 68 of 69 | EUR 0.0079 |
| The same, repeated | 10 | 22 | 4 | 67 of 68 | EUR 0.0079 |
| GPT-6 Luna, full transcripts and 32 frames | 8 | 22 | 5 | 58 of 63 | EUR 0.0127 |
| **GPT-6 Luna, full transcripts, told to be complete** (current) | 14 | 33 | 4 | 69 of 71 | EUR 0.0079 |

All versions got the twelve best sections from search; the study below used five.

- **Results vary by chance.** Two identical runs stated 28 and 22 facts. Every other version ran once, so
  small differences mean little.
- **Why search fell short:** the 22 answerable questions rely on 48 marked passages, and the twelve
  sections contained 16 of them. Sixty sections would contain 30.
- **Where full transcripts helped:** on questions with a missing passage, facts stated rose from 4 to 21
  of 32 with the same model, in the first run.
- **Being told to be complete** added almost nothing with search. With full transcripts, 10 questions
  gained facts and 1 lost some compared with the repeated run, and 6 and 1 compared with the first.
- **Visual questions are still weak:** 3 of 12 facts in every version with full transcripts. Search found
  the right sections, but the descriptions often leave out colours, arrows and positions. Four frames
  from each of the eight best sections did not help: the answers still left such details out. Some
  required facts also ask for more detail than their question does.

## Held-out study (2026-12-30)

Twenty new questions about three MIT lectures, answered by all three modes with GPT-4.1 mini. The
questions, facts and code were [frozen](EVALUATION.md) before any was asked. One reviewer who has not
worked on FrameCite scored the answers without being told which mode wrote them.

**The default mode, speech and descriptions, answered 5 of 20 correctly (25%, 95% interval 9% to
49%).** It declined all four questions that the lectures do not cover, and got 1 of the other 16 fully
right.

| Measure | Speech only | Speech and descriptions | Thorough | Target |
|---|---|---|---|---|
| Correct, all questions | 4 of 20 | 5 of 20 | 3 of 20 | |
| Correct, answerable questions | 0 of 16 | 1 of 16 | 0 of 16 | 80% |
| Required facts stated | 2 of 43 | 7 of 43 | 6 of 43 | |
| Claims supported by the cited section | 19 of 22 | 31 of 41 | 22 of 27 | 90% |
| Uncovered questions declined | 4 of 4 | 4 of 4 | 4 of 4 | 3 of 4 |
| Mean cost per completed answer | EUR 0.0011 | EUR 0.0020 | EUR 0.0288 | |

An answer is correct only if it states every required fact and nothing in it misleads. Two Thorough
requests got no reply from OpenAI and count as failed. One of its four refusals counts as wrong because it
also gave a misleading running time. The differences between modes are too small to rank them.

What went wrong in the default mode:

- **Search:** for 11 of the 16 answerable questions, none of the first five results covered at least
  half of a passage marked as evidence.
- **Wrong passage:** asked what a hash function uses to choose a table position, it described the
  parameters of one particular hash function and left out the key.
- **Missing details:** answers were often general where the question needed the values or steps shown.
- **Strict scoring explains only a little:** two answers missed one fact and were not misleading.
  Counting both as correct would give 7 of 20.
- **One unclear question:** it asked about "the illustrated sorting example" without saying which. The
  answer described merge sort; the expected facts were about selection sort. It counts as wrong.

Limits: the study is small, covers one course and one model, and had one reviewer, so agreement between
reviewers is unknown. After the answers were recorded, the reviewer page's video player was fixed. The
answers and scoring rules did not change.
