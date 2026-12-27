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

## Hosted check of evidence (2026-12-27)

GPT-4.1 mini on three MIT 6.006 lectures. Five development questions had references written by a
person, four of them corrected with AI help before the run; three more visual questions had none. An
AI assistant that knew which system had answered scored the answers and looked at every cited frame.
This finds problems. It is not a blind study and supports no quality claim.

| System, same five questions | Right | Cost of all five |
|---|---|---|
| Speech only | 2 | EUR 0.006 |
| Speech and descriptions | 4 | EUR 0.014 |
| Thorough | 3 | EUR 0.126 |

| Thorough, cited frames shown to the user | Clearly show the claim | Partly | Do not |
|---|---|---|---|
| Up to three frames for any claim, eight questions | 17 | 9 | 12 |
| One frame, only without a verified quote, same questions | 3 | 2 | 1 |
| The same with IDs printed on the pictures, three questions, two of them twice | 4 | 0 | 1 |

- Most of the drop in wrong frames comes from no longer showing frames beside verified quotes.
- The effect of printing IDs is not established: the last two rows cover different questions.
- Right answers in Thorough did not rise after the change (3 of 5 again).
- Asking the agent to search again when it reported missing evidence was tried and removed. It ran
  three times, added about EUR 0.09 and improved no answer.
- The passage on resizing a dynamic array was missed by all three systems.

## Author's scores for the same answers (2026-12-27)

The project's author then scored the first run's 15 answers, five questions with each system, in the
reviewer page. All five questions are about one lecture, and three lectures were searched. The answers
were made before the changes to cited frames.

| System | Right | Claims supported by the cited section | Mean cost per answer |
|---|---|---|---|
| Speech only | 2 of 5 | 7 of 9 | EUR 0.0011 |
| Speech and descriptions | 4 of 5 | 13 of 14 | EUR 0.0027 |
| Thorough | 3 of 5 | 10 of 11 | EUR 0.0253 |

- Thorough was never right where speech and descriptions was wrong. The reverse happened once.
- Speech only missed the labels on the board; the other two read them.
- Two of the claims scored as unsupported, one from speech only and one from Thorough, repeat what the
  lecturer says without explaining it. Their answers are wrong either way.
- A transcription error ("get ad and set ad" for `get_at` and `set_at`) became an "add" operation in
  one answer.

These scores do not independently confirm the ones above. The author's first pass marked every answer
right. An AI assistant then named six answers whose scores did not match their text, and the second
pass changed those six. Checking times are left out: most were under eight seconds, too short to play
the cited clips. There were no questions that the lectures leave unanswered, so wrongly answering
those was not tested. Use these results to find problems, not as a measure of accuracy.
