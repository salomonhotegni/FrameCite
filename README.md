# FrameCite

[![CPU checks](https://github.com/salomonhotegni/FrameCite/actions/workflows/ci.yml/badge.svg)](https://github.com/salomonhotegni/FrameCite/actions/workflows/ci.yml)

[![The FrameCite workspace in dark mode: a YouTube video playing above a filmstrip timeline with numbered pins, its transcript below, and an answer whose evidence cards match the pins](assets/framecite_display.png)](assets/framecite_display.png)

*A real answer about a YouTube video, written by GPT-4.1 mini. Video: [What's an algorithm?](https://www.youtube.com/watch?v=6hfOvs8pY1k) by David J. Malan, TED-Ed.*

A video knowledge agent that searches spoken explanations and visual descriptions,
inspects original frames, and returns claims with playable timestamp citations.
Upload MP4/MOV/WebM files or paste a YouTube/direct HTTPS video link.

Learn to rebuild the application in the [step-by-step tutorial](tutorial/README.md), including explanations of every module and a complete source appendix.

Built from the video captioning, chunking and retrieval concepts in NVIDIA's
*Building AI Agents with Multimodal Models* workshop. This is an independent
implementation, not an NVIDIA VSS deployment or an NVIDIA-endorsed product.

## Start locally (Windows / PowerShell)

Requires Python 3.13 and FFmpeg. The development extra includes a portable
FFmpeg fallback; Docker installs FFmpeg. No GPU is required.

Optional NVIDIA GPU acceleration is available for embeddings and speech transcription.
Set `FRAMECITE_DEVICE=auto` for per-backend detection with CPU fallback, or `cuda` to
require GPU execution. CPU remains the default. See the [GPU setup guide](docs/GPU.md)
for precision settings, independent component overrides, diagnostics, and GPU Docker startup.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install --no-deps -e .
Copy-Item .env.example .env
# Set OPENAI_API_KEY in .env, keeping the key out of Git.
.venv\Scripts\framecite doctor
.venv\Scripts\framecite serve
```

Open **http://127.0.0.1:8000**. API documentation: **/docs**.
The first ingestion downloads BGE-small and, when needed, the small.en speech model.
Supplied English SRT/VTT subtitles avoid speech-model download and transcription time.

### Using the workspace

1. **Add a video.** Choose or drop a file, or paste a link. You can cancel processing at any
   time; **Retry** continues from the work already completed.
2. **Find a moment.** Search every ready video from the top bar (press `/`). Search runs
   locally, needs no API key and costs nothing.
3. **Ask.** Questions are about the open video unless you choose others under **About**. You see
   each search and the frames it looked at as it happens, and can stop at any point. Every claim
   comes with its evidence: the exact words that were said, or the frame that shows it. Click it to
   play that moment. Cards are numbered to match the pins on the player's filmstrip, and quoted
   words are highlighted in the transcript. A dashed card means that the claim has neither: only a
   section of the video is cited, so check that one yourself.
   Questions use **Quick: speech and descriptions** unless you choose another way to answer beside
   **Ask**. **Thorough** looks at the original frames and can cite them, but takes longer and costs
   more. Choose it when the answer depends on what the picture shows.
   Follow-up questions keep the context, and conversations are saved under **History**.
4. **Get chapters.** **Create chapters** writes a summary that covers the full video, using one
   model call (two if the first needs correcting). Chapters then divide the player's timeline.

Shortcuts include `Space` to play, `N` and `P` to step through cited moments, and `A` to ask.
The keyboard button in the top bar lists them all. The workspace takes its colours from the
video you are watching, and works on phones and in dark mode.

**No API key?** FrameCite still transcribes videos and searches what was said. Add a key later
and choose **Describe what's on screen** to include visuals.

The original Gradio interface remains available at **/classic**, including **Clean up library**,
which deletes every video at once. Deleting videos also deletes saved answers that used them. It
preserves the spending ledger, traces, API configuration and downloaded models.

## Docker

```sh
cp .env.example .env
# Configure OPENAI_API_KEY.
docker compose up --build
```

If the local Python app already uses port 8000, run Docker alongside it on port 8010
from PowerShell (keep your existing `.env`):

```powershell
$env:FRAMECITE_PORT = "8010"
docker compose up --build -d
docker compose ps
```

Open `http://127.0.0.1:8010`. Docker uses a separate persistent library; it does not
import the local `runtime` folder. Use `docker compose stop` to stop the container
without removing its data.

One service hosts FastAPI, the web interface, an ingestion worker, SQLite and embedded Qdrant.
Persistent volumes retain videos, downloaded models, indexes, traces and accounting.
Run one application process: embedded Qdrant is intentionally not shared across workers.
The image installs the pinned CPU-only PyTorch build from the official PyTorch index,
avoiding CUDA downloads. The lock file records the tested dependency versions;
Windows-only packages use environment markers. Dependencies are cached separately
from application code, so later source changes rebuild faster.

## What happens to a video?

1. Validate the local upload or download one public HTTPS video.
2. Enforce 500 MB, one hour, supported containers, and maximum 4K input.
3. Read subtitles, or transcribe English audio locally with faster-whisper (CPU int8 by default; optional CUDA).
4. Create 30-second windows with five-second overlap, preserving media timestamps.
5. Describe four sampled frames per window using the selected hosted vision model, four
   windows at a time (`FRAMECITE_CAPTION_WORKERS`). Optional: skip it for speech only.
6. Index transcript and visual descriptions using BGE-small, Qdrant and BM25.
7. By default, the model reads the full transcripts of the chosen videos, with the visual descriptions
   of the twelve sections that best match the question. Beyond about five hours of speech, it gets only
   those twelve sections. In Thorough, the LangGraph agent searches, inspects up to three
   intervals with eight frames each, and submits a typed answer. Citations must name evidence
   actually returned to the model.

Images are sampled frames, not native video input. Fast motion, tiny board writing,
silent transitions and material between samples can be missed. Generated descriptions
aid retrieval; they are not proof. Source citations validate provenance, not semantic truth.
Quotes are checked word for word against the transcript and pinned to the time they were spoken;
an altered quote is replaced by the sentence
that was really said, or removed if too little of it matches. The transcript itself can contain recognition errors.
Cited frames must be among those the model received; that shows where it looked, not that it read
the picture correctly. Only Thorough answers can cite frames.

## Interfaces

| Endpoint | Purpose |
|---|---|
| `POST /videos/upload` | Multipart `file` and optional `subtitles`; returns job/video ID |
| `POST /videos/link` | JSON `{"url":"https://…"}`; returns job/video ID |
| `GET /videos`, `GET /videos/{id}` | Library, progress and error state |
| `DELETE /videos?confirm=true` | Clear library media and indexes; preserves spending history; returns 409 while busy |
| `DELETE /videos/{id}` | Delete one video and the saved answers that used it |
| `POST /videos/{id}/cancel` | Stop processing before the next paid call |
| `POST /videos/{id}/retry` | Resume a failed ingestion using completed captions |
| `POST /videos/{id}/visuals` | Add visual descriptions to a speech-only video |
| `GET /videos/{id}/media`, `/poster`, `/filmstrip`, `/segments` | Seekable original, still image, timeline frames, indexed windows |
| `GET /videos/{id}/transcript?format=` | Transcript as `json`, `txt`, `srt` or `vtt` |
| `GET`, `POST /videos/{id}/overview` | Read or generate the summary and chapters |
| `POST /search` | Find moments with `query` and optional `video_ids`; no paid calls |
| `POST /ask` | `question`, `video_ids`, `variant`, and optional `previous_id` for follow-ups |
| `POST /ask/stream` | The same request as server-sent `progress` events, then `answer` or `error` |
| `GET /answers`, `GET`/`DELETE /answers/{id}` | Saved answers |
| `GET /segments/{id}/clip` | Play a validated evidence interval |
| `GET /segments/{id}/frames/{index}` | View an inspected frame |
| `GET /traces/{id}` | Local execution trace |
| `GET /health` | Provider configuration and remaining application budget |

Variants: `transcript`, `multimodal_rag` (the default), `agent`. The default uses the answer model, the
other two the main model (see [cost](#cost-and-execution-limits)).
Responses include `status`, individual `claims`, `sources`, `limitations`, `trace_id`,
and `usage`. Errors have stable `error.code` and `error.message`; question errors also
include a trace ID. An insufficient answer is a successful response, not a provider error.

CLI ingestion is available when the server is stopped:

```sh
framecite ingest lecture.mp4 --subtitles lecture.vtt
framecite ingest 'https://www.youtube.com/watch?v=VIDEO_ID'
```

## Cost and execution limits

Default provider: OpenAI Responses, pinned `gpt-4.1-mini-2025-04-14`. Answers in the default mode are
written by `gpt-6-luna` instead, which is cheap enough to read full transcripts. In the development
comparison, about 2.6 hours of lectures cost EUR 0.008 per answer. OpenAI offers no dated version to pin.
Set `FRAMECITE_ANSWER_MODEL` and its prices to use another model, or `FRAMECITE_FULL_TRANSCRIPT_CHARS=0`
to always send only the sections that search finds.
Set `OPENAI_API_KEY` and `FRAMECITE_PROVIDER=openai` in `.env`.
To use Claude instead, set `FRAMECITE_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`;
the default model becomes `claude-haiku-4-5-20251001`, and the default mode answers from the sections that
search finds unless you set an answer model. The same applies if you change `FRAMECITE_MODEL`. Leave
model/pricing overrides commented to use the selected provider defaults. Restart after changing `.env`.
The OpenAI adapter sends images in tool outputs, disables stored Responses, and uses
the default processing tier. Application-side validation is shared by both adapters.
No provider SDK retries. During ingestion, a rate-limited caption is retried up to three times.
At most two searches, three inspections, eight model attempts and one repair per answer;
120-second API deadline. Each ingestion caption has its own bounded call and trace.
After three inspections, the agent is required to finish its answer using the evidence
already obtained. Exhausted search tools are removed from subsequent requests. Whole-video
summaries may be partial when the inspected intervals do not cover the full timeline.

The SQLite ledger reserves estimated maximum cost before every generation request,
including ingestion, using provider token counting, output limits, configured USD prices,
EUR conversion and a safety margin. Successful calls reconcile usage. Requests the provider
clearly refused (such as an invalid key or a rate limit) release their reservation; uncertain
failures retain it. Restarting preserves reservations. Do not delete runtime data to
reset spending. This is an application ledger, not a provider-account billing limit;
keep pricing/conversion current and configure a provider-side spending limit as well.
No paid requests run during tests. A complete ingestion requires an API key.
Default USD input/output prices per million tokens are 0.40/1.60 for GPT-4.1 mini,
0.10/0.50 for GPT-6 Luna and 1/5 for Haiku 4.5. These are configurable and should be checked before running.
Cached input is conservatively accounted at the full input rate. See
OpenAI's pages on [GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
and [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)
and [OpenAI pricing](https://developers.openai.com/api/docs/pricing).

## Video links and local-use boundaries

YouTube support uses yt-dlp, selecting HTTPS video up to 720p, with local merging of
separate MP4/M4A tracks when necessary. Availability depends on YouTube, region and
extractor support. Login-required, DRM, live, playlist-only and unavailable videos fail explicitly.
Upload a downloaded MP4 when a supported link cannot be fetched. Other links must be
direct HTTPS media, not arbitrary webpage players.

All downloader connections pass through a local egress proxy. It rejects nonpublic
addresses and non-443 connections, and connects to a validated numeric IP to prevent
DNS rebinding. Redirect destinations are checked on their own connections. HTTP redirects
are rejected. The app has no authentication and is bound to loopback for personal use;
do not expose it publicly as a multiuser service. Browser requests that other websites try to
send to it are refused. URLs and transcripts persist locally.
Ingest only material you are entitled to process.

## Reproducible evaluation

See [evaluation protocol](docs/EVALUATION.md), [corpus manifest](corpus/manifest.json),
and [architecture](docs/ARCHITECTURE.md).

```sh
pytest -q
ruff check src tests
framecite annotate  # Writes a page for checking the candidate questions against the lectures
framecite freeze evaluation/cases.jsonl --output evaluation/freeze.json
framecite evaluate evaluation/cases.jsonl --freeze evaluation/freeze.json --output runtime/eval/run-001
# Score with an AI model (paid, for development):
framecite judge runtime/eval/run-001
# Or reviewers open review.html, which does not say which system answered, and return a CSV. Then:
framecite report runtime/eval/run-001
```

The report compares answer quality, citation support, abstentions, verification time and cost by
question type. The repository includes candidate questions, not fabricated gold annotations. Freezing
requires 20 held-out questions, four of each type, with human-verified facts and timestamps.
The CPU suite exercises real video decoding, indexing and playable clips with scripted
provider responses; those are software checks, not a model benchmark.

### Results

In a first [held-out study](docs/VALIDATION.md#held-out-study-2026-12-30), the default mode answered
5 of 20 questions correctly (95% interval 9% to 49%). The questions were fixed in advance and the
answers were scored blind by one reviewer.

- **Declining:** it recognized all 4 questions that the lectures do not cover.
- **Answering:** it gave a complete, correct answer to 1 of the other 16.
- **Citations:** the cited section supported 31 of its 41 claims.

The main weakness was search, which often missed the right part of the lecture. Since then, the default
mode reads the full transcripts instead, and is told to give complete answers. In a
[development comparison](docs/VALIDATION.md#full-transcripts-2026-12-31) scored by an AI model, answers
stated 33 of 50 required facts, up from 10 with search. That is one run, and results vary: before the
complete-answer instructions, two identical runs gave 28 and 22. Those questions also guided the changes,
so this is not an independent result. Questions about what the picture shows are still weak. A new study
with new questions comes next.

## License and attribution

Original code: MIT. The bundled Schibsted Grotesk and Newsreader fonts are under the
[SIL Open Font License 1.1](src/framecite/web/FONT-LICENSES.txt). Source video licensing is separate. The suggested MIT OCW corpus
uses CC BY-NC-SA 4.0, subject to source-specific notices. Retain attribution and applicable
terms for media, subtitles and derivatives; do not relicense them under MIT.
Workshop files, original datasets, private keys and runtime media are not included.
“FrameCite” is a working project name; trademark/name clearance has not been performed.
