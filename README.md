# FrameCite

[![CPU checks](https://github.com/salomonhotegni/FrameCite/actions/workflows/ci.yml/badge.svg)](https://github.com/salomonhotegni/FrameCite/actions/workflows/ci.yml)

[![demo](assets/framecite_display.png)](assets/framecite_display.png)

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
Select a video and optional subtitles, then click **Upload video**, or paste a link and click **Add video link**. Pop-up notifications guide each next step. Click **Refresh library** to see processing progress; the open app also checks every five seconds. When processing finishes, a notification directs you to **Ask**: select your ready video, enter a question, and click **Find evidence**. Completion and failure alerts appear once per transition in each browser session; existing ready videos are not announced on page load. Your video selection is preserved during refreshes.
The status table shows failures and supports retry by video ID.
Use **Clean up library** in the Library tab, then **Delete all videos**, to remove all
library media, transcripts, frames, cached clips and search entries. Cancel leaves the
library untouched. Cleanup waits for you to finish active requests and ingestion;
it preserves the spending ledger, traces, API configuration and downloaded model cache.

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

One service hosts FastAPI, Gradio, an ingestion worker, SQLite and embedded Qdrant.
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
5. Describe four sampled frames per window using the selected hosted vision model.
6. Index transcript and visual descriptions using BGE-small, Qdrant and BM25.
7. The LangGraph agent searches, inspects up to three intervals with eight frames each,
   and submits a typed answer. Citations must name evidence actually returned to it.

Images are sampled frames, not native video input. Fast motion, tiny board writing,
silent transitions and material between samples can be missed. Generated descriptions
aid retrieval; they are not proof. Source citations validate provenance, not semantic truth.

## Interfaces

| Endpoint | Purpose |
|---|---|
| `POST /videos/upload` | Multipart `file` and optional `subtitles`; returns job/video ID |
| `POST /videos/link` | JSON `{"url":"https://…"}`; returns job/video ID |
| `GET /videos`, `GET /videos/{id}` | Library, progress and error state |
| `DELETE /videos?confirm=true` | Clear library media and indexes; preserves spending history; returns 409 while busy |
| `POST /videos/{id}/retry` | Resume a failed ingestion using completed captions |
| `POST /ask` | `question`, `video_ids`, and `variant` |
| `GET /segments/{id}/clip` | Play a validated evidence interval |
| `GET /segments/{id}/frames/{index}` | View an inspected frame |
| `GET /traces/{id}` | Local execution trace |
| `GET /health` | Provider configuration and remaining application budget |

Variants: `transcript`, `multimodal_rag`, `agent`. Each uses the same generation model.
Responses include `status`, individual `claims`, `sources`, `limitations`, `trace_id`,
and `usage`. Errors have stable `error.code` and `error.message`; question errors also
include a trace ID. An insufficient answer is a successful response, not a provider error.

CLI ingestion is available when the server is stopped:

```sh
framecite ingest lecture.mp4 --subtitles lecture.vtt
framecite ingest 'https://www.youtube.com/watch?v=VIDEO_ID'
```

## Cost and execution limits

Default provider: OpenAI Responses, pinned `gpt-4.1-mini-2025-04-14`.
Set `OPENAI_API_KEY` and `FRAMECITE_PROVIDER=openai` in `.env`.
To use Claude instead, set `FRAMECITE_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`;
the default model becomes `claude-haiku-4-5-20251001`. Leave model/pricing overrides
commented to use the selected provider defaults. Restart after changing `.env`.
The OpenAI adapter sends images in tool outputs, disables stored Responses, and uses
the default processing tier. Application-side validation is shared by both adapters.
No provider SDK retries.
At most two searches, three inspections, eight model attempts and one repair per answer;
120-second API deadline. Each ingestion caption has its own bounded call and trace.
After three inspections, the agent is required to finish its answer using the evidence
already obtained. Exhausted search tools are removed from subsequent requests. Whole-video
summaries may be partial when the inspected intervals do not cover the full timeline.

The SQLite ledger reserves estimated maximum cost before every generation request,
including ingestion, using provider token counting, output limits, configured USD prices,
EUR conversion and a safety margin. Successful calls reconcile usage. Uncertain failures
retain the reservation. Restarting preserves reservations. Do not delete runtime data to
reset spending. This is an application ledger, not a provider-account billing limit;
keep pricing/conversion current and configure a provider-side spending limit as well.
No paid requests run during tests. A complete ingestion requires an API key.
Default USD input/output prices per million tokens are 0.40/1.60 for GPT-4.1 mini
and 1/5 for Haiku 4.5. These are configurable and should be checked before running.
Cached input is conservatively accounted at the full input rate. See
[OpenAI model capabilities](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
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
do not expose it publicly as a multiuser service. URLs and transcripts persist locally.
Ingest only material you are entitled to process.

## Reproducible evaluation

See [evaluation protocol](docs/EVALUATION.md), [corpus manifest](corpus/manifest.json),
and [architecture](docs/ARCHITECTURE.md).

```sh
pytest -q
ruff check src tests
framecite freeze evaluation/cases.jsonl --output evaluation/freeze.json
framecite evaluate evaluation/cases.jsonl --freeze evaluation/freeze.json --output runtime/eval/run-001
# Fill the resulting review.csv using the rubric, then:
framecite report runtime/eval/run-001
```

The repository includes candidate questions, not fabricated gold annotations. Freezing
requires 20 development and 40 held-out cases with human-verified facts and timestamps.
No answer-quality score is claimed until that review and the paid evaluation run occur.
The CPU suite exercises real video decoding, indexing and playable clips with scripted
provider responses; those are software checks, not a model benchmark.

## License and attribution

Original code: MIT. Source video licensing is separate. The suggested MIT OCW corpus
uses CC BY-NC-SA 4.0, subject to source-specific notices. Retain attribution and applicable
terms for media, subtitles and derivatives; do not relicense them under MIT.
Workshop files, original datasets, private keys and runtime media are not included.
“FrameCite” is a working project name; trademark/name clearance has not been performed.
