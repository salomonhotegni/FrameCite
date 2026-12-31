# Architecture and tradeoffs

FastAPI accepts uploads and links, writes job input under an opaque video ID, and queues
one ingestion worker. SQLite records transitions: queued → downloading (links only) →
transcribing → captioning → indexing → ready, or failed. Startup requeues unfinished jobs;
retry reuses completed transcript and segment captions. Qdrant upserts use stable IDs.
Windows are captioned concurrently (four by default). A failure or cancellation stops new paid
calls, and finished windows are kept. Speech-only videos store empty descriptions, which
can be filled in later without repeating transcription.

PyAV probes supported local containers and extracts frames by actual presentation time.
Frame timestamps are normalized against the video stream start. FFmpeg creates cached
browser-compatible MP4 clips from validated intervals. File paths come from application
metadata rather than tool-supplied paths. The original media remains unchanged.

Each segment has a stable ID, video ID, start/end, transcript, generated visual description
and observed frame times. Separate Qdrant collections hold transcript-only and multimodal
embeddings. BGE-small uses a pinned revision and defaults to CPU. BM25 is computed over the selected
video subset. Reciprocal-rank fusion combines the top twenty from each retriever and
returns twelve distinct segments. BM25 ignores common English words and plural endings. Gold answers
and evaluation labels never enter this path.

The default mode does not depend on search for speech. The answer model (`FRAMECITE_ANSWER_MODEL`)
receives every transcript section of the chosen videos and may cite any of them. Search only chooses the
twelve sections whose visual descriptions are added. If the transcripts exceed
`FRAMECITE_FULL_TRANSCRIPT_CHARS` (400,000 characters, about five hours of speech), or no answer model is
set, the model receives the twelve sections alone. With full transcripts, the prompt also asks for a
complete answer (`COMPLETE` in `agent.py`), which made no clear difference with search. The
trace records which happened (`answer_model`). The measurements behind this are in
[validation](VALIDATION.md#full-transcripts-2026-12-31); selections longer than 2.6 hours have not been
measured.

Local inference uses independent PyTorch/CTranslate2 device resolution through
`hardware.py`. CPU, explicit CUDA, and automatic CUDA with a bounded CPU fallback are
supported for embeddings and transcription. Precision and device settings enter the
configuration fingerprint, and resolved execution plans enter traces. See [GPU setup](GPU.md).
Hosted vision/generation and the existing CPU video codec path are unaffected.

The LangGraph reasoning node calls provider tools, validates their arguments and executes
them sequentially. Inspection exposes neighboring segment IDs and actual evidence.
The final answer schema is also a provider tool. Pydantic checks it; application validation
checks provenance and source bounds. A single repair is allowed. Inference errors do not
masquerade as abstentions. The two quick modes use one retrieval pass and final-answer generation
(plus a repair only if the output is invalid).

The public API uses a 120-second timeout. The synchronous worker also checks its absolute
deadline before/after tools and before each model request. An in-flight CPU operation can
finish after HTTP timeout, but it cannot start a subsequent paid generation after its
deadline. SDK retries are disabled. Ingestion and query inference share an atomic SQLite
budget ledger; ambiguous provider failures keep their reservations.

Traces contain tools, evidence IDs, times, model configuration and usage. Request bodies
sent to the provider (base64 frames) are not logged. Trace answer text and search queries
may contain user content, so traces are local artifacts, not public telemetry.

The workspace in `src/framecite/web` is plain HTML, CSS and JavaScript modules with no build
step, served under a restrictive content security policy. Nothing loads from other sites: the two
open-licensed font families and the icons are bundled. `app.js` starts the page; `library.js`,
`player.js`, `details.js` and `ask.js` each own one area and share `state.js`.
`glow.js` lights the page from the poster and the playing frame; it changes only hue and a blurred
backdrop, so text contrast stays within a tested range. Posters and filmstrips are made on first
request and kept beside the video. All titles,
transcripts and model output are inserted as text, never markup. The browser revalidates these files
on every load, so an upgrade never mixes old and new modules. Frames are replaced in one step
because a page can be loading one while another question inspects the same section. The Gradio interface is mounted
at `/classic`. `/ask/stream` relays trace events as progress; when the client disconnects, the
agent stops before its next tool or paid call.

Claims may carry a transcript quote. `transcript.py` matches it word for word inside the cited
interval and attaches the cue time. The text shown always comes from the transcript, not the model:
if at least six consecutive words match, they are widened to their sentence (`quote_corrected` in
the trace), and otherwise the quote is removed (`quote_rejected`). The model must fill in the quote
before it writes each claim, so claims start from the evidence.

Every inspected frame reaches the model with an ID (`F1`, `F2`, …) and its time, printed in a strip
above the picture as well as in the text. For a claim about something seen, the model says what one
frame shows and gives its ID. The application checks the ID, not that description, which is kept only
in the trace (`frame_cited`). A claim with a verified quote needs no frame, so one cited as well is
left out (`frame_unneeded`). IDs the model never received are dropped (`frame_rejected`), and the
frame's own time, not
the start of its section, places the card and the pin. After these checks each claim is labelled
`quote`, `frame` or `segment`, the last meaning that only an interval is cited. The interface marks
those claims and shows no picture for them, because a frame chosen by the application would suggest
support that nobody checked. The two baselines receive no frames, so they cannot cite any.

With `FRAMECITE_REVISE_CLAIMS=true`, the agent asks once for exact evidence, or a narrower claim,
when an accepted answer still has `segment` claims. This costs one more model call. If the revision
fails, the first answer is kept. It is off by default: whether it improves accuracy or only adds
abstentions has not been measured. [The protocol](EVALUATION.md) describes how to test it.

Follow-up questions include up to three earlier turns as context that cannot be cited. Overviews
read text from every window in one bounded call and are labelled as generated, not inspected.

Deliberate limits: one application process, one ingestion worker, no cloud telemetry,
no arbitrary tool execution, no streaming video, no identity tracking, no graph database.
Sampled-frame reasoning is best suited to technical material with relatively stable visuals.

References: [NVIDIA VSS](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization),
[OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling),
[OpenAI vision](https://developers.openai.com/api/docs/guides/images-vision),
[Claude vision](https://platform.claude.com/docs/en/build-with-claude/vision),
[LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api),
[yt-dlp](https://github.com/yt-dlp/yt-dlp),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).
