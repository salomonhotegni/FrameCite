import asyncio
import json
import shutil
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, overview, transcript
from .agent import Agent
from .config import Settings
from .download import validate_url
from .evaluation import code_digests
from .ingestion import Ingestor
from .library import LibraryAccess, LibraryMiddleware, clear_library
from .limits import BodyLimit, SameOriginWrites
from .media import filmstrip, make_clip, poster
from .provider import make_provider
from .retrieval import Retriever
from .schema import AskRequest, AskResponse, FrameCiteError, LinkRequest, MomentRequest
from .storage import Store, Trace

WEB = Path(__file__).parent / "web"
# Everything the interface loads is local; inline scripts and foreign origins are refused.
PAGE_POLICY = (
    "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)


class Assets(StaticFiles):
    """Revalidate on every load so an upgrade never mixes old and new modules."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def progress_event(event, values, store):
    """Translate internal trace events into the public progress stream."""
    if event == "thinking":
        return {"stage": "writing" if values["final"] else "thinking"}
    if event == "answer_model" and values["full_transcripts"]:
        return {"stage": "reading"}
    if event == "search":
        return {
            "stage": "searched",
            "query": values["query"],
            "found": len(values["segment_ids"]),
        }
    if event == "inspect":
        segment = store.segment(values["segment_id"])
        return {
            "stage": "inspected",
            "segment_id": segment.id,
            "video_id": segment.video_id,
            "title": store.video(segment.video_id)["title"],
            "start": segment.start,
            "end": segment.end,
            "frames": len(values["frame_times"]),
        }
    if event == "output_rejected":
        return {"stage": "repairing"}
    if event == "revision_requested":
        return {"stage": "revising"}
    return None


def create_app(settings=None, store=None, retriever=None, provider=None, with_ui=False):
    settings = settings or Settings()
    store = store or Store(settings)
    retriever = retriever or Retriever(settings, store)
    provider = provider or make_provider(settings, store)
    ingestor = Ingestor(settings, store, retriever, provider)
    agent = Agent(settings, store, retriever, provider)
    clip_lock = threading.Lock()
    library_access = LibraryAccess()
    code = code_digests()  # As started: later edits to the files do not change this process.

    @asynccontextmanager
    async def lifespan(app):
        ingestor.recover()
        yield
        ingestor.executor.shutdown(wait=True, cancel_futures=True)
        if hasattr(retriever, "client"):
            retriever.client.close()

    app = FastAPI(title="FrameCite", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimit, maximum=settings.max_bytes + 6_000_000)
    app.add_middleware(LibraryMiddleware, access=library_access)
    app.add_middleware(SameOriginWrites)
    app.state.ingestor = ingestor
    app.state.store = store
    app.state.library_access = library_access

    @app.exception_handler(FrameCiteError)
    async def error_handler(request, exc):
        return JSONResponse(
            status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}}
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request, exc):
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"][1:])
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": f"{field}: {first['msg']}" if field else first["msg"],
                }
            },
        )

    def folder_of(video_id):
        store.video(video_id)  # Unknown IDs are rejected before touching the filesystem.
        return settings.data_dir / "videos" / video_id

    def media_of(video_id):
        folder = folder_of(video_id)
        if not (folder / "media.json").is_file():
            raise FrameCiteError("not_ready", "This video has not been downloaded yet", 409)
        manifest = json.loads((folder / "media.json").read_text(encoding="utf-8"))
        return folder / manifest["file"], manifest

    def answer_question(request, trace):
        history, previous = [], request.previous_id
        while previous and len(history) < 3:
            earlier = store.answer(previous)
            history.insert(
                0,
                {
                    "question": earlier["question"],
                    "answer": [c["text"] for c in earlier["body"]["claims"]],
                },
            )
            previous = earlier["previous_id"]
        # Retain protection even if the HTTP request ends before its worker finishes.
        with library_access.use():
            response = agent.ask(request, trace, history)
            if request.save:
                store.save_answer(request, response)
            return response

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": __version__,
            "provider_configured": settings.provider_configured(),
            "provider": settings.provider,
            "budget": store.budget(),
            "model": settings.model,
            "answer_model": settings.answer_model,
            "configuration_sha256": settings.fingerprint(),
            "code_sha256": code,
            "local_inference": {
                "device": settings.device,
                "embedding": retriever.runtime.status(),
                "whisper_device": settings.whisper_device or settings.device,
                "whisper_compute_type": settings.whisper_compute_type,
            },
        }

    @app.get("/videos")
    def videos():
        return store.videos()

    @app.delete("/videos")
    def cleanup(confirm: bool = False):
        if not confirm:
            raise FrameCiteError(
                "confirmation_required", "Confirm deletion of all library videos", 400
            )
        return clear_library(settings, store, retriever, ingestor, library_access)

    @app.get("/videos/{video_id}")
    def video(video_id: str):
        folder = folder_of(video_id)
        source = folder / "input.json"
        metadata = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
        return {**store.video(video_id), "url": metadata.get("url")}

    @app.delete("/videos/{video_id}")
    def delete_video(video_id: str):
        return clear_library(settings, store, retriever, ingestor, library_access, only=video_id)

    @app.post("/videos/{video_id}/cancel", status_code=202)
    def cancel(video_id: str):
        store.video(video_id)
        ingestor.cancel(video_id)
        return store.video(video_id)

    @app.get("/videos/{video_id}/media")
    def original(video_id: str):
        path, _ = media_of(video_id)
        return FileResponse(
            path, media_type="video/webm" if path.suffix == ".webm" else "video/mp4"
        )

    @app.get("/videos/{video_id}/poster")
    def still(video_id: str):
        path, manifest = media_of(video_id)
        with clip_lock:
            dest = poster(path, manifest["duration"], path.parent / "poster.jpg")
        return FileResponse(
            dest, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
        )

    @app.get("/videos/{video_id}/filmstrip")
    def timeline(video_id: str):
        path, manifest = media_of(video_id)
        with clip_lock:
            dest = filmstrip(path, manifest["duration"], path.parent / "filmstrip.jpg")
        return FileResponse(
            dest, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
        )

    @app.get("/videos/{video_id}/segments")
    def segments(video_id: str):
        store.video(video_id)
        return store.segments([video_id])

    @app.get("/videos/{video_id}/transcript")
    def video_transcript(video_id: str, format: Literal["json", "txt", "srt", "vtt"] = "json"):
        cues = transcript.load_cues(folder_of(video_id))
        if format == "json":
            return cues
        return PlainTextResponse(
            transcript.export(cues, format),
            headers={"Content-Disposition": f'attachment; filename="transcript.{format}"'},
        )

    @app.get("/videos/{video_id}/overview")
    def read_overview(video_id: str):
        """The saved overview, or null if none has been generated."""
        store.video(video_id)
        return overview.load(settings, video_id)

    @app.post("/videos/{video_id}/overview")
    def create_overview(video_id: str):
        return overview.generate(
            settings, store, provider, video_id, Trace(settings, kind="overview")
        )

    @app.post("/videos/{video_id}/visuals", status_code=202)
    def add_visuals(video_id: str):
        """Describe the frames of a video that was first processed as transcript only."""
        if store.video(video_id)["state"] != "ready":
            raise FrameCiteError("not_ready", "The video must finish processing first", 409)
        if not settings.provider_configured():
            raise FrameCiteError("provider_unconfigured", "Add a provider API key to .env", 503)
        source = folder_of(video_id) / "input.json"
        metadata = json.loads(source.read_text(encoding="utf-8"))
        source.write_text(json.dumps({**metadata, "visuals": True}), encoding="utf-8")
        store.update_video(video_id, state="queued", progress=0)
        ingestor.submit(video_id)
        return store.video(video_id)

    @app.post("/search")
    def moments(request: MomentRequest):
        """Find moments with local retrieval only. Makes no paid calls."""
        ready = [v for v in store.videos() if v["state"] == "ready"]
        chosen = [v for v in ready if not request.video_ids or v["id"] in request.video_ids]
        titles = {v["id"]: v["title"] for v in chosen}
        if not titles:
            return []
        cues = {vid: transcript.load_cues(folder_of(vid)) for vid in titles}
        results, seen = [], set()
        # Overlapping windows can surface one moment twice, so look slightly further.
        for segment in retriever.search(request.query, list(titles), limit=request.limit * 2):
            cue = transcript.best_cue(
                request.query, cues[segment.video_id], segment.start, segment.end
            )
            start = max(segment.start, cue.start) if cue else segment.start
            if (segment.video_id, start) in seen:
                continue
            seen.add((segment.video_id, start))
            results.append(
                {
                    "video_id": segment.video_id,
                    "title": titles[segment.video_id],
                    "segment_id": segment.id,
                    "start": start,
                    "text": cue.text if cue else segment.text[:240],
                    "visual": segment.visual[:240],
                    "matched_words": cue is not None,
                }
            )
        return results[: request.limit]

    @app.get("/answers")
    def answers(limit: int = Query(default=50, ge=1, le=200)):
        return store.answers(limit)

    @app.get("/answers/{answer_id}")
    def answer(answer_id: str):
        return store.answer(answer_id)

    @app.delete("/answers/{answer_id}")
    def delete_answer(answer_id: str):
        store.answer(answer_id)
        store.delete_answer(answer_id)
        return {"id": answer_id, "deleted": True}

    @app.post("/videos/link", status_code=202)
    def link(request: LinkRequest):
        validate_url(request.url)
        vid = store.create_video("Linked video", urlsplit(request.url).hostname)
        folder = settings.data_dir / "videos" / vid
        (folder / "input.json").write_text(
            json.dumps({"url": request.url, "visuals": request.visuals}), encoding="utf-8"
        )
        ingestor.submit(vid)
        return store.video(vid)

    @app.post("/videos/upload", status_code=202)
    async def upload(
        file: UploadFile = File(...),
        subtitles: UploadFile | None = File(None),
        visuals: bool = Form(True),
    ):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".mp4", ".mov", ".webm"}:
            raise FrameCiteError("unsupported_file", "Upload an MP4, MOV or WebM", 415)
        if subtitles and Path(subtitles.filename or "").suffix.lower() not in {".srt", ".vtt"}:
            raise FrameCiteError("unsupported_subtitles", "Subtitles must be SRT or VTT", 415)
        vid = store.create_video(Path(file.filename).stem)
        folder = settings.data_dir / "videos" / vid
        metadata = {"file": "source" + suffix, "visuals": visuals}
        try:
            for item, dest, limit in [(file, folder / metadata["file"], settings.max_bytes)] + (
                [
                    (
                        subtitles,
                        folder / ("captions" + Path(subtitles.filename).suffix.lower()),
                        5_000_000,
                    )
                ]
                if subtitles
                else []
            ):
                size = 0
                with dest.open("wb") as output:
                    while chunk := await item.read(1024 * 1024):
                        size += len(chunk)
                        if size > limit:
                            raise FrameCiteError("file_too_large", "Upload exceeds size limit", 413)
                        output.write(chunk)
                if item is subtitles:
                    metadata["subtitles"] = dest.name
            (folder / "input.json").write_text(json.dumps(metadata), encoding="utf-8")
        except Exception:
            # Exact application-created directory; never derived from user filename.
            shutil.rmtree(folder)
            store.update_video(vid, state="failed", error="Upload failed")
            raise
        finally:
            await file.close()
            if subtitles:
                await subtitles.close()
        ingestor.submit(vid)
        return store.video(vid)

    @app.post("/videos/{video_id}/retry", status_code=202)
    def retry(video_id: str):
        if store.video(video_id)["state"] != "failed":
            raise FrameCiteError("not_failed", "Only failed jobs may be retried", 409)
        if not (settings.data_dir / "videos" / video_id / "input.json").exists():
            raise FrameCiteError("missing_input", "Upload the video again", 409)
        ingestor.submit(video_id)
        return {"id": video_id, "state": "queued"}

    @app.post("/ask", response_model=AskResponse)
    async def ask(request: AskRequest):
        trace = Trace(settings)

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(answer_question, request, trace), settings.deadline_seconds
            )
        except TimeoutError:
            trace.cancelled = True
            trace.write("deadline")
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "code": "deadline",
                        "message": "Request deadline exceeded",
                        "trace_id": trace.id,
                    }
                },
            )
        except FrameCiteError as exc:
            return JSONResponse(
                status_code=exc.status,
                content={"error": {"code": exc.code, "message": exc.message, "trace_id": trace.id}},
            )

    @app.post("/ask/stream")
    async def ask_stream(request: AskRequest):
        """Server-sent events: `progress` updates, then exactly one `answer` or `error`.

        Closing the connection stops the agent before its next tool or paid call.
        """
        trace = Trace(settings)
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()

        def push(kind, data):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, (kind, data))
            except RuntimeError:
                pass  # The server stopped while this worker was finishing.

        def listen(event, values):
            if update := progress_event(event, values, store):
                push("progress", update)

        def work():
            try:
                push("answer", answer_question(request, trace).model_dump())
            except FrameCiteError as exc:
                push("error", {"code": exc.code, "message": exc.message, "trace_id": trace.id})
            except Exception as exc:
                trace.write("error", error_type=type(exc).__name__)
                message = "Something went wrong while answering. The trace has details"
                push("error", {"code": "internal", "message": message, "trace_id": trace.id})

        trace.listener = listen

        async def events():
            loop.run_in_executor(None, work)
            deadline = time.monotonic() + settings.deadline_seconds
            try:
                while True:
                    try:
                        wait = min(10, max(0.01, deadline - time.monotonic()))
                        kind, data = await asyncio.wait_for(queue.get(), wait)
                    except TimeoutError:
                        if time.monotonic() < deadline:
                            yield ": keep-alive\n\n"
                            continue
                        trace.write("deadline")
                        kind, data = (
                            "error",
                            {
                                "code": "deadline",
                                "message": "Request deadline exceeded",
                                "trace_id": trace.id,
                            },
                        )
                    yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
                    if kind != "progress":
                        return
            finally:
                trace.cancelled = True

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.get("/segments/{segment_id}/clip")
    def clip(segment_id: str):
        segment = store.segment(segment_id)
        folder = settings.data_dir / "videos" / segment.video_id
        manifest = json.loads((folder / "media.json").read_text(encoding="utf-8"))
        with clip_lock:
            dest = make_clip(
                folder / manifest["file"],
                segment.start,
                segment.end,
                folder / (segment.id + ".mp4"),
                settings,
            )
        return FileResponse(dest, media_type="video/mp4")

    @app.get("/segments/{segment_id}/frames/{index}")
    def frame(segment_id: str, index: int):
        segment = store.segment(segment_id)
        if not 0 <= index < 8:
            raise FrameCiteError("not_found", "Frame not found", 404)
        path = (
            settings.data_dir
            / "videos"
            / segment.video_id
            / (segment.id + "-inspect")
            / f"{index}.jpg"
        )
        if not path.is_file():
            raise FrameCiteError("not_found", "Frame has not been inspected", 404)
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/traces/{trace_id}")
    def trace_data(trace_id: str):
        import re

        if not re.fullmatch(r"[a-f0-9]{32}", trace_id):
            raise FrameCiteError("not_found", "Trace not found", 404)
        path = settings.data_dir / "traces" / (trace_id + ".jsonl")
        if not path.is_file():
            raise FrameCiteError("not_found", "Trace not found", 404)
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    if with_ui:
        import gradio as gr

        from .ui import build_ui
        from .ui_theme import CSS, app_theme

        @app.get("/", include_in_schema=False)
        def workspace():
            return FileResponse(
                WEB / "index.html",
                headers={"Content-Security-Policy": PAGE_POLICY, "Cache-Control": "no-cache"},
            )

        app.mount("/assets", Assets(directory=WEB), name="assets")
        app = gr.mount_gradio_app(app, build_ui(), path="/classic", theme=app_theme(), css=CSS)
    return app


def app_factory():
    return create_app(with_ui=True)
