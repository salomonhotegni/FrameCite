import asyncio
import json
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .agent import Agent
from .config import Settings
from .download import validate_url
from .ingestion import Ingestor
from .library import LibraryAccess, LibraryMiddleware, clear_library
from .limits import BodyLimit
from .media import make_clip
from .provider import make_provider
from .retrieval import Retriever
from .schema import AskRequest, AskResponse, FrameCiteError, LinkRequest
from .storage import Store, Trace


def create_app(settings=None, store=None, retriever=None, provider=None, with_ui=False):
    settings = settings or Settings()
    store = store or Store(settings)
    retriever = retriever or Retriever(settings, store)
    provider = provider or make_provider(settings, store)
    ingestor = Ingestor(settings, store, retriever, provider)
    agent = Agent(settings, store, retriever, provider)
    clip_lock = threading.Lock()
    library_access = LibraryAccess()

    @asynccontextmanager
    async def lifespan(app):
        ingestor.recover()
        yield
        ingestor.executor.shutdown(wait=True, cancel_futures=True)
        if hasattr(retriever, "client"):
            retriever.client.close()

    app = FastAPI(title="FrameCite", version="0.1.0", lifespan=lifespan)
    app.add_middleware(BodyLimit, maximum=settings.max_bytes + 6_000_000)
    app.add_middleware(LibraryMiddleware, access=library_access)
    app.state.ingestor = ingestor
    app.state.store = store
    app.state.library_access = library_access

    @app.exception_handler(FrameCiteError)
    async def error_handler(request, exc):
        return JSONResponse(
            status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}}
        )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "provider_configured": settings.provider_configured(),
            "provider": settings.provider,
            "budget": store.budget(),
            "model": settings.model,
            "configuration_sha256": settings.fingerprint(),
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
        return store.video(video_id)

    @app.post("/videos/link", status_code=202)
    def link(request: LinkRequest):
        validate_url(request.url)
        vid = store.create_video("Linked video", urlsplit(request.url).hostname)
        folder = settings.data_dir / "videos" / vid
        (folder / "input.json").write_text(json.dumps({"url": request.url}), encoding="utf-8")
        ingestor.submit(vid)
        return store.video(vid)

    @app.post("/videos/upload", status_code=202)
    async def upload(file: UploadFile = File(...), subtitles: UploadFile | None = File(None)):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".mp4", ".mov", ".webm"}:
            raise FrameCiteError("unsupported_file", "Upload an MP4, MOV or WebM", 415)
        if subtitles and Path(subtitles.filename or "").suffix.lower() not in {".srt", ".vtt"}:
            raise FrameCiteError("unsupported_subtitles", "Subtitles must be SRT or VTT", 415)
        vid = store.create_video(Path(file.filename).name)
        folder = settings.data_dir / "videos" / vid
        metadata = {"file": "source" + suffix}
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

        def run_agent():
            # Retain protection even if the HTTP request times out before its worker finishes.
            with library_access.use():
                return agent.ask(request, trace)

        try:
            return await asyncio.wait_for(asyncio.to_thread(run_agent), settings.deadline_seconds)
        except TimeoutError:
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

        app = gr.mount_gradio_app(app, build_ui(), path="/", theme=app_theme(), css=CSS)
    return app


def app_factory():
    return create_app(with_ui=True)
