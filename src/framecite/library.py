import re
import shutil
import threading
from contextlib import contextmanager

from starlette.responses import JSONResponse

from .schema import FrameCiteError


class LibraryAccess:
    def __init__(self):
        self.lock = threading.Condition()
        self.users = 0
        self.cleaning = False

    @contextmanager
    def use(self):
        with self.lock:
            if self.cleaning:
                raise FrameCiteError("library_busy", "Library cleanup is in progress", 409)
            self.users += 1
        try:
            yield
        finally:
            with self.lock:
                self.users -= 1
                self.lock.notify_all()

    @contextmanager
    def exclusive(self, patience=1.5):
        """Block new requests, then let brief ones (polling, thumbnails) finish."""
        busy = FrameCiteError(
            "library_busy", "Wait for active video requests to finish, then try again", 409
        )
        with self.lock:
            if self.cleaning:
                raise busy
            self.cleaning = True
            if not self.lock.wait_for(lambda: not self.users, timeout=patience):
                self.cleaning = False
                raise busy
        try:
            yield
        finally:
            with self.lock:
                self.cleaning = False


class LibraryMiddleware:
    def __init__(self, app, access):
        self.app, self.access = app, access

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "").rstrip("/")
        protected = path in {"/ask", "/ask/stream", "/search", "/videos"} or path.startswith(
            ("/videos/", "/segments/")
        )
        # Deletions take exclusive access themselves.
        cleanup = scope.get("method") == "DELETE"
        if scope["type"] != "http" or not protected or cleanup:
            return await self.app(scope, receive, send)
        try:
            with self.access.use():
                await self.app(scope, receive, send)
        except FrameCiteError as exc:
            await JSONResponse(
                {"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status
            )(scope, receive, send)


def clear_library(settings, store, retriever, ingestor, access, only=None):
    """Delete every video, or just the one named by `only`."""
    with access.exclusive(), ingestor.lock:
        videos = store.videos() if only is None else [store.video(only)]
        pending = ingestor.pending if only is None else ingestor.pending & {only}
        if pending or any(v["state"] not in {"ready", "failed", "deleting"} for v in videos):
            raise FrameCiteError(
                "library_busy", "Cancel or wait for video processing, then try again", 409
            )
        configured_root = settings.data_dir / "videos"
        if configured_root.is_symlink() or configured_root.is_junction():
            raise FrameCiteError("unsafe_path", "Video storage must not be a linked directory", 409)
        root = configured_root.resolve()
        targets = []
        # Validate every target before any destructive operation. Never delete runtime itself.
        for video in videos:
            vid = video["id"]
            target = root / vid
            if (
                not re.fullmatch(r"[a-f0-9]{32}", vid)
                or target.is_symlink()
                or target.is_junction()
                or target.resolve().parent != root
            ):
                raise FrameCiteError("unsafe_path", "Library contains an invalid video path", 409)
            targets.append(target)
        for video in videos:
            store.update_video(video["id"], state="deleting")
        try:
            if only is None:
                retriever.clear()
            else:
                retriever.remove(only)
            for target in targets:
                if target.exists():
                    shutil.rmtree(target)
            if only is None:
                store.clear_videos()
            else:
                store.delete_video(only)
        except (OSError, RuntimeError) as exc:
            raise FrameCiteError(
                "cleanup_failed",
                "Cleanup could not finish. Close video playback and try again",
                409,
            ) from exc
        return {
            "deleted_videos": len(videos),
            "message": "Library cleared. Spending history retained."
            if only is None
            else "Video deleted. Spending history retained.",
        }
