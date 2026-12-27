"""HTTPS downloads through an IP-pinning egress proxy (including redirects)."""

import ipaddress
import select
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .schema import FrameCiteError

ATTEMPTS = 4
RETRY_SECONDS = 2


def public_addresses(host, port=443):
    addresses = {r[4][0] for r in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    if not addresses or any(not ipaddress.ip_address(a).is_global for a in addresses):
        raise ValueError("Destination must resolve exclusively to public IP addresses")
    return sorted(addresses)


def validate_url(url):
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.port not in (None, 443)
            or "\\" in url
        ):
            raise ValueError("Only public HTTPS links on port 443 are supported")
        public_addresses(parsed.hostname)
    except (ValueError, OSError) as exc:
        raise FrameCiteError(
            "invalid_url", "Use a public HTTPS video URL without credentials"
        ) from exc


def connect_any(addresses, port=443, budget=15):
    """Connect to the first reachable validated numeric IP; never resolve the host again.

    IPv4 goes first because hosts often publish IPv6 addresses that this network cannot reach.
    """
    deadline = time.monotonic() + budget
    failure = OSError("No address to connect to")
    for address in sorted(addresses, key=lambda a: ":" in a):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            return socket.create_connection((address, port), timeout=min(5, remaining))
        except OSError as exc:
            failure = exc
    raise failure


class EgressProxy(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_CONNECT(self):
        try:
            host, port = self.path.rsplit(":", 1)
            if port != "443":
                raise ValueError("HTTPS only")
            remote = connect_any(public_addresses(host.strip("[]")))
        except (ValueError, OSError):
            self.send_error(403, "Destination rejected")
            return
        with remote:
            self.connection.settimeout(15)
            self.send_response(200, "Connection established")
            self.end_headers()
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                readable, _, _ = select.select([self.connection, remote], [], [], 10)
                for source in readable:
                    try:
                        chunk = source.recv(65536)
                        if not chunk:
                            return
                        (remote if source is self.connection else self.connection).sendall(chunk)
                    except OSError:
                        return


@contextmanager
def guarded_proxy():
    server = ThreadingHTTPServer(("127.0.0.1", 0), EgressProxy)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def download(url, folder, settings, tick=None):
    import httpx
    from yt_dlp.utils import DownloadError

    validate_url(url)
    parsed = urlsplit(url)
    started = time.monotonic()
    downloaded = {}

    def progress(data):
        downloaded[data.get("filename", "direct")] = data.get("downloaded_bytes", 0)
        if sum(downloaded.values()) > settings.max_bytes or time.monotonic() - started > 600:
            raise DownloadError("Download exceeded size or time limit")
        if tick:
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            tick(min(1.0, data.get("downloaded_bytes", 0) / total) if total else None)

    with guarded_proxy() as proxy:
        if parsed.hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
            # Direct media only. Every redirect creates a newly validated proxy connection.
            destination = folder / "source.mp4"
            try:
                with httpx.Client(
                    proxy=proxy, trust_env=False, follow_redirects=True, max_redirects=5, timeout=30
                ) as client:
                    with client.stream("GET", url) as response:
                        response.raise_for_status()
                        total = int(response.headers.get("content-length") or 0)
                        length = 0
                        with destination.open("wb") as f:
                            for chunk in response.iter_bytes(65536):
                                length += len(chunk)
                                progress({"downloaded_bytes": length, "total_bytes": total})
                                f.write(chunk)
            except Exception as exc:
                destination.unlink(missing_ok=True)
                raise FrameCiteError(
                    "download_failed", "Direct video download failed or exceeded limits", 422
                ) from exc
            return destination, None, unquote(Path(parsed.path).stem)[:200] or "Linked video"

        def match(info, *, incomplete=False):
            if info.get("is_live") or (info.get("duration") or 0) > settings.max_duration:
                return "Live videos and videos over one hour are unsupported"
            return None

        options = {
            "proxy": proxy,
            "noplaylist": True,
            "quiet": True,
            "noprogress": True,
            "no_warnings": True,
            "socket_timeout": 20,
            "retries": 1,
            "fragment_retries": 1,
            "format": "best[protocol=https][ext=mp4][height<=720]/bestvideo[protocol=https][ext=mp4][height<=720]+bestaudio[protocol=https][ext=m4a]/best[protocol=https][height<=720]",
            "merge_output_format": "mp4",
            "outtmpl": str(folder / "source.%(ext)s"),
            "max_filesize": settings.max_bytes,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en"],
            "subtitlesformat": "vtt",
            "progress_hooks": [progress],
            "match_filter": match,
            "cachedir": False,
            "enable_file_urls": False,
        }
        from .media import binary

        options["ffmpeg_location"] = binary(settings)
        for attempt in range(ATTEMPTS):
            try:
                return fetch_youtube(url, folder, options)
            except Exception as exc:
                # YouTube intermittently refuses a link it has just issued. Extracting again
                # yields a new one, so only this error is worth retrying.
                if "HTTP Error 403" not in str(exc) or attempt == ATTEMPTS - 1:
                    raise youtube_error(exc) from exc
            for _ in range(RETRY_SECONDS * 2**attempt):
                if tick:
                    tick()  # Raises if the user cancelled.
                time.sleep(1)
            for partial in folder.glob("source*"):
                partial.unlink()
            downloaded.clear()


def fetch_youtube(url, folder, options):
    from yt_dlp import YoutubeDL

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        if not info or info.get("_type") in {"playlist", "multi_video"}:
            raise ValueError("Expected one video")
        path = folder / ("source." + info["ext"])
        if not path.is_file():
            raise ValueError("No downloadable video")
        return (
            path,
            next(iter(folder.glob("source*.vtt")), None),
            info.get("title", "YouTube video"),
        )


def youtube_error(exc):
    if "HTTP Error 403" in str(exc):
        return FrameCiteError(
            "download_refused",
            f"YouTube refused the download {ATTEMPTS} times. Retry in a few minutes, "
            "or upload the video file",
            502,
        )
    return FrameCiteError(
        "download_failed",
        "YouTube video unavailable, restricted, or lacks a supported downloadable format",
        422,
    )
