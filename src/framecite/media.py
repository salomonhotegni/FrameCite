import html
import math
import re
import shutil
import subprocess
import uuid

from .hardware import LocalRuntime
from .schema import Cue, FrameCiteError


def binary(settings):
    # Resolve to a full path: yt-dlp treats a bare name as a location that does not exist.
    if found := shutil.which(settings.ffmpeg):
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise FrameCiteError("ffmpeg_missing", "Install FFmpeg and add it to PATH", 503) from exc


def run_ffmpeg(settings, args, timeout=180):
    try:
        subprocess.run(
            [binary(settings), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args],
            check=True,
            capture_output=True,
            timeout=timeout,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise FrameCiteError("media_error", "Video processing failed or timed out", 422) from exc


def probe(path, settings):
    import av

    if path.stat().st_size > settings.max_bytes:
        raise FrameCiteError("file_too_large", "Video exceeds 500 MB", 413)
    try:
        with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
            if container.format.name not in {"mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"}:
                raise ValueError("Unsupported container")
            if not container.streams.video or container.duration is None:
                raise ValueError("Missing video or duration")
            duration = float(container.duration / av.time_base)
            stream = container.streams.video[0]
            if stream.width * stream.height > 3840 * 2160:
                raise ValueError("Video exceeds 4K")
            if not math.isfinite(duration) or not 0 < duration <= settings.max_duration:
                raise ValueError("Video must be between zero and 3600 seconds")
            return duration
    except (ValueError, av.error.FFmpegError) as exc:
        raise FrameCiteError(
            "invalid_media", "Use an MP4, MOV or WebM under one hour and 4K", 422
        ) from exc


def windows(duration, length=30.0, overlap=5.0):
    if not 0 <= overlap < length or duration <= 0:
        raise ValueError("Invalid window settings")
    start = 0.0
    while start < duration:
        end = min(start + length, duration)
        yield start, end
        if end == duration:
            break
        start += length - overlap


def _save_whole(picture, dest):
    """Replace a frame in one step, as the browser may be loading the previous copy."""
    temp = dest.with_name(f"{dest.stem}-{uuid.uuid4().hex}.tmp")
    try:
        picture.save(temp, format="JPEG", quality=85)
        temp.replace(dest)
    except PermissionError:
        # Windows cannot replace an open file. The open copy shows the same moment.
        if not dest.is_file():
            raise
    finally:
        temp.unlink(missing_ok=True)


def frames(path, start, end, output, count=8):
    """Decode actual presentation timestamps, including variable frame-rate media."""
    import av

    output.mkdir(parents=True, exist_ok=True)
    result = []
    targets = [start + (end - start) * (i + 0.5) / count for i in range(count)]
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        for i, target in enumerate(targets):
            container.seek(int((target + origin) / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                timestamp = float(frame.pts * stream.time_base) - origin
                if timestamp + 0.001 < target:
                    continue
                if timestamp >= end:
                    break
                picture = frame.to_image()
                picture.thumbnail((1280, 720))
                dest = output / f"{len(result)}.jpg"
                _save_whole(picture, dest)
                result.append({"path": str(dest), "time": timestamp})
                break
    if not result:
        raise FrameCiteError("no_frames", "No decodable frames in interval", 422)
    return result


def subtitles(path, duration):
    import webvtt

    captions = (
        webvtt.from_srt(str(path)) if path.suffix.lower() == ".srt" else webvtt.read(str(path))
    )
    cues = []
    shown, shown_until = [], 0.0
    for caption in captions:
        start, end = float(caption.start_in_seconds), min(float(caption.end_in_seconds), duration)
        lines = html.unescape(re.sub(r"<[^>]+>", "", caption.text)).splitlines()
        lines = [line.strip() for line in lines if line.strip()]
        # YouTube's automatic captions scroll: each cue repeats the line already on screen.
        fresh = lines
        if start - shown_until <= 0.1:
            keep = next(
                (n for n in range(min(len(shown), len(lines)), 0, -1) if shown[-n:] == lines[:n]), 0
            )
            fresh = lines[keep:]
        if lines:
            shown, shown_until = lines, end
        text = "\n".join(fresh)
        if start < end and text and (not cues or cues[-1].text != text):
            cues.append(Cue(start=start, end=end, text=text))
    if not cues:
        raise FrameCiteError("empty_subtitles", "Subtitle file has no valid timed text", 422)
    return cues


def transcribe(path, settings, trace=None, tick=None):
    import av

    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.audio:
            return []
    from faster_whisper import WhisperModel

    runtime = LocalRuntime(settings, "whisper")

    def transcribe_on(plan):
        model = WhisperModel(
            settings.whisper_model,
            device=plan.device,
            device_index=plan.device_index,
            compute_type=plan.precision,
        )
        try:
            chunks, info = model.transcribe(str(path), language="en", beam_size=1, vad_filter=True)
            # Consume the lazy generator here so CUDA failures also trigger fallback.
            cues = []
            for s in chunks:
                if s.end > s.start and s.text.strip():
                    cues.append(Cue(start=s.start, end=s.end, text=s.text.strip()))
                if tick:
                    tick(min(1.0, s.end / info.duration) if info.duration else None)
            return cues
        finally:
            del model

    result = runtime.run(transcribe_on)
    if trace:
        trace.write("local_inference", component="whisper", **runtime.status())
    return result


def poster(path, duration, dest):
    """A small still from early in the video, skipping likely fade-ins."""
    from PIL import Image

    if not dest.exists():
        folder = dest.with_suffix("")
        start = min(duration * 0.1, 30)
        sampled = frames(path, start, min(start + 5, duration), folder, count=1)
        with Image.open(sampled[0]["path"]) as picture:
            picture.thumbnail((480, 480))
            temp = dest.with_suffix(".tmp")
            picture.save(temp, format="JPEG", quality=80)
        shutil.rmtree(folder)
        temp.replace(dest)
    return dest


def filmstrip(path, duration, dest, count=12):
    """One wide image of evenly spaced frames, used as the player's timeline."""
    import av
    from PIL import Image, ImageOps

    if dest.exists():
        return dest
    strip = Image.new("RGB", (160 * count, 90))
    picture = None
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        # Long videos use the nearest keyframe, which avoids decoding everything between them.
        nearest = duration > 180
        if nearest:
            stream.codec_context.skip_frame = "NONKEY"
        for i in range(count):
            target = duration * (i + 0.5) / count
            container.seek(int((target + origin) / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                picture = frame
                if nearest or (frame.time or 0) - origin >= target:
                    break
            if picture is not None:
                strip.paste(ImageOps.fit(picture.to_image(), (160, 90)), (160 * i, 0))
    if picture is None:
        raise FrameCiteError("no_frames", "No decodable frames in this video", 422)
    _save_whole(strip, dest)
    return dest


def make_clip(path, start, end, dest, settings):
    if not 0 <= start < end or end - start > 30.01:
        raise FrameCiteError("invalid_interval", "Invalid evidence interval")
    if dest.exists():
        return dest
    temp = dest.with_suffix(".tmp.mp4")
    run_ffmpeg(
        settings,
        [
            "-protocol_whitelist",
            "file,pipe",
            "-ss",
            str(start),
            "-i",
            str(path),
            "-t",
            str(end - start),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "scale=w='min(1280,iw)':h=-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(temp),
        ],
    )
    temp.replace(dest)
    return dest
