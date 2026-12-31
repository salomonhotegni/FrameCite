import json

import numpy as np
import pytest

from framecite.config import Settings
from framecite.media import run_ffmpeg
from framecite.schema import Segment
from framecite.storage import Store


class TinyEncoder:
    def encode(self, texts, normalize_embeddings=True):
        return np.array(
            [[float("array" in t.lower()), float("hash" in t.lower()), 0.1] for t in texts]
        )


class ScriptedProvider:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.messages = []

    def using(self, settings):
        self.used = settings
        return self

    def call(self, messages, system, tools, trace, deadline, **kwargs):
        trace.calls += 1
        self.messages.append(messages)
        self.system = system
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        return step


def call(name, payload):
    return [{"type": "tool_use", "id": "tool-id", "name": name, "input": payload}]


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, _env_file=None)


@pytest.fixture
def store(settings):
    return Store(settings)


@pytest.fixture
def video(settings, store):
    vid = store.create_video("Synthetic test video")
    folder = settings.data_dir / "videos" / vid
    path = folder / "source.mp4"
    run_ffmpeg(
        settings,
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x180:rate=10:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
    )
    (folder / "media.json").write_text(
        json.dumps({"file": "source.mp4", "duration": 3}), encoding="utf-8"
    )
    store.update_video(vid, state="ready", duration=3)
    segment = Segment(
        id=f"{vid}-0000",
        video_id=vid,
        start=0,
        end=3,
        text="An array stores elements in contiguous positions.",
        visual="A test pattern",
    )
    store.put_segment(segment)
    return vid, segment, path


@pytest.fixture
def retriever(settings, store):
    from framecite.retrieval import Retriever

    instance = Retriever(settings, store, encoder=TinyEncoder())
    yield instance
    instance.client.close()
