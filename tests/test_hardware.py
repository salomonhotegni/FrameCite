import sys
from types import SimpleNamespace

import numpy as np
import pytest

from framecite import hardware, media
from framecite.config import Settings
from framecite.hardware import LocalRuntime, resolve
from framecite.retrieval import Retriever
from framecite.schema import FrameCiteError


@pytest.fixture
def capabilities(monkeypatch):
    monkeypatch.setattr(hardware, "cuda_available", lambda component, index: index == 0)
    monkeypatch.setattr(
        hardware,
        "supported_whisper_types",
        lambda device, index: (
            {"int8", "float32"} if device == "cpu" else {"float16", "int8_float16", "float32"}
        ),
    )


def test_cpu_default_does_not_probe_gpu(monkeypatch):
    def forbidden(*args):
        pytest.fail("CPU mode must not probe CUDA")

    monkeypatch.setattr(hardware, "cuda_available", forbidden)
    assert resolve(Settings(_env_file=None), "embedding").device == "cpu"


def test_independent_backends_and_precision(capabilities):
    settings = Settings(_env_file=None, device="auto", embedding_device="cpu")
    assert resolve(settings, "embedding").device == "cpu"
    assert resolve(settings, "whisper").precision == "int8_float16"
    settings.whisper_device = "cpu"
    assert resolve(settings, "whisper").precision == "int8"


def test_missing_cuda_auto_and_explicit(capabilities):
    settings = Settings(
        _env_file=None, device="auto", device_index=9, embedding_precision="float16"
    )
    assert resolve(settings, "embedding").precision == "float32"
    settings.device = "cuda"
    with pytest.raises(FrameCiteError, match="CUDA unavailable"):
        resolve(settings, "embedding")


def test_precision_errors_are_actionable(capabilities):
    settings = Settings(_env_file=None, whisper_compute_type="float16")
    with pytest.raises(FrameCiteError, match="unsupported on cpu"):
        resolve(settings, "whisper")
    settings.embedding_precision = "float16"
    with pytest.raises(FrameCiteError, match="require float32"):
        resolve(settings, "embedding")


def test_auto_fallback_is_sticky_and_single_attempt(capabilities):
    runtime = LocalRuntime(Settings(_env_file=None, device="auto"), "embedding")
    calls = []

    def operation(plan):
        calls.append(plan.device)
        if plan.device == "cuda":
            raise RuntimeError("GPU out of memory")
        return "ok"

    assert runtime.run(operation) == "ok"
    assert runtime.run(operation) == "ok"
    assert calls == ["cuda", "cpu", "cpu"]
    assert runtime.status()["reason"] == "CUDA execution failed; fell back to CPU"


def test_explicit_cuda_never_silently_falls_back(capabilities):
    runtime = LocalRuntime(Settings(_env_file=None, device="cuda"), "embedding")

    def operation(plan):
        raise RuntimeError("missing DLL")

    with pytest.raises(FrameCiteError) as exc:
        runtime.run(operation)
    assert exc.value.code == "gpu_execution_failed"
    assert runtime.plan.device == "cuda"


def test_auto_does_not_retry_unrelated_errors(capabilities):
    runtime = LocalRuntime(Settings(_env_file=None, device="auto"), "embedding")

    def operation(plan):
        raise ValueError("bad model input")

    with pytest.raises(ValueError):
        runtime.run(operation)
    assert runtime.plan.device == "cuda"


def test_whisper_probe_failure_falls_back(capabilities, monkeypatch):
    def probe(device, index):
        if device == "cuda":
            raise RuntimeError("missing runtime")
        return {"int8", "float32"}

    monkeypatch.setattr(hardware, "supported_whisper_types", probe)
    assert resolve(Settings(_env_file=None, device="auto"), "whisper").device == "cpu"


def test_embedding_loader_and_encode_fallback(settings, store, monkeypatch, capabilities):
    settings.device = "auto"
    settings.embedding_precision = "float16"
    loaded = []

    class Encoder:
        def __init__(self, name, **kwargs):
            self.device = kwargs["device"]
            loaded.append(kwargs)

        def encode(self, texts, **kwargs):
            assert kwargs["batch_size"] == 16
            if self.device.startswith("cuda"):
                raise RuntimeError("out of memory")
            return np.ones((len(texts), 3))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder)
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            float16="fp16", float32="fp32", cuda=SimpleNamespace(empty_cache=lambda: None)
        ),
    )
    retriever = Retriever(settings, store)
    try:
        assert retriever.encode(["test"]) == [[1, 1, 1]]
        assert retriever.encode(["again"]) == [[1, 1, 1]]
        assert [entry["device"] for entry in loaded] == ["cuda:0", "cpu"]
        assert [entry["model_kwargs"]["torch_dtype"] for entry in loaded] == ["fp16", "fp32"]
    finally:
        retriever.client.close()


def test_lazy_transcription_failure_retries_on_cpu(settings, monkeypatch, capabilities):
    settings.device = "auto"

    class Container:
        streams = SimpleNamespace(audio=[True])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda *a, **k: Container()))
    calls = []

    class Whisper:
        def __init__(self, model, **kwargs):
            self.device = kwargs["device"]
            calls.append(kwargs)

        def transcribe(self, *args, **kwargs):
            def chunks():
                if self.device == "cuda":
                    raise RuntimeError("cuDNN load failure during decoding")
                yield SimpleNamespace(start=0, end=1, text=" hello ")

            return chunks(), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
    assert media.transcribe("fixture.mp4", settings)[0].text == "hello"
    assert [(c["device"], c["compute_type"]) for c in calls] == [
        ("cuda", "int8_float16"),
        ("cpu", "int8"),
    ]


def test_hardware_configuration_changes_evaluation_fingerprint():
    cpu = Settings(_env_file=None)
    gpu = Settings(_env_file=None, device="cuda")
    assert cpu.fingerprint() != gpu.fingerprint()
