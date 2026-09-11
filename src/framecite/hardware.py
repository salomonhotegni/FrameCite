"""Independent backend selection; automatic fallback never hides explicit CUDA errors."""

import logging
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version

from .schema import FrameCiteError

logger = logging.getLogger(__name__)


def backend_version(component):
    try:
        return version("torch" if component == "embedding" else "ctranslate2")
    except PackageNotFoundError:
        return "not_installed"


@dataclass(frozen=True)
class ExecutionPlan:
    requested: str
    device: str
    device_index: int
    precision: str
    reason: str = ""


def cuda_available(component, index):
    if component == "embedding":
        import torch

        return torch.cuda.is_available() and index < torch.cuda.device_count()
    import ctranslate2

    return index < ctranslate2.get_cuda_device_count()


def supported_whisper_types(device, index):
    import ctranslate2

    return ctranslate2.get_supported_compute_types(device, device_index=index)


def requested_device(settings, component):
    if component not in {"embedding", "whisper"}:
        raise ValueError("Unknown local inference component")
    return getattr(settings, component + "_device") or settings.device


def resolve(settings, component, force_cpu=False):
    requested = requested_device(settings, component)
    device, reason = "cpu", ""
    if not force_cpu and requested != "cpu":
        try:
            available = cuda_available(component, settings.device_index)
        except (ImportError, OSError, RuntimeError):
            available = False
        if available:
            device = "cuda"
        elif requested == "cuda":
            raise FrameCiteError(
                "gpu_unavailable",
                f"CUDA unavailable for {component}. Check the driver, GPU index and backend libraries, "
                "or choose cpu/auto.",
                503,
            )
        else:
            reason = "CUDA unavailable; selected CPU"
    if force_cpu:
        reason = "CUDA execution failed; fell back to CPU"
    index = settings.device_index if device == "cuda" else 0
    if component == "embedding":
        precision = settings.embedding_precision
        if device == "cpu" and precision == "float16":
            if requested == "auto":
                precision = "float32"
            else:
                raise FrameCiteError("invalid_precision", "CPU embeddings require float32", 422)
    else:
        precision = settings.whisper_compute_type
        if precision == "auto":
            precision = "int8_float16" if device == "cuda" else "int8"
        try:
            supported = supported_whisper_types(device, index)
        except (ImportError, OSError, RuntimeError) as exc:
            if device == "cuda" and requested == "auto":
                return resolve(settings, component, force_cpu=True)
            raise FrameCiteError(
                "backend_unavailable", "Cannot initialize transcription backend libraries", 503
            ) from exc
        if precision not in supported:
            if settings.whisper_compute_type == "auto":
                precision = next((p for p in ("int8", "float32") if p in supported), precision)
            if precision not in supported:
                raise FrameCiteError(
                    "invalid_precision",
                    f"Whisper compute type {precision} is unsupported on {device}. "
                    "Use FRAMECITE_WHISPER_COMPUTE_TYPE=auto or a supported type.",
                    422,
                )
    return ExecutionPlan(requested, device, index, precision, reason)


class LocalRuntime:
    def __init__(self, settings, component):
        self.settings, self.component = settings, component
        self.plan = None

    def run(self, operation):
        self.plan = self.plan or resolve(self.settings, self.component)
        try:
            return operation(self.plan)
        except (OSError, RuntimeError) as exc:
            if self.plan.device != "cuda":
                raise
            if self.plan.requested != "auto":
                raise FrameCiteError(
                    "gpu_execution_failed",
                    f"CUDA execution failed for {self.component}. Check GPU memory and CUDA libraries, "
                    "or select auto for CPU fallback.",
                    503,
                ) from exc
        # Leave the exception scope before retrying to release GPU tensor tracebacks.
        self.plan = resolve(self.settings, self.component, force_cpu=True)
        logger.warning("%s: CUDA execution failed; retrying once on CPU", self.component)
        return operation(self.plan)

    def status(self):
        status = (
            asdict(self.plan)
            if self.plan
            else {
                "requested": requested_device(self.settings, self.component),
                "device": "not_loaded",
            }
        )
        return {**status, "backend_version": backend_version(self.component)}


def diagnostics(settings):
    """Probe capability only: no model downloads, allocations or paid inference."""
    result = {}
    for component in ("embedding", "whisper"):
        try:
            result[component] = {
                **asdict(resolve(settings, component)),
                "backend_version": backend_version(component),
            }
        except FrameCiteError as exc:
            result[component] = {
                "requested": requested_device(settings, component),
                "error": exc.code,
                "message": exc.message,
            }
    return result
