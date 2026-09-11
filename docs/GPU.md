# Optional GPU acceleration

FrameCite defaults to CPU. NVIDIA CUDA can accelerate BGE embeddings and faster-whisper transcription. OpenAI/Claude inference remains hosted; media decoding and evidence-clip encoding still use the existing CPU pipeline.

## Configuration

Set these in your private `.env` and restart the application:

```dotenv
FRAMECITE_DEVICE=auto
FRAMECITE_DEVICE_INDEX=0
FRAMECITE_EMBEDDING_PRECISION=float32
FRAMECITE_EMBEDDING_BATCH_SIZE=16
FRAMECITE_WHISPER_COMPUTE_TYPE=auto
```

| Setting | Values / behavior |
|---|---|
| `FRAMECITE_DEVICE` | `cpu` (default), `cuda`, `auto` |
| `FRAMECITE_EMBEDDING_DEVICE` | Optional per-component override of DEVICE |
| `FRAMECITE_WHISPER_DEVICE` | Optional independent override of DEVICE |
| `FRAMECITE_DEVICE_INDEX` | Nonnegative index among GPUs visible to the process |
| `FRAMECITE_EMBEDDING_PRECISION` | `float32` (default), `float16` on CUDA |
| `FRAMECITE_EMBEDDING_BATCH_SIZE` | 1–256; default 16 |
| `FRAMECITE_WHISPER_COMPUTE_TYPE` | `auto`, `int8`, `float32`, `float16`, `int8_float16` |

Each backend probes its own library: PyTorch for embeddings, CTranslate2 for Whisper. Seeing a GPU in `nvidia-smi` does not imply either library has a usable CUDA installation.

`auto` chooses CUDA when available and retries once on CPU after a CUDA loading/execution `RuntimeError` or `OSError`. Embedding fallback remains in effect for that retriever instance until restart; transcription has a fresh runtime for each video. The retry consumes the full Whisper segment generator, so failures during deferred decoding are covered. CPU retry failures are surfaced, not retried forever. Unrelated validation errors are not swallowed.

Explicit `cuda` never silently falls back: unavailable hardware yields `gpu_unavailable`; failed execution yields `gpu_execution_failed`. Invalid precision yields `invalid_precision` before loading a model. In auto device mode, embedding float16 falls back to CPU float32. Whisper compute `auto` prefers CPU int8 / GPU int8_float16, with a supported int8/float32 alternative. An explicitly chosen unsupported Whisper precision remains an error; use compute `auto` for portable fallback.

For a 4 GB GPU, start with `small.en`, embedding batch size 16 (or 8 if memory is tight), float32 embeddings, and automatic Whisper precision. GPU throughput and memory consumption depend on input and model; no speedup is promised. Existing subtitles skip transcription, so GPU Whisper offers no benefit for those videos.

## Diagnostics and traces

```powershell
.venv/Scripts/python.exe -m framecite.cli doctor
```

The `local_inference` section reports selected device/precision, backend package version, or a specific backend configuration error. This is a capability probe: it does not download models or guarantee successful model execution. `/health` reports the requested settings and the retriever's last resolved plan (or `not_loaded`). Ingestion and question traces record actual embedding execution; transcription traces record the resolved device after decoding. Configuration fingerprints include the new settings, so changing device/precision requires a new evaluation freeze. Auto can resolve differently across machines; record actual trace metadata (including backend versions) when comparing runs.

## GPU Docker configuration

Use Docker Desktop's WSL2 backend with an NVIDIA driver that supports GPU containers, or Linux Docker with NVIDIA Container Toolkit. Check the official [Docker GPU documentation](https://docs.docker.com/compose/how-tos/gpu-support/).

From the repository root:

```powershell
$env:FRAMECITE_PORT = '8010'
docker compose -f compose.yaml -f compose.gpu.yaml config --quiet
docker compose -f compose.yaml -f compose.gpu.yaml build
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait --wait-timeout 120
docker compose -f compose.yaml -f compose.gpu.yaml exec -T framecite framecite doctor
```

The override requests one NVIDIA GPU, sets the shared device to CUDA, and uses a separate `framecite-gpu:local` image tag. Per-component `.env` overrides still take precedence over the shared device; remove them or set them deliberately when switching modes. It uses the same service and named data volumes as the CPU configuration, so switching keeps the library and budget ledger. Do not run separate CPU/GPU processes against those volumes simultaneously.

The CPU build stays pinned to PyTorch `2.14.0+cpu`; the GPU build explicitly selects `2.11.0+cu128`, available from the official CUDA 12.8 wheel index. The image generates a dependency list changing the PyTorch pin and setuptools to `78.1.0` (PyTorch 2.11 requires setuptools below 82), then runs `pip check`. The CUDA 12 family matches faster-whisper's documented cuBLAS 12 / cuDNN 9 requirements. The GPU override sets Linux library search paths before Python starts. The differing PyTorch versions must be recorded when comparing CPU/GPU evaluations.

Sources: [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu), [PyTorch CUDA 12.8 index](https://download.pytorch.org/whl/cu128/torch/), [CTranslate2 precision support](https://opennmt.net/CTranslate2/python/ctranslate2.get_supported_compute_types.html).

Verify actual CUDA availability:

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml exec -T framecite python -c "import torch, ctranslate2; print(torch.__version__, torch.cuda.is_available()); print(ctranslate2.get_cuda_device_count()); print(ctranslate2.get_supported_compute_types('cuda'))"
```

Switch back to the default CPU image:

```powershell
docker compose -f compose.yaml -f compose.gpu.yaml stop
# Keep FRAMECITE_DEVICE=cpu in .env for CPU-only operation.
docker compose -f compose.yaml up --build -d --wait
```

No volume deletion is needed. Auto mode in a CPU-only image works but will normally select CPU embeddings; setting CUDA without the matching image does not install GPU support.

## Troubleshooting CUDA initialization on this workstation

The 2026-09-11 image build and all 74 CPU tests passed, but real GPU execution was
blocked by CUDA error 500 (`named symbol not found`). The same `cuInit(0)` failure
occurs in a plain Python container without FrameCite or PyTorch:

```powershell
docker run --rm --gpus all python:3.13-slim python -c "import ctypes; print(ctypes.CDLL('libcuda.so.1').cuInit(0))"
```

Success is `0`; this workstation returned `500`. Before expecting the explicit
CUDA Compose configuration to work, update Docker Desktop and WSL, restart them,
and repeat this check. If it persists, investigate the Windows NVIDIA driver/WSL
integration using [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/).
The exact host repair has not been verified. Do not install a Linux NVIDIA display
driver inside WSL; WSL uses the Windows driver. These host updates/restarts were
not performed as part of the project change.

CPU mode remains usable. In a GPU image, `FRAMECITE_DEVICE=auto` can fall back to
CPU when CUDA initialization or model execution fails. The supplied GPU Compose
override deliberately selects explicit `cuda`, so change its `FRAMECITE_DEVICE`
entry to `auto` if you want fallback there; its value overrides `.env`.

See the [validation record](VALIDATION.md) for tested versions and limitations.

## Native Windows installation

The existing CPU virtual environment is left unchanged. Prefer a separate environment for native GPU experiments:

```powershell
python -m venv .venv-gpu
.venv-gpu/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv-gpu/Scripts/python.exe -m pip install --force-reinstall torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv-gpu/Scripts/python.exe -m pip install --no-deps -e .
.venv-gpu/Scripts/python.exe -m pip check
.venv-gpu/Scripts/python.exe -m framecite.cli doctor
```

Reinstalling PyTorch may change its dependencies; check the resulting environment rather than describing it as identical to the CPU lock. Native CTranslate2 additionally needs compatible CUDA 12 and cuDNN 9 DLLs available through PATH. PyTorch CUDA availability alone does not prove these DLLs are available to Whisper. The GPU Docker image supplies the Linux libraries; it is the reproducible path for this project.

Device selection does not change the indexed segment schema or delete existing vectors. Precision may cause small numerical differences: rebuild an evaluation corpus consistently if comparing retrieval quality across configurations.
