FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml requirements-lock.txt ./
# Install the pinned CPU build first; the lock's torch==2.14.0 accepts +cpu.
RUN pip install --no-cache-dir torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY src ./src
RUN pip install --no-deps . && pip check
RUN useradd --create-home app && mkdir -p /data/model-cache && chown -R app:app /data
USER app
ENV FRAMECITE_DATA_DIR=/data
EXPOSE 8000
CMD ["framecite", "serve", "--host", "0.0.0.0"]

