FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml requirements-lock.txt ./
# CPU remains the default. The GPU override selects a CUDA 12 build for CTranslate2.
ARG TORCH_VERSION=2.14.0+cpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch==${TORCH_VERSION} --index-url ${TORCH_INDEX_URL}
ARG SETUPTOOLS_VERSION=84.0.0
RUN python -c "import os,pathlib; s=pathlib.Path('requirements-lock.txt').read_text(); pins={'torch':'2.14.0','setuptools':'84.0.0'}; assert all(s.count(k+'=='+v+'\n') == 1 for k,v in pins.items()); s='\n'.join(k+'=='+os.environ[k.upper()+'_VERSION'] if (k:=line.split('==')[0]) in pins else line for line in s.split('\n')); pathlib.Path('requirements-image.txt').write_text(s)" \
    && pip install --no-cache-dir -r requirements-image.txt
COPY src ./src
RUN pip install --no-deps . && pip check
RUN useradd --create-home app && mkdir -p /data/model-cache && chown -R app:app /data
USER app
ENV FRAMECITE_DATA_DIR=/data
EXPOSE 8000
CMD ["framecite", "serve", "--host", "0.0.0.0"]

