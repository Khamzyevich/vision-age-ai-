FROM python:3.11-slim-bookworm
ARG TORCH_DEVICE=cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 VISION_DATA=/data YOLO_CONFIG_DIR=/data/ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements*.txt ./
RUN pip install -r "requirements-${TORCH_DEVICE}.txt" -r requirements.txt
RUN groupadd -g 10001 vision && useradd --uid 10001 --gid 10001 --home-dir /data --shell /usr/sbin/nologin vision && mkdir /data && chown vision:vision /data
COPY vision ./vision
COPY scripts ./scripts
USER vision
EXPOSE 8000
CMD ["python","-m","uvicorn","vision.main:app","--host","0.0.0.0","--port","8000","--ws-max-size","1048576","--ws-max-queue","2"]
