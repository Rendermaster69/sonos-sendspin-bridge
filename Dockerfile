# Build stage: compile any dependency that has no wheel for this platform.
FROM python:3.13-slim AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir .

FROM python:3.13-slim
# ffmpeg is only used for the optional FLAC codec; tini forwards stop signals.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg tini \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    CONFIG_FILE=/config/config.yaml
VOLUME /config
# Web UI, HTTPS calibration page, Sendspin players (one port per zone).
EXPOSE 8786 8787 8930-8939
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('WEB_PORT','8786'), timeout=4)" || exit 1
ENTRYPOINT ["tini", "--", "sonos-sendspin-bridge"]
