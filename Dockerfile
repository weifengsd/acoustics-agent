# Multi-arch base image, amd64 Ubuntu 22.04 compatible
FROM python:3.11-slim-bookworm

# Optional mirrors for air-gapped or regional builds (e.g. mirrors.tuna.tsinghua.edu.cn)
ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi && \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gfortran \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install dependencies first for optimal Docker layer caching
COPY requirements.txt pyproject.toml ./
RUN PIP_EXTRA_ARGS="" && \
    if [ -n "$PIP_INDEX_URL" ]; then PIP_EXTRA_ARGS="-i ${PIP_INDEX_URL}"; fi && \
    pip install --no-cache-dir ${PIP_EXTRA_ARGS} --upgrade pip setuptools wheel && \
    pip install --no-cache-dir ${PIP_EXTRA_ARGS} -r requirements.txt

# Copy project source tree and configs
COPY pyacoustics/ ./pyacoustics/
COPY skills/ ./skills/
COPY configs/ ./configs/
COPY tools/ ./tools/
COPY examples/ ./examples/
COPY README.md LICENSE ./

# Install acoustics-agent package
RUN PIP_EXTRA_ARGS="" && \
    if [ -n "$PIP_INDEX_URL" ]; then PIP_EXTRA_ARGS="-i ${PIP_INDEX_URL}"; fi && \
    pip install --no-cache-dir ${PIP_EXTRA_ARGS} -e .

# Working directories for user mounts
RUN mkdir -p /workspace/data /workspace/output

# Set default entrypoint to acoustics-agent CLI
ENTRYPOINT ["acoustics-agent"]
CMD ["--help"]
