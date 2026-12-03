# ==========================================
# STAGE 1: Tippecanoe C++ Builder
# ==========================================
FROM ubuntu:24.04 AS tippecanoe-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential libsqlite3-dev zlib1g-dev git ca-certificates && \
    git clone --depth 1 https://github.com/felt/tippecanoe && \
    cd tippecanoe && make -j$(nproc)

# ==========================================
# STAGE 2: Python Environment Builder
# ==========================================
FROM ghcr.io/osgeo/gdal:ubuntu-full-3.12.4 AS python-builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Compilers and headers for building GDAL and other native wheels
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      gcc g++ git cmake libgeos-dev

WORKDIR /rapida

ENV VIRTUAL_ENV=/rapida/.venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY pyproject.toml ./

# Create Python 3.13 venv and solve GDAL 3.12.4 bindings + deps together
RUN uv venv --python 3.13 && \
    uv pip install --no-cache \
      "GDAL[numpy]==$(gdal-config --version)" \
      -r pyproject.toml

COPY . .

ARG RAPIDA_VERSION="0.0.0.dev0"
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${RAPIDA_VERSION}

# Install rapida without re-resolving or overwriting the compiled GDAL wheel
RUN uv pip install --no-cache --no-deps .

# ==========================================
# STAGE 3: Production Runtime
# ==========================================
FROM ghcr.io/osgeo/gdal:ubuntu-full-3.12.4 AS prod

ENV DEBIAN_FRONTEND=noninteractive \
    PLAYWRIGHT_BROWSERS_PATH=0 \
    VIRTUAL_ENV=/rapida/.venv \
    PATH="/rapida/.venv/bin:$PATH" \
    TF_CPP_MIN_LOG_LEVEL=2

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
COPY --from=tippecanoe-builder /tippecanoe/tippecanoe* /usr/local/bin/
COPY --from=tippecanoe-builder /tippecanoe/tile-join /usr/local/bin/
COPY --from=python-builder /opt/python /opt/python
COPY --from=python-builder --chown=1000:1000 /rapida/.venv /rapida/.venv

RUN apt-get update && \
    apt-get install -y --no-install-recommends osmium-tool libatomic1 && \
    playwright install chromium --with-deps && \
    apt-get autoremove -y && apt-get clean && rm -rf /var/lib/apt/lists/* && \
    mkdir -p /rapida && chown 1000:1000 /rapida

WORKDIR /rapida

ARG RAPIDA_VERSION="0.0.0.dev0"
ENV RAPIDA_VERSION=${RAPIDA_VERSION}

USER 1000
CMD ["rapida"]