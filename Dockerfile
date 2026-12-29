# syntax=docker/dockerfile:1
#
# Container image for Basalt: the engine, the Python server and its venv on an
# NVIDIA CUDA 13 runtime.
#
# Build from the repository root:
#   docker build -t basalt .
#
# The host needs the NVIDIA container runtime and a compatible driver to run the image.
# The engine is built for sm_89 (RTX 40); --build-arg CUDA_ARCH names another target.
# Building needs no GPU. See docs/platforms.md for driver requirements.
#
# The tree inside the image is a release archive's, with the venv already
# installed: bin/, serve/, tools/, data/, docs/ and .venv/ under one top directory. A
# binary finds its install root as the directory above itself, and reads the
# expert profiles from <install root>/data/profiles, execs the python of
# <install root>/.venv for `basalt serve` and looks for the basalt-vision
# sidecar beside itself. The top directory is the same fixed path in both stages
# because the venv's own scripts name it absolutely.
#
# The server runs as the unprivileged user basalt (uid and gid 1000) and writes
# only to /data and /tmp, so the image runs with a read-only root
# (--read-only --tmpfs /tmp). See docs/platforms.md#container-image.
#
# Mounts:
#   /data    basalt_config.json (v2; tools/migrations/config_v1_to_v2.py converts
#            an older file), its totals file beside it and, since HOME is pinned
#            there, the server's folder per model under ~/.cache/basalt: its
#            engine log and, when the conversation disk tier is on, that tier.
#            Writable by uid 1000.
#   /models  the .basalt model files, read-only

ARG CUDA_TAG=13.4.3

# ------------------------------------------------------------------ build stage
FROM nvcr.io/nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder

# The one compute capability the kernels are built for (cmake -DCMAKE_CUDA_ARCHITECTURES).
ARG CUDA_ARCH=89
# Models built into the image (cmake -DBASALT_MODELS): "all" skips deprecated models; a semicolon list of
# architecture ids from BASALT_BUILTIN_MODELS (see cmake/models.cmake) builds only those, for hosts that serve a subset.
ARG BASALT_MODELS=all

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake git ninja-build python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt
COPY . /opt/basalt/

# The build makes .venv with uv (cmake/python_env.cmake) on the image's /usr/bin/python3, which the final stage has at the
# same path: never on a Python uv would download into the builder's home, which the final stage does not copy.
# COPY preserves checkout modes. Keep the shipped sources readable by the runtime user even with umask 077.
# The web-only docs are removed after the build, which stamps a checkout with missing tracked files as modified.
RUN chmod -R a+rX,go-w serve tools data docs pyproject.toml uv.lock LICENSE THIRD_PARTY_LICENSES \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" -DBASALT_MODELS="${BASALT_MODELS}" \
    && UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never \
       cmake --build build -j"$(nproc)" \
    && rm -rf docs/img docs/community docs/assets

# ----------------------------------------------------------------- final stage
FROM nvcr.io/nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

# The base already carries cuBLAS, the one CUDA library the engine loads (the
# CUDA runtime is linked into it). python3 is what the venv's python points at;
# the FFmpeg libraries are loaded at run time for video input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libavcodec60 libavformat60 libavutil58 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt

# The runtime tree: the binaries, the server and the tools it imports, the data/
# the engine reads, the docs, the venv, and the licences.
COPY --from=builder /opt/basalt/.venv            /opt/basalt/.venv
COPY --from=builder /opt/basalt/bin              /opt/basalt/bin
COPY --from=builder /opt/basalt/serve            /opt/basalt/serve
COPY --from=builder /opt/basalt/tools            /opt/basalt/tools
COPY --from=builder /opt/basalt/data             /opt/basalt/data
COPY --from=builder /opt/basalt/docs             /opt/basalt/docs
COPY --from=builder /opt/basalt/pyproject.toml \
                  /opt/basalt/uv.lock \
                  /opt/basalt/
COPY --from=builder /opt/basalt/LICENSE \
                  /opt/basalt/THIRD_PARTY_LICENSES \
                  /opt/basalt/

# The bytecode is compiled here, as the read-only tree cannot take it at run
# time; unchecked-hash keeps it valid whatever the files' times.
RUN python3 -m compileall -q -j 0 --invalidation-mode unchecked-hash \
        /opt/basalt/serve /opt/basalt/tools /opt/basalt/.venv/lib

# The ubuntu base's own uid 1000 user gives way to basalt, which owns /data and
# nothing else: the tree under /opt/basalt stays root's.
RUN if getent passwd ubuntu >/dev/null; then userdel ubuntu && rm -rf /home/ubuntu; fi \
    && if getent group ubuntu >/dev/null; then groupdel ubuntu; fi \
    && groupadd --gid 1000 basalt \
    && useradd --uid 1000 --gid basalt --home-dir /data --no-create-home --shell /usr/sbin/nologin basalt \
    && mkdir -p /data /models \
    && chown basalt:basalt /data

ENV HOME=/data \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/basalt/bin:$PATH

USER 1000:1000

# Check the same import the server needs before it starts.
RUN .venv/bin/python -c "import serve.doctor"

# Serve the config from the /data mount, bound to 0.0.0.0 so a mapped port
# reaches the server (loopback is the built-in default). Arguments given after
# the image name follow the entrypoint, e.g. --api-key KEY. The served port is
# server.port (8080) and the host mapping has to match it.
EXPOSE 8080

ENTRYPOINT ["basalt", "serve", "--config", "/data/basalt_config.json", "--host", "0.0.0.0"]
