# cardlab local grading service -- CPU only, Hugging Face offline.
#
# The image carries code and Python packages only.  The grader, the card roster,
# the reference images and the SAM 2.1 checkpoint arrive as a runtime bundle that
# is mounted read-only at /runtime and copied once into the /data volume by the
# entrypoint.  Nothing from the owner's data/cardlab/ is baked into the image.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/data/hf \
    CARDLAB_DATA_ROOT=/data \
    CARDLAB_PRICING_MODULE=pokeprice.hook \
    POKEPRICE_DATA=/data/pricing

# opencv-python-headless still links libGL/libglib; curl makes the container easy
# to poke at from a shell when a teammate is troubleshooting.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU PyTorch first, from the CPU index: it has no CUDA wheels, which keeps the
# image near 2 GB instead of 8 GB, and the project install below then finds torch
# already satisfied.  This layer stays cached across source edits.
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Only the packaging metadata, the two importable packages and the entrypoint go
# in.  The build context is the whole repository, so a blanket ``COPY . /app``
# would bake the owner's data/, .venv/ and service/runtime/ into the image.
COPY pyproject.toml /app/pyproject.toml
COPY cardprep /app/cardprep
COPY cardlab /app/cardlab
# David's pricing package, code only: its data (model.joblib, catalog, history)
# and .env arrive as the /data/pricing mount, never baked into the image.
COPY pricing/pyproject.toml /app/pricing/pyproject.toml
COPY pricing/pokeprice /app/pricing/pokeprice
COPY service/entrypoint.sh /app/service/entrypoint.sh

# The grading package plus the web layer (fastapi, uvicorn, python-multipart).
RUN pip install ".[service]"

# The pricing package and its dependencies; CARDLAB_PRICING_MODULE above points
# the service at pokeprice.hook.
RUN pip install -e pricing/

# SAM 2.1 is neither on the CPU torch index nor a project dependency; pin the
# version the owner's .venv runs.  Its checkpoint lives in the runtime bundle.
RUN pip install "sam2==1.1.0"

# Non-root from here on.  /data is the named volume (Docker seeds it from this
# image, so it inherits this owner); /runtime is the read-only bundle mount.  /app
# stays root-owned on purpose: the service only ever writes under /data.
RUN useradd --create-home --uid 10001 cardlab \
    && mkdir -p /data /runtime \
    && chown -R cardlab:cardlab /data

USER cardlab

EXPOSE 8000

ENTRYPOINT ["/app/service/entrypoint.sh"]
