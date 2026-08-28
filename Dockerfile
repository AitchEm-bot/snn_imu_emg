# The university run, containerised. See RUNBOOK.md "Docker".
#
#   docker compose build                    # once
#   docker compose run --rm sie --dry-run   # plan + preflight, runs nothing
#   docker compose up -d                    # the whole campaign (VALIDATION.md)
#
# CPU only, deliberately: the SNN forward pass is a 222-tick Python loop over
# small layers and a GPU is measurably SLOWER than one CPU thread (RUNBOOK.md).
# Parallelism comes from many single-threaded processes, so what the container
# needs is cores, not CUDA. data/ and results/ are bind-mounted at run time
# (docker-compose.yml): nothing produced inside the container is lost with it,
# and the 36 GB download happens once.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# procps gives `ps`/`top` for watching the workers; nothing else is needed --
# bash, coreutils (nproc, tee) and grep ship with the base image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pinned to the versions every n=1 result was produced with (RESULTS.md
# section A), so the campaign runs the same arithmetic. torch comes as the CPU
# wheel from PyTorch's own index -- a fraction of the CUDA wheel and the only
# build the run uses. jupyter/seaborn/ruff are notebook and lint tooling that
# no stage imports, so they stay out of the image.
ARG TORCH_VERSION=2.13.0
ARG NUMPY_VERSION=2.4.6
ARG SCIPY_VERSION=1.17.1
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
 && pip install "numpy==${NUMPY_VERSION}" "scipy==${SCIPY_VERSION}" \
 && grep -vE '^(jupyter|seaborn|ruff)\b' requirements.txt > /tmp/requirements.run.txt \
 && pip install -r /tmp/requirements.run.txt

COPY . .
# Belt and braces against a CRLF checkout (.gitattributes is the belt).
RUN sed -i 's/\r$//' scripts/*.sh \
 && chmod +x scripts/*.sh \
 && mkdir -p data/raw data/interim results/uni results/logs

# The image is only worth shipping if the suite passes inside it -- the same
# check run_uni.sh's preflight makes before spending the slot.
RUN python -m pytest tests -q -p no:cacheprovider

ENTRYPOINT ["bash", "scripts/run_uni.sh"]
CMD []
