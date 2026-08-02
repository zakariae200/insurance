# Container image for the claim scoring API.
#
#   docker build -t claim-api .
#   docker run -p 8000:8000 \
#       -v "${PWD}/claim_model.joblib:/app/claim_model.joblib:ro" \
#       -e OPENROUTER_API_KEY=sk-or-... \
#       claim-api
#
#   then open http://localhost:8000/docs
#
# Three decisions worth knowing about:
#
#   1. The trained model is NOT baked into the image - it is mounted at run time.
#      Baking it in would tie model releases to application releases, so every
#      retrain would need an app rebuild. It also makes the image unbuildable by
#      anyone who does not already have the 17 MB file, since it is gitignored.
#      In production this comes from S3 or the model registry at deploy time.
#
#   2. The 90 MB embedding model IS baked in, because it is a fixed dependency of
#      the code rather than a trained artefact. Downloading it on boot would mean
#      the service cannot start when HuggingFace is unreachable.
#
#   3. Requirements install before the source is copied, so editing src/ rebuilds
#      in seconds instead of reinstalling torch.

FROM python:3.12-slim

# libgomp1 is required by LightGBM; the slim base image does not ship it
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# An unprivileged account to run as. A container compromised through the API should
# not also arrive as root inside the task. Only /app changes hands - root still owns
# and installs the site-packages under /usr/local.
RUN useradd --create-home --uid 10001 app

WORKDIR /app
RUN chown app:app /app

# ---- dependencies (cached unless requirements.txt changes) -------------------
# torch MUST come from the CPU index. The default PyPI wheel drags in the whole CUDA
# stack - cudnn, nccl, cublas, triton - which took the image from 1.5 GB to 11.2 GB
# and is entirely dead weight, because Fargate has no GPU. Install it first so the
# CPU build is already present when the rest of requirements.txt is resolved.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

# requirements-api.txt, not requirements.txt: the dev set also carries the notebooks,
# the model families we benchmarked but did not ship, the hyperparameter search and
# the test runner. None of it serves a prediction, and all of it slows the image pull
# on every Fargate cold start.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# ---- bake in the embedding model --------------------------------------------
# This id must match `embedding_model` inside the mounted bundle, which train.py
# writes from its own EMBEDDING_MODEL constant. The application does not read this
# variable to choose an encoder - it always uses the one the bundle names, so the
# two can never silently disagree about *what* to load. What they can disagree
# about is whether it is present: if the bundle names a model this image did not
# bake, sentence-transformers reaches for HuggingFace at boot, and in a private
# subnet with no route out that is a hang rather than a start.
#
# ClaimScorer compares the two at load and refuses with both names, so the failure
# arrives at startup where an orchestrator can act on it.
#
# Dropping to `app` *before* the download matters more than it looks. Doing it after,
# with a `chown -R /app`, added a 480 MB layer: Docker layers are copy-on-write, so
# changing the owner of the 482 MB cache rewrites every file of it into a new layer.
# Downloading as the user who will read it costs nothing.
USER app

ENV EMBEDDING_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" \
    HF_HOME=/app/.cache/huggingface
RUN python -c "\
import os; from sentence_transformers import SentenceTransformer; \
SentenceTransformer(os.environ['EMBEDDING_MODEL'], device='cpu')"

# ---- application ------------------------------------------------------------
COPY --chown=app:app src/ ./src/
COPY --chown=app:app skills/ ./skills/

ENV PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    MODEL_PATH=/app/claim_model.joblib

# Offline mode, set only now that the download above has run. Without it
# sentence-transformers revalidates its cache against huggingface.co on every load -
# measured at 25 HTTP requests for a model already sitting on disk. The architecture
# puts this task in a private subnet with VPC endpoints and no NAT Gateway, so those
# requests have nowhere to go: they stall startup rather than failing fast. Offline
# mode reads the cache and nothing else, which is the behaviour that baking the model
# into the image was supposed to buy in the first place.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8000

# Reports unhealthy while the model is still loading (~20s), so an orchestrator
# does not route traffic to a task that cannot answer yet.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,json,sys; \
sys.exit(0 if json.load(urllib.request.urlopen('http://localhost:8000/health'))['status']=='ok' else 1)"

# One worker: each holds its own copy of the model in memory, so scale with tasks
# rather than with workers inside a task.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
