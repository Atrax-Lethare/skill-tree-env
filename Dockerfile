# Adaptive Skill Tree Curriculum Engine — OpenEnv server image.
# Runs on Hugging Face Spaces (Docker SDK). Listens on $PORT (default 7860).

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Install env deps only (no torch — agents live outside the container)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY pyproject.toml ./
COPY openenv.yaml ./

# Install the package so `skill_tree_env` is importable
RUN pip install --no-cache-dir -e .

# HF Spaces expects the app to listen on $PORT
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:'+__import__('os').environ.get('PORT','7860')+'/health').read()" || exit 1

CMD ["sh", "-c", "uvicorn skill_tree_env.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
