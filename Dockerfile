FROM python:3.12-slim
ENV SHOTWEAVE_HOME=/data PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.12.8 \
    && useradd --create-home --uid 10001 app && mkdir /data && chown app /data
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache --python /usr/local/bin/python
COPY shotweave/ shotweave/
USER app
EXPOSE 8000
CMD ["sh", "-c", "python -m shotweave.model && python -m shotweave.detector && python -m shotweave.reid && exec uvicorn shotweave.api:app --host 0.0.0.0 --port 8000 --no-access-log"]
