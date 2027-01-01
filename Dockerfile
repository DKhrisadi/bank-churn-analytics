FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
COPY dbt ./dbt

RUN uv sync --frozen --no-dev || uv pip install --system .

EXPOSE 8000
CMD ["uvicorn", "churnguard.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
