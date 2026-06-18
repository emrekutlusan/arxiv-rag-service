# WHY multi-stage build:
#   builder  — has gcc / build tools to compile native extensions
#   runtime  — slim image that only copies pre-built packages (~30% smaller)

FROM python:3.11-slim AS builder
WORKDIR /build

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# ----------

FROM python:3.11-slim AS runtime
WORKDIR /app

# Copy pre-installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source only (no tests, no monitoring config)
COPY app/ ./app/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
