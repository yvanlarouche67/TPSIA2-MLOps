FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LOG_LEVEL=INFO \
    ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY api_ev.py pipeline_ev_sections.py ./
COPY artifacts/ ./artifacts/

EXPOSE 8000

CMD ["uvicorn", "api_ev:app", "--host", "0.0.0.0", "--port", "8000"]
