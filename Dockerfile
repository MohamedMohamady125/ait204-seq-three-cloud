FROM python:3.12-slim

WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r api/requirements.txt

COPY shared/ shared/
COPY api/ api/
COPY models/ models/

ENV PYTHONUNBUFFERED=1
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
