FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY corpus/ corpus/
COPY eval/ eval/

ENV PYTHONPATH=src
RUN python -m ragc.ingest

EXPOSE 8080
CMD ["uvicorn", "ragc.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8080"]
