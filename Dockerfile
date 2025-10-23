FROM python:3.11-slim
LABEL authors="alwin.zawadzki"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

WORKDIR /app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git build-essential ffmpeg ca-certificates libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/src/requirements.txt

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . /app/src

EXPOSE 5005

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5005"]
