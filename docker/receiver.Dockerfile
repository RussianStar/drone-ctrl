FROM python:3.11-slim

RUN apt-get update \ 
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY receiver/requirements.txt receiver/requirements.txt
RUN pip install --no-cache-dir -r receiver/requirements.txt

COPY . .
ENV OUTPUT_DIR=/data/ground_runs
RUN mkdir -p ${OUTPUT_DIR}

CMD ["python", "receiver/receive.py", "--listen-host", "0.0.0.0", "--listen-port", "8765", "--output-dir", "/data/ground_runs", "--protocol", "udp"]
