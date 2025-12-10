FROM python:3.11-slim

RUN apt-get update \ 
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY transmitter/requirements.txt transmitter/requirements.txt
RUN pip install --no-cache-dir -r transmitter/requirements.txt

COPY . .
ENV CAPTURE_DIR=/home/serveradmin/captures
RUN mkdir -p ${CAPTURE_DIR}

CMD ["python", "transmitter/transmit.py", "--target-host", "receiver", "--target-port", "8765", "--protocol", "udp", "--width", "640", "--height", "480", "--fps", "30", "--encoding", "jpeg", "--jpeg-quality", "85"]
