FROM nvidia/cuda:12.3.2-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \ 
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY ground_station/requirements.txt ground_station/requirements.txt
RUN python3 -m pip install --no-cache-dir -r ground_station/requirements.txt

COPY . .
ENV MODEL_DIR=/models
RUN mkdir -p ${MODEL_DIR}

EXPOSE 8000
CMD ["python3", "-m", "ground_station.inference_server"]
