ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
FROM ${BASE_IMAGE}

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV SAM3_ROOT=/app/sam3
ENV SAM3_DEVICE=cuda
ENV SAM3_LOAD_FROM_HF=1
ENV SAM3_CONFIDENCE_THRESHOLD=0.35

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Isolated SAM3 checkout. Keep this endpoint separate from the old project.
ARG SAM3_REPO=https://github.com/facebookresearch/sam3.git
ARG SAM3_REF=main
RUN git clone --depth 1 --branch ${SAM3_REF} ${SAM3_REPO} ${SAM3_ROOT}

ENV PYTHONPATH=/app/sam3

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
