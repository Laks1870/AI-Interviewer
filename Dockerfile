FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    AI_INTERVIEWER_MODEL=/app/models/qwen2.5-3b-instruct-q4_k_m.gguf

ARG MODEL_REPO=Qwen/Qwen2.5-3B-Instruct-GGUF
ARG MODEL_REV=7dabda4d13d513e3e842b20f0d435c732f172cbe
ARG MODEL_FILE=qwen2.5-3b-instruct-q4_k_m.gguf
ARG MODEL_SHA256=626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates \
       curl \
       git \
       libgomp1 \
       python3 \
       python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --only-binary=:all: \
    https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.16-cu124/llama_cpp_python-0.3.16-cp310-cp310-linux_x86_64.whl

RUN mkdir -p /app/models \
    && curl -fSL \
       "https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REV}/${MODEL_FILE}" \
       -o "/app/models/${MODEL_FILE}" \
    && echo "${MODEL_SHA256}  /app/models/${MODEL_FILE}" | sha256sum -c -

WORKDIR /app
COPY src/ /app/src/

ENTRYPOINT ["python3", "-u", "-m", "src.main"]