# OmniGuard runtime on an NVIDIA GPU host (e.g. a cloud L40S). TensorRT engines must be
# exported on the same GPU model they run on.
FROM nvcr.io/nvidia/pytorch:24.10-py3
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY omniguard ./omniguard
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[gpu]"
ENTRYPOINT ["omniguard"]
CMD ["run", "--config", "configs/default.yaml"]
