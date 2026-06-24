# ========================================
# inference-service GPU 镜像
# 模型在构建时从 ModelScope 下载并内置到镜像中
# ========================================

# ---- 阶段1: 获取模型（优先使用 COPY 本地文件，否则从 ModelScope 下载） ----
FROM python:3.11-slim AS model-downloader

ARG MODEL_CACHE=/opt/models
RUN mkdir -p ${MODEL_CACHE}

COPY models/ ${MODEL_CACHE}/

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -f "${MODEL_CACHE}/BAAI/bge-m3/config.json" ]; then \
        echo "Using local models from build context, skip download"; \
    else \
        echo "Local models not found, downloading from ModelScope..."; \
        pip install --no-cache-dir uv && \
        uv pip install --system --no-cache modelscope && \
        python -c "from modelscope import snapshot_download; \
            snapshot_download('BAAI/bge-m3', cache_dir='${MODEL_CACHE}'); \
            print('BGE-M3 downloaded')" && \
        python -c "from modelscope import snapshot_download; \
            snapshot_download('BAAI/bge-reranker-v2-m3', cache_dir='${MODEL_CACHE}'); \
            print('BGE-Reranker downloaded')"; \
    fi

# ---- 阶段2: 运行时 ----
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04 AS runtime


WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1 && \
    echo "=> [1/4] apt: installing Python" && \
    apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip && \
    echo "=> [2/4] pip: installing uv" && \
    pip3 install --no-cache-dir uv && \
    echo "=> [3/4] uv: installing PyTorch CUDA (~200MB download)" && \
    uv pip install --system --no-cache torch>=2.2.0 && \
    echo "=> [4/4] uv: installing sentence-transformers FlagEmbedding grpcio ..." && \
    uv pip install --system --no-cache -r requirements.txt && \
    rm -rf /var/lib/apt/lists/* && \
    find /usr/local -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true && \
    echo "=> Dependencies ready"

COPY app/ app/
COPY config.yaml .
RUN echo "=== [2/3] Application code copied ==="

COPY --from=model-downloader /opt/models /opt/models
RUN echo "=== [3/3] Models copied, build complete ==="

ENV DEVICE=cuda
ENV INF_MODELSCOPE_CACHE=/opt/models
ENV INF_EMBEDDING__DEVICE=cuda
ENV INF_RERANKER__DEVICE=cuda

EXPOSE 8004 8005 8006

CMD ["python3", "-m", "app.main"]
