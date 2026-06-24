# inference-service

推理微服务，提供 BGE-M3 Embedding 向量化和 BGE-Reranker-v2-m3 精排能力。通过 gRPC 对内暴露，REST 提供调试接口，Prometheus 暴露监控指标。

## 目录结构

```
inference-service/
├── app/
│   ├── main.py                         # 启动入口（gRPC + REST + 指标 三端口）
│   ├── config/settings.py              # Pydantic 配置（支持 INF_ 前缀环境变量）
│   ├── core/
│   │   ├── model_manager.py            # 单例模型管理器（线程安全）
│   │   ├── embedder.py                 # BGE-M3 Embedding（异步非阻塞）
│   │   ├── reranker.py                 # BGE-Reranker-v2-m3（异步非阻塞）
│   │   └── metrics.py                  # Prometheus 指标定义
│   ├── grpc_server/
│   │   ├── inference_servicer.py       # gRPC 服务实现（4 个 RPC）
│   │   └── channel_pool.py             # gRPC Channel 连接池
│   └── api/
│       ├── health.py                   # 健康检查 + 就绪探针
│       └── debug.py                    # REST 调试接口（与 gRPC 1:1 镜像）
├── models/
│   └── download.py                     # 模型下载脚本（ModelScope / HuggingFace）
├── config.yaml                         # 服务配置
├── requirements.txt                    # Python 依赖
├── Dockerfile                          # GPU 版（内置模型）
├── Dockerfile.cpu                      # CPU 版（内置模型）
├── build.sh                            # 镜像构建脚本
└── .dockerignore
```

## 端口

| 端口 | 协议 | 用途 |
|------|------|------|
| 8004 | REST | 健康检查 + 调试接口 |
| 8005 | gRPC | 推理服务（Embedding + Reranker） |
| 8006 | HTTP | Prometheus /metrics |

## 技术栈

| 组件 | 选型 |
|------|------|
| Embedding 模型 | BAAI/bge-m3（1024 维） |
| Reranker 模型 | BAAI/bge-reranker-v2-m3 |
| Web 框架 | FastAPI + uvicorn |
| gRPC | grpcio + grpcio-tools |
| 深度学习 | PyTorch + sentence-transformers + FlagEmbedding |
| 监控 | prometheus-client |
| 模型下载 | ModelScope（国内） / HuggingFace Hub |

## 快速开始

### 1. 安装依赖

```bash
cd inference-service
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 下载模型

```bash
# 从 ModelScope 下载（推荐，国内速度快）
python models/download.py

# 从 HuggingFace 下载
python models/download.py --source huggingface

# 仅下载 Embedding 模型
python models/download.py --model embedding
```

默认下载到 `~/.cache/modelscope/`，可通过 `--cache-dir` 指定路径。

### 3. 启动服务

```bash
python -m app.main
```

启动日志：
```
Loading embedding model: BAAI/bge-m3 on cpu
Loading reranker model: BAAI/bge-reranker-v2-m3 on cpu
All models loaded successfully
Warmup completed
gRPC server started on port 8005
Uvicorn running on http://0.0.0.0:8004
Prometheus metrics server started on port 8006
```

### 4. 验证

```bash
# 健康检查
curl http://127.0.0.1:8004/api/v1/health

# Embedding 测试
curl -X POST http://127.0.0.1:8004/api/v1/debug/embed \
  -H "Content-Type: application/json" \
  -d '{"texts": ["你好世界", "微服务架构"]}'

# Reranker 测试
curl -X POST http://127.0.0.1:8004/api/v1/debug/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "微服务架构",
    "documents": [
      "微服务是一种软件架构风格",
      "今天天气不错",
      "微服务使用 Docker 和 Kubernetes"
    ],
    "top_k": 3
  }'
```

## API 接口

### REST 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/health` | 健康检查（含模型加载状态、GPU 信息） |
| GET | `/api/v1/ready` | 就绪探针（K8s readinessProbe） |
| POST | `/api/v1/debug/embed` | Embedding 调试（JSON 输入输出） |
| POST | `/api/v1/debug/rerank` | Reranker 调试（JSON 输入输出） |

### gRPC 接口

```protobuf
service InferenceService {
  rpc Embed(EmbeddingRequest) returns (EmbeddingResponse);
  rpc EmbedBatch(EmbeddingRequest) returns (EmbeddingResponse);
  rpc Rerank(RerankRequest) returns (RerankResponse);
  rpc RerankBatch(RerankRequest) returns (RerankResponse);
}
```

### 健康检查响应示例

```json
{
  "status": "healthy",
  "device": "cpu",
  "embedding_model_loaded": true,
  "embedding_model_name": "BAAI/bge-m3",
  "reranker_model_loaded": true,
  "reranker_model_name": "BAAI/bge-reranker-v2-m3"
}
```

GPU 环境下额外返回 `gpu_name`、`gpu_memory_allocated_mb`、`gpu_memory_total_mb`。

### Embedding 请求/响应

```bash
# 请求
curl -X POST http://127.0.0.1:8004/api/v1/debug/embed \
  -H "Content-Type: application/json" \
  -d '{"texts": ["你好世界"]}'

# 响应
{
  "results": [
    {
      "index": 0,
      "vector": [0.012, -0.034, ...],  # 1024 维向量
      "dimension": 1024
    }
  ]
}
```

### Reranker 请求/响应

```bash
# 请求
curl -X POST http://127.0.0.1:8004/api/v1/debug/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "微服务",
    "documents": ["微服务架构设计", "天气不错"],
    "top_k": 2
  }'

# 响应
{
  "results": [
    {"index": 0, "score": 0.98, "document": "微服务架构设计"},
    {"index": 1, "score": 0.0001, "document": "天气不错"}
  ]
}
```

> **注意**：`/debug/*` 调试接口仅用于开发环境，生产环境应通过配置关闭或限制 IP 访问。

## 配置

### 环境变量（推荐）

所有配置项支持通过 `INF_` 前缀的环境变量覆盖：

```bash
# 模型路径（优先级最高）
export INF_EMBEDDING__MODEL_PATH=/path/to/bge-m3
export INF_RERANKER__MODEL_PATH=/path/to/bge-reranker-v2-m3

# ModelScope 缓存目录（自动解析模型路径）
export INF_MODELSCOPE_CACHE=/opt/models

# 设备
export INF_EMBEDDING__DEVICE=cuda
export INF_RERANKER__DEVICE=cuda

# 端口
export INF_REST_PORT=8004
export INF_GRPC_PORT=8005
export INF_METRICS_PORT=8006
```

### 模型加载优先级

`ModelManager` 按以下顺序解析模型路径：

1. `settings.embedding.model_path`（环境变量 `INF_EMBEDDING__MODEL_PATH`）
2. `{INF_MODELSCOPE_CACHE}/{model_name}`（若目录存在）
3. `model_name` 原始值（从 HuggingFace Hub 下载）

## Docker 部署

### 方式一：开发环境（volume 挂载）

模型从主机加载，镜像小、构建快：

```bash
# 确保本地已下载模型
python models/download.py

# 启动（模型从主机 ~/.cache/modelscope 只读挂载）
docker compose -f ../infra/docker-compose.yml -f ../infra/docker-compose.dev.yml up inference-service
```

### 方式二：生产镜像（模型内置）

模型在 docker build 时下载，镜像自包含、无运行时网络依赖：

```bash
# CPU 版
./build.sh

# GPU 版
./build.sh --gpu

# 如需代理
./build.sh --build-arg HTTP_PROXY=http://proxy:port

# 运行
docker run -p 8004:8004 -p 8005:8005 agent-platform/inference-service:latest
```

**镜像构建流程：**

```
阶段1 (model-downloader)          阶段2 (runtime)
┌─────────────────────┐          ┌─────────────────────┐
│ pip install modelscope│          │ pip install -r reqs  │
│ 下载 BGE-M3          │  COPY    │ COPY app/ config/   │
│ 下载 BGE-Reranker    │ ──────→  │ COPY --from=...      │
│ 模型 → /opt/models   │  模型    │ ENV MODEL_CACHE=...  │
│ (构建时，仅一次)      │          │ python -m app.main   │
└─────────────────────┘          └─────────────────────┘
```

### 手动构建（跳过模型下载）

```bash
# 先下载模型到本地 models/ 目录
python models/download.py --cache-dir ./models

# 构建时传入本地模型目录
docker build -f Dockerfile.cpu \
  --build-arg MODEL_CACHE=/app/models \
  -t inference-service .
```

## Prometheus 指标

| 指标名 | 类型 | 标签 | 说明 |
|--------|------|------|------|
| `inference_embed_requests_total` | Counter | device | Embedding 请求总数 |
| `inference_embed_latency_seconds` | Histogram | device | Embedding 延迟分布 |
| `inference_rerank_requests_total` | Counter | device | Rerank 请求总数 |
| `inference_rerank_latency_seconds` | Histogram | device | Rerank 延迟分布 |
| `inference_gpu_memory_used_bytes` | Gauge | — | GPU 显存使用量 |
| `inference_gpu_memory_total_bytes` | Gauge | — | GPU 显存总量 |

访问：`http://localhost:8006/metrics`

**示例输出：**
```
# HELP inference_embed_requests_total Total embedding requests
# TYPE inference_embed_requests_total counter
inference_embed_requests_total{device="cpu"} 2.0

# HELP inference_embed_latency_seconds Embedding latency
# TYPE inference_embed_latency_seconds histogram
inference_embed_latency_seconds_bucket{device="cpu",le="0.01"} 0.0
inference_embed_latency_seconds_bucket{device="cpu",le="0.025"} 0.0
inference_embed_latency_seconds_bucket{device="cpu",le="0.05"} 0.0
inference_embed_latency_seconds_bucket{device="cpu",le="0.1"} 1.0
inference_embed_latency_seconds_bucket{device="cpu",le="0.25"} 2.0
inference_embed_latency_seconds_bucket{device="cpu",le="0.5"} 2.0
inference_embed_latency_seconds_bucket{device="cpu",le="1.0"} 2.0
inference_embed_latency_seconds_bucket{device="cpu",le="2.0"} 2.0
inference_embed_latency_seconds_bucket{device="cpu",le="5.0"} 2.0
inference_embed_latency_seconds_bucket{device="cpu",le="+Inf"} 2.0
inference_embed_latency_seconds_count{device="cpu"} 2.0
inference_embed_latency_seconds_sum{device="cpu"} 0.312

# HELP inference_rerank_requests_total Total rerank requests
# TYPE inference_rerank_requests_total counter
inference_rerank_requests_total{device="cpu"} 1.0

# HELP inference_rerank_latency_seconds Rerank latency
# TYPE inference_rerank_latency_seconds histogram
inference_rerank_latency_seconds_bucket{device="cpu",le="0.01"} 0.0
inference_rerank_latency_seconds_bucket{device="cpu",le="0.025"} 0.0
inference_rerank_latency_seconds_bucket{device="cpu",le="0.05"} 0.0
inference_rerank_latency_seconds_bucket{device="cpu",le="0.1"} 0.0
inference_rerank_latency_seconds_bucket{device="cpu",le="0.25"} 0.0
inference_rerank_latency_seconds_bucket{device="cpu",le="0.5"} 0.0
inference_rerank_latency_seconds_bucket{device="cpu",le="1.0"} 1.0
inference_rerank_latency_seconds_bucket{device="cpu",le="2.0"} 1.0
inference_rerank_latency_seconds_bucket{device="cpu",le="+Inf"} 1.0
inference_rerank_latency_seconds_count{device="cpu"} 1.0
inference_rerank_latency_seconds_sum{device="cpu"} 0.835
```

**gRPC 接口测试脚本：**

```bash
# 确保服务已启动，然后运行
python scripts/test_grpc.py

# 测试全部 gRPC 接口
python scripts/test_grpc.py --all

# 仅测试 Embedding 接口
python scripts/test_grpc.py --embed

# 仅测试 Reranker 接口
python scripts/test_grpc.py --rerank
```

## 架构要点

### 单 Worker + 线程池

推理服务使用 `uvicorn workers=1`，模型只加载一份，避免 GPU 显存翻倍。并发能力通过线程池实现：

```
请求 → asyncio event loop → ThreadPoolExecutor → 模型推理（GPU/CPU）
                              (embed: 4 threads)
                              (rerank: 4 threads)
```

### 异步非阻塞

`Embedder.embed()` 和 `Reranker.rerank()` 将同步模型推理放到 `run_in_executor` 中执行，避免阻塞 asyncio 事件循环。

### 启动预热

服务启动时自动执行一次 Embedding + Reranker 推理预热，避免首次请求延迟过高。

### GPU 优化（GPU 版）

- 单进程运行（`workers=1`），模型仅加载一份
- 定期清理 GPU 缓存（可配间隔，默认 5 分钟）
- 支持 `memory_fraction` 限制显存使用比例
- 支持模型热切换（`--build-arg MODEL_HOT_SWAP=true`，v0.3 实现）

### 优雅关闭

```
SIGTERM → draining=true → 健康检查返回 503 → 等待 30s → 关闭 gRPC/REST
```

K8s 配合 `preStop` hook 实现零中断滚动更新。

## 故障排查

### 模型加载失败

```bash
# 检查模型文件是否存在
ls ~/.cache/modelscope/BAAI/bge-m3/
ls ~/.cache/modelscope/BAAI/bge-reranker-v2-m3/

# 手动重新下载
python models/download.py --source modelscope
```

### 显存不足（OOM）

```bash
# 减小批处理大小
export INF_EMBEDDING__MAX_BATCH_SIZE=32
export INF_RERANKER__MAX_BATCH_SIZE=16

# 限制显存使用比例
export INF_GPU_MEMORY_FRACTION=0.5
```

### 端口冲突

```bash
export INF_REST_PORT=18004
export INF_GRPC_PORT=18005
export INF_METRICS_PORT=18006
```

### 验证模型来源

```bash
# 启动日志中查看模型加载路径
python -m app.main 2>&1 | grep "Using\|Loading"

# 预期输出:
# Using ModelScope cached model: /Users/.../BAAI/bge-m3    ← 本地加载
# Loading embedding model: .../bge-m3 on cpu
```
