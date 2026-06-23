from prometheus_client import Counter, Histogram, Gauge

embed_counter = Counter(
    "inference_embed_requests_total",
    "Total embedding requests",
    ["device"],
)

embed_latency = Histogram(
    "inference_embed_latency_seconds",
    "Embedding latency",
    ["device"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

rerank_counter = Counter(
    "inference_rerank_requests_total",
    "Total rerank requests",
    ["device"],
)

rerank_latency = Histogram(
    "inference_rerank_latency_seconds",
    "Rerank latency",
    ["device"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

gpu_memory_used = Gauge(
    "inference_gpu_memory_used_bytes",
    "GPU memory used",
)

gpu_memory_total = Gauge(
    "inference_gpu_memory_total_bytes",
    "GPU memory total",
)
