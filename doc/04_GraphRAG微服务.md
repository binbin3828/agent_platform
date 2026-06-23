# GraphRAG微服务设计 — graphrag-service

## 1. 概述

### 1.1 职责

检索服务，实现多策略改写管道、混合召回(OpenSearch向量+BM25+NebulaGraph图谱)、RRF融合排序、BGE-Reranker精排+LLM兜底、NL2Cypher链路。

### 1.2 技术栈

| 项目      | 选型                           |
| --------- | ------------------------------ |
| 语言      | Python 3.11                    |
| Web框架   | FastAPI + uvicorn              |
| gRPC      | grpcio + grpcio-tools          |
| 向量+BM25 | OpenSearch 2.x (opensearch-py) |
| 知识图谱  | NebulaGraph (nebula3-python)   |
| Reranker  | FlagEmbedding (BGE-Reranker)   |
| LLM       | langchain-openai (DeepSeek)    |

### 1.3 端口

| 端口 | 用途                          |
| ---- | ----------------------------- |
| 8002 | REST API (管理/健康/调试接口) |
| 8003 | gRPC (检索服务)               |

---

## 2. 目录结构

```
graphrag-service/
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── health.py
│   │   ├── admin.py                   # 管理端点(索引管理/Schema管理)
│   │   └── debug.py                   # REST调试接口(与gRPC 1:1镜像)
│   ├── core/
│   │   ├── rewrite/
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # 改写器基类
│   │   │   ├── hyde.py                # HyDE改写
│   │   │   ├── multi_query.py         # Multi-Query改写
│   │   │   ├── step_back.py           # Step-Back改写
│   │   │   └── router.py              # 改写策略路由
│   │   ├── retrieval/
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # 检索器基类
│   │   │   ├── opensearch_retriever.py # OpenSearch向量+BM25检索
│   │   │   ├── nebula_retriever.py     # NebulaGraph图谱检索
│   │   │   └── rrf_fusion.py          # RRF融合排序
│   │   ├── rerank/
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # 精排器基类
│   │   │   ├── bge_reranker.py        # BGE-Reranker精排
│   │   │   └── llm_reranker.py        # LLM兜底精排
│   │   └── nl2cypher/
│   │       ├── __init__.py
│   │       ├── generator.py            # Cypher生成
│   │       ├── corrector.py            # 自动纠错
│   │       ├── few_shot.py             # 动态Few-shot
│   │       └── schema.py              # NebulaGraph Schema约束
│   ├── clients/
│   │   └── inference_client.py         # 推理服务gRPC客户端
│   ├── grpc_server/
│   │   ├── __init__.py
│   │   └── retrieval_servicer.py       # gRPC服务实现
│   ├── models/
│   │   ├── document.py                 # 文档模型
│   │   └── schema.py                   # 图谱Schema模型
│   └── config/
│       └── settings.py
├── config.yaml
├── Dockerfile
└── requirements.txt
```

---

## 3. 配置文件

### 3.1 config.yaml

```yaml
service:
  name: graphrag-service
  host: 0.0.0.0
  rest_port: 8002
  grpc_port: 8003

llm:
  provider: deepseek
  model: deepseek-v4-pro
  api_key: ${DEEPSEEK_API_KEY}
  base_url: https://api.deepseek.com
  temperature: 0.1
  max_tokens: 2048

opensearch:
  hosts:
    - ${OPENSEARCH_HOST:http://localhost:9200}
  auth:
    username: ${OPENSEARCH_USER:admin}
    password: ${OPENSEARCH_PASS:admin}
  index_name: knowledge_base
  vector_dimension: 1024              # BGE-M3向量维度
  bm25_field: content
  vector_field: embedding

nebula:
  hosts:
    - ${NEBULA_HOST:localhost}:9669
  user: ${NEBULA_USER:root}
  password: ${NEBULA_PASSWORD:nebula}
  space: knowledge_graph
  max_hops: 2                          # 图谱遍历最大跳数

inference:
  host: ${INFERENCE_HOST:localhost}
  grpc_port: 8005
  timeout: 5

rewrite:
  default_strategy: auto               # auto/hyde/multi_query/step_back/none
  hyde:
    enabled: true
    max_tokens: 256
  multi_query:
    enabled: true
    num_queries: 3                     # 生成几个改写查询
  step_back:
    enabled: true

retrieval:
  top_k: 10                           # 每路召回数量
  rrf_k: 60                           # RRF参数k
  min_score: 0.3                      # 最低分数阈值

rerank:
  bge_reranker:
    enabled: true
    model: BAAI/bge-reranker-v2-m3
    top_k: 5
    batch_size: 32
  llm_reranker:
    enabled: true                      # LLM兜底精排
    threshold: 0.5                     # Reranker最高分低于此值时启用LLM

nl2cypher:
  max_retries: 3
  few_shot_examples: 5                 # 动态Few-shot数量
  schema_strict: true                  # Schema严格约束
```

---

## 4. 改写管道

### 4.1 改写器基类

```python
# app/core/rewrite/base.py

from abc import ABC, abstractmethod

class BaseRewriter(ABC):
    @abstractmethod
    async def rewrite(self, query: str) -> list[str]:
        """返回改写后的查询列表。原始查询始终包含在返回结果中。"""
        pass
```

### 4.2 HyDE改写

```python
# app/core/rewrite/hyde.py

class HyDERewriter(BaseRewriter):
    async def rewrite(self, query: str) -> list[str]:
        prompt = f"""请针对以下问题给出一个详细的专业回答。
不需要完全正确，但要包含相关专业术语和概念。

问题: {query}"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        hypothetical_answer = result.content.strip()

        # 用假答案作为检索query，同时也保留原始query
        return [query, hypothetical_answer]
```

### 4.3 Multi-Query改写

```python
# app/core/rewrite/multi_query.py

class MultiQueryRewriter(BaseRewriter):
    async def rewrite(self, query: str) -> list[str]:
        prompt = f"""你是查询改写专家。请将以下问题改写成{self.num_queries}个不同角度的问题，
以获取更全面的检索结果。每个问题一行，不要编号。

原始问题: {query}"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])

        queries = [q.strip() for q in result.content.strip().split("\n") if q.strip()]
        queries.insert(0, query)  # 保留原始查询
        return queries
```

### 4.4 Step-Back改写

```python
# app/core/rewrite/step_back.py

class StepBackRewriter(BaseRewriter):
    async def rewrite(self, query: str) -> list[str]:
        prompt = f"""你是查询抽象专家。请将以下具体问题抽象为一个更高层次的一般性问题，
以便检索到更广泛的背景知识。

具体问题: {query}

请输出抽象后的问题，不要解释。"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        step_back_query = result.content.strip()

        return [query, step_back_query]
```

### 4.5 改写策略路由

```python
# app/core/rewrite/router.py

STRATEGY_MAP = {
    "hyde": HyDERewriter,
    "multi_query": MultiQueryRewriter,
    "step_back": StepBackRewriter,
    "none": None,
}

INTENT_STRATEGY_MAP = {
    "factual_query": "hyde",
    "analytical_query": "multi_query",
    "broad_exploration": "step_back",
    "graph_navigation": "none",
    "casual_chat": "none",
}

class RewriteRouter:
    def get_strategy(self, intent: str, explicit_strategy: str = "auto") -> str:
        if explicit_strategy != "auto":
            return explicit_strategy
        return INTENT_STRATEGY_MAP.get(intent, "multi_query")

    async def rewrite(self, query: str, strategy: str) -> list[str]:
        if strategy == "none":
            return [query]

        rewriter_class = STRATEGY_MAP.get(strategy)
        if not rewriter_class:
            return [query]

        rewriter = rewriter_class()
        return await rewriter.rewrite(query)
```

---

## 5. 混合召回

### 5.1 OpenSearch检索器（向量+BM25统一）

```python
# app/core/retrieval/opensearch_retriever.py

from opensearchpy import AsyncOpenSearch
from opensearchpy.helpers import async_search

class OpenSearchRetriever:
    def __init__(self, client: AsyncOpenSearch, index_name: str,
                 vector_field: str, bm25_field: str, vector_dim: int):
        self.client = client
        self.index_name = index_name
        self.vector_field = vector_field
        self.bm25_field = bm25_field
        self.vector_dim = vector_dim

    async def vector_search(self, query_vector: list[float], top_k: int = 10) -> list[dict]:
        body = {
            "size": top_k,
            "query": {
                "knn": {
                    self.vector_field: {
                        "vector": query_vector,
                        "k": top_k,
                    }
                }
            },
            "_source": {"excludes": [self.vector_field]},
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return self._parse_hits(resp)

    async def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        body = {
            "size": top_k,
            "query": {
                "match": {
                    self.bm25_field: {
                        "query": query,
                        "operator": "or",
                    }
                }
            },
        }
        resp = await self.client.search(index=self.index_name, body=body)
        return self._parse_hits(resp)

    async def hybrid_search(self, query: str, query_vector: list[float],
                            top_k: int = 10) -> tuple[list[dict], list[dict]]:
        """并行执行向量检索和BM25检索，返回两路结果"""
        vector_task = self.vector_search(query_vector, top_k)
        bm25_task = self.bm25_search(query, top_k)
        vector_results, bm25_results = await asyncio.gather(vector_task, bm25_task)
        return vector_results, bm25_results

    def _parse_hits(self, resp: dict) -> list[dict]:
        results = []
        for hit in resp["hits"]["hits"]:
            results.append({
                "doc_id": hit["_id"],
                "content": hit["_source"].get(self.bm25_field, ""),
                "source": "opensearch",
                "score": hit["_score"],
                "metadata": {k: v for k, v in hit["_source"].items()
                             if k not in [self.bm25_field, self.vector_field]},
            })
        return results
```

### 5.2 NebulaGraph图谱检索器

```python
# app/core/retrieval/nebula_retriever.py

from nebula3-python import NebulaClient

class NebulaRetriever:
    def __init__(self, client: NebulaClient, space: str, max_hops: int = 2):
        self.client = client
        self.space = space
        self.max_hops = max_hops

    async def search_by_entities(self, entities: list[str], top_k: int = 10) -> list[dict]:
        """根据实体名称在图谱中查找关联节点和关系"""
        results = []
        for entity in entities:
            nquery = (
                f"GO {self.max_hops} STEPS FROM \"{entity}\" OVER * "
                f"YIELD properties($$.vertex).name AS name, "
                f"properties(edge).type AS rel_type, "
                f"properties($$.vertex).description AS desc"
            )
            resp = self.client.execute(nquery)
            if resp.is_succeeded():
                for row in resp.rows():
                    results.append({
                        "doc_id": f"nebula-{entity}-{row['name']}",
                        "content": f"{entity} --[{row['rel_type']}]--> {row['name']}: {row['desc']}",
                        "source": "nebula",
                        "score": 1.0 / (1 + results.__len__()),  # 简单衰减
                        "metadata": {"entity": entity, "relation": row["rel_type"]},
                    })
        return results[:top_k]
```

### 5.3 RRF融合排序

```python
# app/core/retrieval/rrf_fusion.py

class RRFFusion:
    def __init__(self, k: int = 60):
        self.k = k  # RRF参数，防止排名靠前的结果权重过大

    def fuse(self, result_lists: list[list[dict]]) -> list[dict]:
        """
        多路召回结果RRF融合

        RRF公式: score(d) = sum(1 / (k + rank_i(d)))  对每路检索
        """
        doc_scores: dict[str, float] = {}
        doc_data: dict[str, dict] = {}

        for results in result_lists:
            for rank, doc in enumerate(results, start=1):
                doc_id = doc["doc_id"]
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0.0
                    doc_data[doc_id] = doc
                doc_scores[doc_id] += 1.0 / (self.k + rank)

        # 按RRF分数降序排列
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for doc_id, score in sorted_docs:
            doc = doc_data[doc_id].copy()
            doc["rrf_score"] = score
            results.append(doc)

        return results
```

---

## 6. 精排

### 6.1 BGE-Reranker精排

```python
# app/core/rerank/bge_reranker.py

from app.clients.inference_client import InferenceClient

class BGEReranker:
    def __init__(self, inference_client: InferenceClient, top_k: int = 5):
        self.client = inference_client
        self.top_k = top_k

    async def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        """调用推理服务的Reranker"""
        doc_texts = [d["content"] for d in documents]

        response = await self.client.rerank(
            query=query,
            documents=doc_texts,
            top_k=self.top_k,
        )

        reranked = []
        for result in response.results:
            idx = result.index
            doc = documents[idx].copy()
            doc["rerank_score"] = result.score
            reranked.append(doc)

        return reranked
```

### 6.2 LLM兜底精排

```python
# app/core/rerank/llm_reranker.py

class LLMReranker:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    async def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        """当BGE-Reranker最高分低于阈值时，用LLM重新评估"""
        if not documents:
            return documents

        if documents[0].get("rerank_score", 0) >= self.threshold:
            return documents  # Reranker分数够高，不需要LLM兜底

        docs_text = "\n".join(
            f"[{i}] {d['content'][:200]}" for i, d in enumerate(documents)
        )

        prompt = f"""请评估以下文档与查询的相关性，输出最相关的5个文档编号和分数(0-1)。

查询: {query}

文档:
{docs_text}

输出格式: 每行一个，编号:分数，如 0:0.9"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])

        reranked = []
        for line in result.content.strip().split("\n"):
            try:
                idx_str, score_str = line.strip().split(":")
                idx = int(idx_str.strip())
                score = float(score_str.strip())
                doc = documents[idx].copy()
                doc["rerank_score"] = score
                reranked.append(doc)
            except (ValueError, IndexError):
                continue

        reranked.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return reranked if reranked else documents
```

---

## 7. NL2Cypher链路

### 7.1 Schema约束

```python
# app/core/nl2cypher/schema.py

# NebulaGraph Schema定义 (三层本体约束)
ONTOLOGY_SCHEMA = {
    "vertex_types": [
        "Service",       # 微服务
        "Database",      # 数据库
        "Person",        # 人员
        "Department",    # 部门
        "Incident",      # 故障
        "Solution",      # 解决方案
    ],
    "edge_types": {
        "depends_on":    {"src": "Service", "dst": "Service"},
        "connects_to":   {"src": "Service", "dst": "Database"},
        "belongs_to":    {"src": "Person", "dst": "Department"},
        "caused_by":     {"src": "Incident", "dst": "Service"},
        "resolved_by":   {"src": "Incident", "dst": "Solution"},
        "owns":          {"src": "Department", "dst": "Service"},
        "monitors":      {"src": "Person", "dst": "Service"},
    },
    "vertex_properties": {
        "Service": ["name", "language", "team", "status", "cpu_usage", "memory_usage"],
        "Database": ["name", "type", "connections", "max_connections", "status"],
        "Incident": ["id", "title", "severity", "created_at", "status"],
        "Solution": ["id", "description", "applied_at"],
    },
}

def get_schema_prompt() -> str:
    """生成Schema约束提示词"""
    lines = ["图空间Schema:"]

    lines.append("\n顶点类型:")
    for vt in ONTOLOGY_SCHEMA["vertex_types"]:
        props = ONTOLOGY_SCHEMA["vertex_properties"].get(vt, [])
        lines.append(f"  {vt}({', '.join(props)})")

    lines.append("\n边类型:")
    for et, info in ONTOLOGY_SCHEMA["edge_types"].items():
        lines.append(f"  {info['src']} -[{et}]-> {info['dst']}")

    return "\n".join(lines)
```

### 7.2 Cypher生成

```python
# app/core/nl2cypher/generator.py

class NL2CypherGenerator:
    async def generate(self, natural_language: str, few_shots: list[dict]) -> str:
        schema_prompt = get_schema_prompt()
        few_shot_text = self._format_few_shots(few_shots)

        prompt = f"""你是Cypher查询生成专家。将自然语言转换为NebulaGraph Cypher查询。

规则:
1. 只生成nGQL兼容的Cypher，不要解释
2. 严格遵守Schema，不要使用不存在的顶点/边类型
3. 只生成只读查询(MATCH/GO/YIELD)，禁止写入(INSERT/DELETE/UPDATE)
4. 使用LIMIT限制返回数量

{schema_prompt}

示例:
{few_shot_text}

自然语言: {natural_language}

Cypher:"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        cypher = self._clean_cypher(result.content)
        return cypher

    def _clean_cypher(self, raw: str) -> str:
        """清洗模型输出，去除markdown标记"""
        cypher = raw.strip()
        cypher = re.sub(r'^```(?:cypher|nGQL)?\s*', '', cypher)
        cypher = re.sub(r'\s*```$', '', cypher)
        return cypher.strip()

    def _format_few_shots(self, shots: list[dict]) -> str:
        lines = []
        for s in shots:
            lines.append(f"问题: {s['question']}")
            lines.append(f"Cypher: {s['cypher']}")
            lines.append("")
        return "\n".join(lines)
```

### 7.3 自动纠错

```python
# app/core/nl2cypher/corrector.py

class CypherCorrector:
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries

    async def execute_with_correction(
        self, cypher: str, natural_language: str, few_shots: list[dict]
    ) -> tuple[str, str, bool, list[str]]:
        """
        执行Cypher，失败则自动纠错
        返回: (最终cypher, 查询结果, 是否成功, 纠错日志)
        """
        correction_log = []
        current_cypher = cypher

        for attempt in range(self.max_retries + 1):
            # 安全校验: 只允许只读操作
            if not self._is_readonly(current_cypher):
                correction_log.append(f"安全拦截: 检测到写入操作")
                return current_cypher, "", False, correction_log

            # 执行Cypher
            result, error = await self._execute_cypher(current_cypher)

            if error is None:
                return current_cypher, result, True, correction_log

            # 执行失败，纠错
            correction_log.append(f"第{attempt+1}次执行失败: {error}")

            if attempt < self.max_retries:
                current_cypher = await self._correct(
                    current_cypher, error, natural_language, few_shots
                )
                correction_log.append(f"纠错后: {current_cypher}")

        return current_cypher, result or "", False, correction_log

    def _is_readonly(self, cypher: str) -> bool:
        """安全校验: 只允许只读操作"""
        forbidden = ["INSERT", "DELETE", "UPDATE", "DROP", "CREATE", "ALTER"]
        upper = cypher.upper()
        return not any(kw in upper for kw in forbidden)

    async def _correct(self, cypher: str, error: str,
                       natural_language: str, few_shots: list[dict]) -> str:
        schema_prompt = get_schema_prompt()
        prompt = f"""Cypher执行出错，请修正。

Schema:
{schema_prompt}

原始问题: {natural_language}
错误Cypher: {cypher}
错误信息: {error}

请输出修正后的Cypher，不要解释。"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        return self._clean_cypher(result.content)
```

### 7.4 动态Few-shot

```python
# app/core/nl2cypher/few_shot.py

class DynamicFewShot:
    """根据查询语义动态选择最相似的示例"""

    def __init__(self, examples: list[dict], inference_client: InferenceClient):
        self.examples = examples
        self.client = inference_client
        self.example_embeddings: list[list[float]] = []
        self._initialized = False

    async def initialize(self):
        """预计算所有示例的Embedding"""
        texts = [e["question"] for e in self.examples]
        resp = await self.client.embed(texts)
        self.example_embeddings = [r.vector for r in resp.results]
        self._initialized = True

    async def select(self, query: str, top_k: int = 5) -> list[dict]:
        """选择与查询最相似的示例"""
        if not self._initialized:
            await self.initialize()

        resp = await self.client.embed([query])
        query_vec = resp.results[0].vector

        # 余弦相似度
        scores = []
        for i, emb in enumerate(self.example_embeddings):
            sim = self._cosine_similarity(query_vec, emb)
            scores.append((i, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [self.examples[i] for i, _ in scores[:top_k]]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        return dot / (norm_a * norm_b + 1e-8)
```

---

## 8. gRPC服务实现

```python
# app/grpc_server/retrieval_servicer.py

import grpc
import retrieval_pb2 as pb
import retrieval_pb2_grpc as pb_grpc
from app.core.rewrite.router import RewriteRouter
from app.core.retrieval.opensearch_retriever import OpenSearchRetriever
from app.core.retrieval.nebula_retriever import NebulaRetriever
from app.core.retrieval.rrf_fusion import RRFFusion
from app.core.rerank.bge_reranker import BGEReranker
from app.core.rerank.llm_reranker import LLMReranker
from app.core.nl2cypher.generator import NL2CypherGenerator
from app.core.nl2cypher.corrector import CypherCorrector

class RetrievalServicer(pb_grpc.RetrievalServiceServicer):
    def __init__(self):
        self.rewrite_router = RewriteRouter()
        self.os_retriever = OpenSearchRetriever(...)
        self.nebula_retriever = NebulaRetriever(...)
        self.rrf_fusion = RRFFusion(k=60)
        self.bge_reranker = BGEReranker(...)
        self.llm_reranker = LLMReranker(threshold=0.5)
        self.nl2cypher_gen = NL2CypherGenerator()
        self.cypher_corrector = CypherCorrector(max_retries=3)

    async def Retrieve(self, request: pb.RetrieveRequest, context) -> pb.RetrieveResponse:
        try:
            # 1. 改写
            queries = await self.rewrite_router.rewrite(
                request.query, request.rewrite_strategy or "auto"
            )

            # 2. 多路召回
            all_results = []
            for q in queries:
                # 2a. Embedding向量化
                embed_resp = await self.inference_client.embed([q])
                query_vector = embed_resp.results[0].vector

                # 2b. OpenSearch混合检索(向量+BM25)
                vector_results, bm25_results = await self.os_retriever.hybrid_search(
                    q, query_vector, top_k=request.top_k or 10
                )
                all_results.append(vector_results)
                all_results.append(bm25_results)

            # 2c. NebulaGraph图谱检索
            if request.enable_graph:
                entities = self._extract_entities(request.query)
                graph_results = await self.nebula_retriever.search_by_entities(entities)
                all_results.append(graph_results)

            # 3. RRF融合
            fused = self.rrf_fusion.fuse(all_results)

            # 4. 精排
            if request.enable_rerank:
                fused = await self.bge_reranker.rerank(request.query, fused)
                fused = await self.llm_reranker.rerank(request.query, fused)

            # 5. 构建响应
            docs = []
            for doc in fused[:request.top_k or 10]:
                docs.append(pb.RetrievedDocument(
                    doc_id=doc["doc_id"],
                    content=doc["content"],
                    source=doc["source"],
                    score=doc.get("score", 0),
                    rerank_score=doc.get("rerank_score", 0),
                ))

            return pb.RetrieveResponse(
                documents=docs,
                rewritten_query=queries[0] if len(queries) == 1 else queries[0],
            )

        except Exception as e:
            return pb.RetrieveResponse(
                error=pb.common.ErrorDetail(code=30001, message=str(e))
            )

    async def NL2Cypher(self, request: pb.NL2CypherRequest, context) -> pb.NL2CypherResponse:
        try:
            # 1. 动态Few-shot
            few_shots = await self.few_shot.select(request.natural_language)

            # 2. 生成Cypher
            cypher = await self.nl2cypher_gen.generate(request.natural_language, few_shots)

            # 3. 带纠错的执行
            final_cypher, result, is_valid, correction_log = \
                await self.cypher_corrector.execute_with_correction(
                    cypher, request.natural_language, few_shots
                )

            return pb.NL2CypherResponse(
                cypher=final_cypher,
                query_result=result,
                is_valid=is_valid,
                correction_log=correction_log,
            )

        except Exception as e:
            return pb.NL2CypherResponse(
                error=pb.common.ErrorDetail(code=30002, message=str(e))
            )
```

---

## 9. OpenSearch索引设计

### 9.1 索引Mapping

```json
PUT /knowledge_base
{
  "settings": {
    "number_of_shards": 3,
    "number_of_replicas": 1,
    "index.knn": true,
    "index.knn.space_type": "cosinesimil"
  },
  "mappings": {
    "properties": {
      "content": {
        "type": "text",
        "analyzer": "ik_max_word",
        "search_analyzer": "ik_smart"
      },
      "embedding": {
        "type": "knn_vector",
        "dimension": 1024,
        "method": {
          "name": "hnsw",
          "space_type": "cosinesimil",
          "engine": "nmslib",
          "parameters": {
            "ef_construction": 256,
            "m": 16
          }
        }
      },
      "title": {
        "type": "text",
        "analyzer": "ik_max_word"
      },
      "source_type": {
        "type": "keyword"
      },
      "doc_type": {
        "type": "keyword"
      },
      "created_at": {
        "type": "date"
      },
      "metadata": {
        "type": "object",
        "dynamic": true
      }
    }
  }
}
```

---

## 10. NebulaGraph Schema设计

```ngql
-- 创建图空间
CREATE SPACE IF NOT EXISTS knowledge_graph(vid_type=FIXED_STRING(256));
USE knowledge_graph;

-- 顶点标签
CREATE TAG IF NOT EXISTS Service(name string, language string, team string, status string);
CREATE TAG IF NOT EXISTS Database(name string, type string, connections int, max_connections int, status string);
CREATE TAG IF NOT EXISTS Person(name string, role string);
CREATE TAG IF NOT EXISTS Department(name string);
CREATE TAG IF NOT EXISTS Incident(id string, title string, severity string, created_at string, status string);
CREATE TAG IF NOT EXISTS Solution(id string, description string, applied_at string);

-- 边类型
CREATE EDGE IF NOT EXISTS depends_on(since string);
CREATE EDGE IF NOT EXISTS connects_to(since string);
CREATE EDGE IF NOT EXISTS belongs_to(since string);
CREATE EDGE IF NOT EXISTS caused_by(detected_at string);
CREATE EDGE IF NOT EXISTS resolved_by(applied_at string);
CREATE EDGE IF NOT EXISTS owns(since string);
CREATE EDGE IF NOT EXISTS monitors(since string);

-- 创建索引(加速查询)
CREATE TAG INDEX IF NOT EXISTS idx_service_name ON Service(name);
CREATE TAG INDEX IF NOT EXISTS idx_database_name ON Database(name);
CREATE TAG INDEX IF NOT EXISTS idx_incident_id ON Incident(id);
```

---

## 11. Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY config.yaml .

EXPOSE 8002 8003

CMD ["python", "-m", "app.main"]
```

### requirements.txt

```
fastapi>=0.110.0
uvicorn>=0.29.0
grpcio>=1.62.0
grpcio-tools>=1.62.0
protobuf>=4.25.0
langchain-openai>=1.3.0
langchain-core>=1.4.0
opensearch-py[async]>=2.5.0
nebula3-python>=3.4.0
pydantic>=2.0.0
pydantic-settings>=2.0.0
redis>=5.0.0
httpx>=0.28.0
python-dotenv>=1.2.0
FlagEmbedding>=1.2.0
```

---

## 12. REST调试接口

gRPC接口不方便用浏览器或curl直接调试，因此在REST端口(8002)上提供1:1镜像的调试接口，请求/响应使用JSON格式。

```python
# app/api/debug.py

from fastapi import APIRouter
from pydantic import BaseModel
from app.core.rewrite.router import RewriteRouter
from app.core.retrieval.opensearch_retriever import OpenSearchRetriever
from app.core.retrieval.nebula_retriever import NebulaRetriever
from app.core.retrieval.rrf_fusion import RRFFusion
from app.core.rerank.bge_reranker import BGEReranker
from app.core.rerank.llm_reranker import LLMReranker
from app.core.nl2cypher.generator import NL2CypherGenerator
from app.core.nl2cypher.corrector import CypherCorrector
from app.clients.inference_client import InferenceClient

router = APIRouter(prefix="/debug", tags=["debug"])


class RetrieveRequest(BaseModel):
    query: str
    rewrite_strategy: str = "auto"
    enable_graph: bool = True
    enable_rerank: bool = True
    top_k: int = 10


class RetrieveResponse(BaseModel):
    documents: list[dict]
    rewritten_queries: list[str]


class RewriteRequest(BaseModel):
    query: str
    strategy: str = "auto"


class RewriteResponse(BaseModel):
    rewritten_queries: list[str]


class NL2CypherDebugRequest(BaseModel):
    natural_language: str


class NL2CypherDebugResponse(BaseModel):
    cypher: str
    query_result: str
    is_valid: bool
    correction_log: list[str]


@router.post("/retrieve", response_model=RetrieveResponse)
async def debug_retrieve(req: RetrieveRequest):
    """调试: 完整检索管道 (改写→召回→融合→精排)"""
    servicer = _get_servicer()

    queries = await servicer.rewrite_router.rewrite(req.query, req.rewrite_strategy)

    all_results = []
    for q in queries:
        embed_resp = await servicer.inference_client.embed([q])
        query_vector = embed_resp.results[0].vector
        vector_results, bm25_results = await servicer.os_retriever.hybrid_search(
            q, query_vector, top_k=req.top_k
        )
        all_results.append(vector_results)
        all_results.append(bm25_results)

    if req.enable_graph:
        entities = _extract_entities(req.query)
        graph_results = await servicer.nebula_retriever.search_by_entities(entities)
        all_results.append(graph_results)

    fused = servicer.rrf_fusion.fuse(all_results)

    if req.enable_rerank:
        fused = await servicer.bge_reranker.rerank(req.query, fused)
        fused = await servicer.llm_reranker.rerank(req.query, fused)

    docs = [{"doc_id": d["doc_id"], "content": d["content"],
             "source": d["source"], "score": d.get("score", 0),
             "rerank_score": d.get("rerank_score", 0)}
            for d in fused[:req.top_k]]

    return RetrieveResponse(documents=docs, rewritten_queries=queries)


@router.post("/rewrite", response_model=RewriteResponse)
async def debug_rewrite(req: RewriteRequest):
    """调试: 单独测试改写策略"""
    router_instance = RewriteRouter()
    queries = await router_instance.rewrite(req.query, req.strategy)
    return RewriteResponse(rewritten_queries=queries)


@router.post("/nl2cypher", response_model=NL2CypherDebugResponse)
async def debug_nl2cypher(req: NL2CypherDebugRequest):
    """调试: NL2Cypher生成+纠错"""
    servicer = _get_servicer()
    few_shots = await servicer.few_shot.select(req.natural_language)
    cypher = await servicer.nl2cypher_gen.generate(req.natural_language, few_shots)
    final_cypher, result, is_valid, correction_log = \
        await servicer.cypher_corrector.execute_with_correction(
            cypher, req.natural_language, few_shots
        )
    return NL2CypherDebugResponse(
        cypher=final_cypher, query_result=result,
        is_valid=is_valid, correction_log=correction_log,
    )


@router.get("/index/stats")
async def debug_index_stats():
    """调试: OpenSearch索引统计"""
    servicer = _get_servicer()
    resp = await servicer.os_retriever.client.count(
        index=servicer.os_retriever.index_name
    )
    return {"total_documents": resp["count"], "index_name": servicer.os_retriever.index_name}
```

### 调试示例

```bash
# 完整检索管道调试
curl -X POST http://localhost:8002/debug/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "微服务依赖关系", "rewrite_strategy": "hyde", "top_k": 5}'

# 单独测试改写
curl -X POST http://localhost:8002/debug/rewrite \
  -H "Content-Type: application/json" \
  -d '{"query": "如何排查数据库连接超时", "strategy": "multi_query"}'

# NL2Cypher调试
curl -X POST http://localhost:8002/debug/nl2cypher \
  -H "Content-Type: application/json" \
  -d '{"natural_language": "查找所有依赖订单服务的微服务"}'

# 索引统计
curl http://localhost:8002/debug/index/stats
```

> **注意**: 调试接口仅用于开发环境，生产环境应通过配置关闭或限制访问。

---

## 13. 主入口

```python
# app/main.py

import asyncio
import grpc
from concurrent import futures
from fastapi import FastAPI
import uvicorn

from app.grpc_server.retrieval_servicer import RetrievalServicer
import retrieval_pb2_grpc as pb_grpc
from app.api import health, admin, debug
from app.config.settings import settings

app = FastAPI(title="GraphRAG Service")
app.include_router(health.router)
app.include_router(admin.router)
app.include_router(debug.router, prefix="/api/v1")

async def serve_grpc():
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=10))
    pb_grpc.add_RetrievalServiceServicer_to_server(RetrievalServicer(), server)
    server.add_insecure_port(f"[::]:{settings.grpc_port}")
    await server.start()
    print(f"gRPC server started on port {settings.grpc_port}")
    await server.wait_for_termination()

async def main():
    # 并行启动REST和gRPC
    grpc_task = asyncio.create_task(serve_grpc())
    config = uvicorn.Config(app, host=settings.host, port=settings.rest_port)
    server = uvicorn.Server(config)
    rest_task = asyncio.create_task(server.serve())
    await asyncio.gather(grpc_task, rest_task)

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 14. 并行改写与检索优化

### 14.1 Multi-Query并行检索

原设计Multi-Query生成3个query后串行检索，优化为并行：

```python
# app/grpc_server/retrieval_servicer.py (更新)

async def Retrieve(self, request: pb.RetrieveRequest, context) -> pb.RetrieveResponse:
    try:
        # 1. 改写
        queries = await self.rewrite_router.rewrite(
            request.query, request.rewrite_strategy or "auto"
        )

        # 2. 多路并行召回 (关键优化: 每个query的检索并行执行)
        async def _retrieve_single_query(q: str):
            all_results = []
            try:
                embed_resp = await self.inference_client.embed([q])
                query_vector = embed_resp.results[0].vector
                vector_results, bm25_results = await self.os_retriever.hybrid_search(
                    q, query_vector, top_k=request.top_k or 10
                )
                all_results.extend([vector_results, bm25_results])
            except Exception as e:
                logger.warning(f"Embedding failed for query '{q}', falling back to BM25: {e}")
                bm25_results = await self.os_retriever.bm25_search(q, top_k=request.top_k or 10)
                all_results.append(bm25_results)
            return all_results

        # 并行执行所有query的检索
        per_query_results = await asyncio.gather(
            *[_retrieve_single_query(q) for q in queries]
        )

        # 展平结果
        all_results = []
        for results in per_query_results:
            all_results.extend(results)

        # 3. NebulaGraph图谱检索 (与文本检索并行)
        if request.enable_graph:
            try:
                entities = self._extract_entities(request.query)
                graph_results = await self.nebula_retriever.search_by_entities(entities)
                all_results.append(graph_results)
            except Exception:
                logger.warning("NebulaGraph unavailable, skipping graph retrieval")

        # 4. RRF融合
        fused = self.rrf_fusion.fuse(all_results)

        # 5. 精排
        if request.enable_rerank:
            fused = await self.bge_reranker.rerank(request.query, fused)
            fused = await self.llm_reranker.rerank(request.query, fused)

        # ... 构建响应 ...
```

---

## 15. RRF可配置权重

### 15.1 加权RRF

原设计三路等权融合，优化为支持可配置权重：

```python
# app/core/retrieval/rrf_fusion.py (更新)

class WeightedRRFFusion:
    def __init__(self, k: int = 60, weights: dict[str, float] | None = None):
        self.k = k
        self.weights = weights or {
            "opensearch_vector": 1.0,
            "opensearch_bm25": 0.8,
            "nebula": 0.6,
        }

    def fuse(self, result_lists: list[list[dict]], source_tags: list[str] | None = None) -> list[dict]:
        """
        加权RRF融合

        WRRF公式: score(d) = sum(w_j / (k + rank_j(d)))  对每路检索j
        """
        doc_scores: dict[str, float] = {}
        doc_data: dict[str, dict] = {}

        for list_idx, results in enumerate(result_lists):
            tag = source_tags[list_idx] if source_tags and list_idx < len(source_tags) else "default"
            weight = self.weights.get(tag, 1.0)

            for rank, doc in enumerate(results, start=1):
                doc_id = doc["doc_id"]
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0.0
                    doc_data[doc_id] = doc
                doc_scores[doc_id] += weight / (self.k + rank)

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for doc_id, score in sorted_docs:
            doc = doc_data[doc_id].copy()
            doc["rrf_score"] = score
            results.append(doc)

        return results
```

### 15.2 权重配置

```yaml
# config.yaml

retrieval:
  top_k: 10
  rrf_k: 60
  min_score: 0.3
  rrf_weights:
    opensearch_vector: 1.0
    opensearch_bm25: 0.8
    nebula: 0.6
```

---

## 16. NebulaGraph异步修复

### 16.1 问题

原`NebulaRetriever.search_by_entities`使用同步`self.client.execute(nquery)`，在async函数中会阻塞事件循环。

### 16.2 修复方案

```python
# app/core/retrieval/nebula_retriever.py (更新)

import asyncio
from functools import partial

class NebulaRetriever:
    def __init__(self, client, space: str, max_hops: int = 2):
        self.client = client
        self.space = space
        self.max_hops = max_hops

    async def search_by_entities(self, entities: list[str], top_k: int = 10) -> list[dict]:
        """根据实体名称在图谱中查找关联节点和关系 (异步版)"""
        loop = asyncio.get_event_loop()
        results = []

        for entity in entities:
            nquery = (
                f"GO {self.max_hops} STEPS FROM \"{entity}\" OVER * "
                f"YIELD properties($$.vertex).name AS name, "
                f"properties(edge).type AS rel_type, "
                f"properties($$.vertex).description AS desc"
            )

            # 将同步调用放到线程池中执行
            resp = await loop.run_in_executor(None, self.client.execute, nquery)

            if resp.is_succeeded():
                for row in resp.rows():
                    results.append({
                        "doc_id": f"nebula-{entity}-{row['name']}",
                        "content": f"{entity} --[{row['rel_type']}]--> {row['name']}: {row['desc']}",
                        "source": "nebula",
                        "score": 1.0 / (1 + len(results)),
                        "metadata": {"entity": entity, "relation": row["rel_type"]},
                    })

        return results[:top_k]
```

---

## 17. 图谱查询缓存

### 17.1 LRU缓存

```python
# app/core/retrieval/nebula_retriever.py (增加缓存)

from functools import lru_cache
import hashlib
import json

class CachedNebulaRetriever(NebulaRetriever):
    def __init__(self, client, space: str, max_hops: int = 2, cache_ttl: int = 300):
        super().__init__(client, space, max_hops)
        self._cache: dict[str, tuple[float, list[dict]]] = {}
        self._cache_ttl = cache_ttl

    async def search_by_entities(self, entities: list[str], top_k: int = 10) -> list[dict]:
        cache_key = hashlib.md5(
            json.dumps(sorted(entities)).encode()
        ).hexdigest()

        now = time.time()
        if cache_key in self._cache:
            cached_time, cached_result = self._cache[cache_key]
            if now - cached_time < self._cache_ttl:
                logger.debug(f"Graph cache hit for entities: {entities}")
                return cached_result[:top_k]

        result = await super().search_by_entities(entities, top_k)
        self._cache[cache_key] = (now, result)

        # 定期清理过期缓存
        if len(self._cache) > 1000:
            self._cache = {
                k: v for k, v in self._cache.items()
                if now - v[0] < self._cache_ttl
            }

        return result
```

---

## 18. NL2Cypher AST级安全校验升级

### 18.1 三层防御

原设计的关键词黑名单可被注释/拼接绕过，升级为三层防御：

```python
# app/core/nl2cypher/corrector.py (更新)

import re

class CypherSecurityValidator:
    ALLOWED_STATEMENTS = {
        "MATCH", "GO", "YIELD", "RETURN", "WHERE",
        "ORDER", "BY", "LIMIT", "WITH", "SKIP",
        "AS", "AND", "OR", "NOT", "IN", "IS",
        "NULL", "TRUE", "FALSE", "DISTINCT",
        "OPTIONAL", "UNWIND", "CASE", "WHEN", "THEN", "ELSE", "END",
    }

    FORBIDDEN_STATEMENTS = {
        "INSERT", "DELETE", "UPDATE", "DROP", "CREATE", "ALTER",
        "REMOVE", "SET", "MERGE", "CALL", "FOREACH",
    }

    @classmethod
    def validate(cls, cypher: str) -> tuple[bool, str]:
        """
        三层安全校验
        返回: (is_safe, reason)
        """

        # 第一层: 去除注释后检测
        cleaned = cls._remove_comments(cypher)

        # 第二层: 正则预检 - 快速拦截明显写入语句
        upper = cleaned.upper().strip()
        for kw in cls.FORBIDDEN_STATEMENTS:
            pattern = r'\b' + kw + r'\b'
            if re.search(pattern, upper):
                return False, f"检测到禁止语句: {kw}"

        # 第三层: 白名单语句类型校验
        # 提取第一个关键词
        first_keyword = upper.split()[0] if upper.split() else ""
        if first_keyword not in {"MATCH", "GO", "WITH", "RETURN", "OPTIONAL"}:
            return False, f"首语句类型不在白名单: {first_keyword}"

        # 额外检查: 禁止多语句 (分号分隔)
        statements = [s.strip() for s in cleaned.split(";") if s.strip()]
        if len(statements) > 1:
            return False, "禁止多语句执行"

        return True, ""

    @staticmethod
    def _remove_comments(cypher: str) -> str:
        """去除SQL/Cypher风格的注释"""
        # 去除 /* ... */ 块注释
        cleaned = re.sub(r'/\*.*?\*/', '', cypher, flags=re.DOTALL)
        # 去除 -- 行注释
        cleaned = re.sub(r'--.*$', '', cleaned, flags=re.MULTILINE)
        # 去除 // 行注释
        cleaned = re.sub(r'//.*$', '', cleaned, flags=re.MULTILINE)
        return cleaned
```

### 18.2 集成到CypherCorrector

```python
# app/core/nl2cypher/corrector.py (更新)

class CypherCorrector:
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self.validator = CypherSecurityValidator()

    async def execute_with_correction(
        self, cypher: str, natural_language: str, few_shots: list[dict]
    ) -> tuple[str, str, bool, list[str]]:
        correction_log = []
        current_cypher = cypher

        for attempt in range(self.max_retries + 1):
            # 安全校验: 使用AST级校验替代原关键词黑名单
            is_safe, reason = self.validator.validate(current_cypher)
            if not is_safe:
                correction_log.append(f"安全拦截: {reason}")
                return current_cypher, "", False, correction_log

            # 执行Cypher
            result, error = await self._execute_cypher(current_cypher)

            if error is None:
                return current_cypher, result, True, correction_log

            correction_log.append(f"第{attempt+1}次执行失败: {error}")

            if attempt < self.max_retries:
                current_cypher = await self._correct(
                    current_cypher, error, natural_language, few_shots
                )
                correction_log.append(f"纠错后: {current_cypher}")

        return current_cypher, result or "", False, correction_log
```

---

## 19. 文档生命周期管理

### 19.1 文档版本控制

```python
# app/models/document.py (更新)

from enum import Enum
from datetime import datetime

class DocumentStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    ARCHIVED = "archived"
    DELETED = "deleted"

class Document(BaseModel):
    doc_id: str
    title: str
    content: str
    source_type: str
    project_id: str
    version: int = 1
    status: DocumentStatus = DocumentStatus.ACTIVE
    parent_doc_id: str | None = None
    uploader_id: str
    upload_time: datetime
    ttl_days: int | None = None
    expires_at: datetime | None = None
    metadata: dict = {}
```

### 19.2 文档管理API

```python
# app/api/admin.py (更新)

@router.post("/documents")
async def upload_document(req: DocumentUploadRequest):
    """文档上传: 创建新版本或新增文档"""

    # 检查是否为更新 (同title同project)
    existing = await _find_existing_document(req.title, req.project_id)
    if existing:
        # 将旧版本标记为superseded
        await _mark_superseded(existing["doc_id"])
        version = existing["version"] + 1
        parent_doc_id = existing["doc_id"]
    else:
        version = 1
        parent_doc_id = None

    # 计算embedding
    vectors = await inference_client.embed([req.content])
    query_vector = vectors.results[0].vector

    # 写入OpenSearch
    doc = {
        "title": req.title,
        "content": req.content,
        "embedding": query_vector,
        "source_type": req.source_type,
        "doc_type": "knowledge",
        "project_id": req.project_id,
        "version": version,
        "status": "active",
        "parent_doc_id": parent_doc_id,
        "uploader_id": req.uploader_id,
        "upload_time": datetime.utcnow().isoformat(),
        "metadata": req.metadata,
    }

    if req.ttl_days:
        expires_at = datetime.utcnow() + timedelta(days=req.ttl_days)
        doc["expires_at"] = expires_at.isoformat()

    resp = await os_client.index(index=f"knowledge_base_{req.project_id}", body=doc)
    return {"doc_id": resp["_id"], "version": version}


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, project_id: str, hard_delete: bool = False):
    """文档删除: 软删除(默认)或硬删除"""
    if hard_delete:
        await os_client.delete(index=f"knowledge_base_{project_id}", id=doc_id)
    else:
        await os_client.update(
            index=f"knowledge_base_{project_id}", id=doc_id,
            body={"doc": {"status": "deleted"}}
        )
    return {"status": "ok"}
```

### 19.3 文档过期自动清理

```python
# app/services/document_lifecycle.py

class DocumentLifecycleService:
    async def cleanup_expired(self, project_id: str):
        """标记过期文档"""
        now = datetime.utcnow().isoformat()
        query = {
            "query": {
                "bool": {
                    "must": [
                        {"term": {"project_id": project_id}},
                        {"term": {"status": "active"}},
                        {"range": {"expires_at": {"lte": now}}},
                    ]
                }
            }
        }

        resp = await self.os_client.search(
            index=f"knowledge_base_{project_id}", body=query, size=1000
        )

        for hit in resp["hits"]["hits"]:
            await self.os_client.update(
                index=f"knowledge_base_{project_id}", id=hit["_id"],
                body={"doc": {"status": "expired"}}
            )
```

---

## 20. 向量索引增量更新

### 20.1 事件驱动更新

```python
# app/services/vector_update_service.py

class VectorUpdateService:
    def __init__(self, os_client, inference_client, rdb):
        self.os_client = os_client
        self.inference_client = inference_client
        self.rdb = rdb

    async def process_update_events(self):
        """消费向量更新事件队列"""
        while True:
            events = self.rdb.xread({"vector:update": "0"}, count=10, block=5000)

            for stream, messages in events:
                for msg_id, data in messages:
                    try:
                        await self._handle_event(data)
                        self.rdb.xack("vector:update", "vector-consumer", msg_id)
                    except Exception as e:
                        logger.error(f"Vector update failed for event {msg_id}: {e}")

    async def _handle_event(self, data: dict):
        event_type = data["event_type"]
        project_id = data["project_id"]
        index_name = f"knowledge_base_{project_id}"

        if event_type == "create":
            vectors = await self.inference_client.embed([data["content"]])
            doc = json.loads(data["document"])
            doc["embedding"] = vectors.results[0].vector
            await self.os_client.index(index=index_name, body=doc, id=data["doc_id"])

        elif event_type == "update":
            vectors = await self.inference_client.embed([data["content"]])
            await self.os_client.update(
                index=index_name, id=data["doc_id"],
                body={"doc": {
                    "content": data["content"],
                    "embedding": vectors.results[0].vector,
                    "version": int(data["version"]),
                }}
            )

        elif event_type == "delete":
            await self.os_client.delete(index=index_name, id=data["doc_id"])

    async def publish_event(self, event_type: str, project_id: str,
                            doc_id: str, content: str = "", document: dict = None):
        """发布向量更新事件"""
        event = {
            "event_type": event_type,
            "project_id": project_id,
            "doc_id": doc_id,
            "content": content,
            "document": json.dumps(document) if document else "",
            "version": str(document.get("version", 1)) if document else "1",
        }
        self.rdb.xadd("vector:update", event, maxlen=10000)
```

### 20.2 批量导入优化

```python
async def bulk_import(self, project_id: str, documents: list[dict], batch_size: int = 500):
    """批量导入文档，优化OpenSearch写入性能"""
    index_name = f"knowledge_base_{project_id}"

    # 临时调大refresh_interval
    await self.os_client.indices.put_settings(
        index=index_name,
        body={"index": {"refresh_interval": "30s"}}
    )

    try:
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]

            # 批量计算embedding
            texts = [d["content"] for d in batch]
            vectors = await self.inference_client.embed(texts)

            # Bulk写入
            actions = []
            for doc, vec in zip(batch, vectors.results):
                doc["embedding"] = vec.vector
                actions.append({"index": {"_index": index_name, "_id": doc.get("doc_id")}})
                actions.append(doc)

            await async_bulk(self.os_client, actions)

    finally:
        # 恢复refresh_interval
        await self.os_client.indices.put_settings(
            index=index_name,
            body={"index": {"refresh_interval": "1s"}}
        )
        # 强制刷新
        await self.os_client.indices.refresh(index=index_name)
```

---

## 21. 图谱Schema在线演进

### 21.1 SchemaRegistry

```python
# app/core/nl2cypher/schema_registry.py

import json
from datetime import datetime

class SchemaRegistry:
    """图谱Schema版本化注册中心"""

    def __init__(self, rdb):
        self.rdb = rdb
        self._cache: dict[str, dict] = {}

    async def get_schema(self, project_id: str) -> dict:
        """获取项目当前Schema"""
        cache_key = f"schema:{project_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        data = self.rdb.get(cache_key)
        if data:
            schema = json.loads(data)
        else:
            schema = ONTOLOGY_SCHEMA  # 默认Schema

        self._cache[cache_key] = schema
        return schema

    async def update_schema(self, project_id: str, new_schema: dict,
                            operator: str, reason: str) -> str:
        """更新项目Schema (版本化)"""
        version_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        # 保存版本历史
        version_entry = {
            "version_id": version_id,
            "project_id": project_id,
            "schema": new_schema,
            "operator": operator,
            "reason": reason,
            "timestamp": timestamp,
        }
        self.rdb.lpush(f"schema:history:{project_id}", json.dumps(version_entry))

        # 更新当前Schema
        self.rdb.set(f"schema:{project_id}", json.dumps(new_schema))

        # 清除缓存
        self._cache.pop(f"schema:{project_id}", None)

        # 通知GraphRAG服务热加载
        await self._notify_schema_change(project_id, version_id)

        return version_id

    async def get_schema_history(self, project_id: str, limit: int = 10) -> list[dict]:
        """查看Schema变更历史"""
        entries = self.rdb.lrange(f"schema:history:{project_id}", 0, limit - 1)
        return [json.loads(e) for e in entries]

    async def rollback_schema(self, project_id: str, version_id: str) -> bool:
        """回滚到指定版本"""
        entries = self.rdb.lrange(f"schema:history:{project_id}", 0, -1)
        for entry in entries:
            data = json.loads(entry)
            if data["version_id"] == version_id:
                await self.update_schema(
                    project_id, data["schema"],
                    operator="system",
                    reason=f"rollback to {version_id}"
                )
                return True
        return False

    async def _notify_schema_change(self, project_id: str, version_id: str):
        """通知GraphRAG服务Schema已变更"""
        self.rdb.publish(
            "schema:change",
            json.dumps({"project_id": project_id, "version_id": version_id})
        )
```

### 21.2 Schema热加载

```python
# app/grpc_server/retrieval_servicer.py (增加Schema热加载)

class RetrievalServicer(pb_grpc.RetrievalServiceServicer):
    def __init__(self):
        # ... 原有初始化 ...
        self.schema_registry = SchemaRegistry(rdb=get_redis())
        self._current_schemas: dict[str, dict] = {}

        # 订阅Schema变更通知
        self._start_schema_watcher()

    def _start_schema_watcher(self):
        """监听Schema变更，热加载"""
        import threading

        def _watcher():
            pubsub = self.rdb.pubsub()
            pubsub.subscribe("schema:change")
            for message in pubsub.listen():
                if message["type"] == "message":
                    data = json.loads(message["data"])
                    project_id = data["project_id"]
                    # 清除缓存的Schema
                    self._current_schemas.pop(project_id, None)
                    logger.info(f"Schema reloaded for project: {project_id}")

        thread = threading.Thread(target=_watcher, daemon=True)
        thread.start()

    async def _get_schema(self, project_id: str) -> dict:
        """获取项目Schema (带缓存)"""
        if project_id not in self._current_schemas:
            self._current_schemas[project_id] = await self.schema_registry.get_schema(project_id)
        return self._current_schemas[project_id]
```

### 21.3 Schema管理API

```
GET    /api/v1/schema/{project_id}              # 获取当前Schema
PUT    /api/v1/schema/{project_id}              # 更新Schema
GET    /api/v1/schema/{project_id}/history      # 查看变更历史
POST   /api/v1/schema/{project_id}/rollback     # 回滚到指定版本
```

---

## 22. 项目级索引隔离

### 22.1 问题

原设计配置里写`knowledge_base_{project_id}`但代码实现全部用`knowledge_base`，未实现隔离。

### 22.2 修复

```python
# 所有OpenSearch操作统一使用项目级索引名

def get_index_name(project_id: str) -> str:
    return f"knowledge_base_{project_id}"

# 示例: OpenSearchRetriever
class OpenSearchRetriever:
    def __init__(self, client, project_id: str, ...):
        self.client = client
        self.index_name = get_index_name(project_id)
        # ...

# 示例: NebulaRetriever
class NebulaRetriever:
    def __init__(self, client, project_id: str, ...):
        self.client = client
        self.space = f"knowledge_graph_{project_id}"
        # ...
```

### 22.3 项目级索引自动创建

```python
# app/services/index_manager.py

class IndexManager:
    async def ensure_project_index(self, project_id: str):
        """确保项目的OpenSearch索引和NebulaGraph Space存在"""
        index_name = get_index_name(project_id)

        if not await self.os_client.indices.exists(index=index_name):
            await self.os_client.indices.create(
                index=index_name,
                body=INDEX_TEMPLATE,  # 复用标准索引Mapping
            )
            logger.info(f"Created index: {index_name}")

        space_name = f"knowledge_graph_{project_id}"
        session = self.nebula_pool.get_session("root", "nebula")
        result = session.execute(f"DESCRIBE SPACE {space_name}")
        if not result.is_succeeded():
            session.execute(f"CREATE SPACE IF NOT EXISTS {space_name}(vid_type=FIXED_STRING(256))")
            # 创建Tag、Edge、Index...
            logger.info(f"Created space: {space_name}")
        session.release()
```

---

## 23. 行业模板Schema集成

### 23.1 问题

原`ONTOLOGY_SCHEMA`硬编码IT运维的6种顶点（Service/Database/Person/Department/Incident/Solution）和7种边，不适用于金融、客服等行业。

### 23.2 解决方案

Schema从行业模板的`schema`字段动态加载，`ONTOLOGY_SCHEMA`仅作为默认值兜底：

```python
# app/core/nl2cypher/schema.py (更新)

import httpx
from functools import lru_cache

DEFAULT_SCHEMA = {
    "vertex_types": [
        "Service", "Database", "Person", "Department", "Incident", "Solution",
    ],
    "edge_types": {
        "depends_on": {"src": "Service", "dst": "Service"},
        "connects_to": {"src": "Service", "dst": "Database"},
        "belongs_to": {"src": "Person", "dst": "Department"},
        "caused_by": {"src": "Incident", "dst": "Service"},
        "resolved_by": {"src": "Incident", "dst": "Solution"},
        "owns": {"src": "Department", "dst": "Service"},
        "monitors": {"src": "Person", "dst": "Service"},
    },
    "vertex_properties": {
        "Service": ["name", "language", "team", "status", "cpu_usage", "memory_usage"],
        "Database": ["name", "type", "connections", "max_connections", "status"],
        "Incident": ["id", "title", "severity", "created_at", "status"],
        "Solution": ["id", "description", "applied_at"],
    },
}


class TemplateSchemaLoader:
    """从行业模板加载图谱Schema"""

    def __init__(self, gateway_url: str = "http://gateway-service:8080"):
        self.gateway_url = gateway_url
        self._cache: dict[str, dict] = {}

    async def load_schema(self, template_name: str) -> dict:
        """加载行业模板的Schema定义"""
        if template_name in self._cache:
            return self._cache[template_name]

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{self.gateway_url}/api/v1/templates/{template_name}",
                    timeout=10,
                )
                resp.raise_for_status()
                template = resp.json()
                schema = template.get("schema", DEFAULT_SCHEMA)
        except Exception:
            schema = DEFAULT_SCHEMA

        self._cache[template_name] = schema
        return schema

    def clear_cache(self):
        self._cache.clear()


_schema_loader: TemplateSchemaLoader | None = None


def get_schema_loader() -> TemplateSchemaLoader:
    global _schema_loader
    if _schema_loader is None:
        _schema_loader = TemplateSchemaLoader()
    return _schema_loader


async def get_schema_for_project(project_id: str, template_name: str = "") -> dict:
    """获取项目的图谱Schema (优先从模板加载)"""
    # 先尝试从SchemaRegistry获取 (可能已被在线演进修改)
    registry = get_schema_registry()
    if registry:
        schema = await registry.get_schema(project_id)
        if schema and schema != DEFAULT_SCHEMA:
            return schema

    # 从行业模板加载
    if template_name:
        loader = get_schema_loader()
        return await loader.load_schema(template_name)

    return DEFAULT_SCHEMA
```

### 23.3 Schema提示词动态生成

```python
# app/core/nl2cypher/schema.py (更新)

async def get_schema_prompt(template_name: str = "", project_id: str = "") -> str:
    """根据行业模板动态生成Schema约束提示词"""
    schema = await get_schema_for_project(project_id, template_name)

    lines = ["图空间Schema:"]

    lines.append("\n顶点类型:")
    vertex_props = schema.get("vertex_properties", {})
    for vt in schema.get("vertex_types", []):
        props = vertex_props.get(vt, [])
        if props:
            lines.append(f"  {vt}({', '.join(props)})")
        else:
            lines.append(f"  {vt}")

    lines.append("\n边类型:")
    for et, info in schema.get("edge_types", {}).items():
        lines.append(f"  {info['src']} -[{et}]-> {info['dst']}")

    return "\n".join(lines)
```

### 23.4 NL2Cypher生成器模板集成

```python
# app/core/nl2cypher/generator.py (更新)

class NL2CypherGenerator:
    async def generate(self, natural_language: str, few_shots: list[dict],
                       template_name: str = "", project_id: str = "") -> str:
        schema_prompt = await get_schema_prompt(template_name, project_id)
        few_shot_text = self._format_few_shots(few_shots)

        prompt = f"""你是Cypher查询生成专家。将自然语言转换为NebulaGraph Cypher查询。

规则:
1. 只生成nGQL兼容的Cypher，不要解释
2. 严格遵守Schema，不要使用不存在的顶点/边类型
3. 只生成只读查询(MATCH/GO/YIELD)，禁止写入(INSERT/DELETE/UPDATE)
4. 使用LIMIT限制返回数量

{schema_prompt}

示例:
{few_shot_text}

自然语言: {natural_language}

Cypher:"""

        llm = get_llm()
        result = await llm.ainvoke([HumanMessage(content=prompt)])
        cypher = self._clean_cypher(result.content)
        return cypher
```

### 23.5 各行业Schema示例

| 行业模板         | 顶点类型                                                           | 边类型                                                                      |
| ---------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| it_ops           | Service, Database, Person, Department, Incident, Solution          | depends_on, connects_to, belongs_to, caused_by, resolved_by, owns, monitors |
| finance          | Regulation, Product, Metric, RiskType, ComplianceItem, Transaction | governed_by, measures, mitigates, triggers, complies_with, reports_to       |
| customer_service | Product, Order, Customer, ComplaintType, Policy, Channel           | purchases, relates_to, governed_by, handles, applies_to, contacts_via       |

### 23.6 Few-shot示例模板驱动

```python
# app/core/nl2cypher/few_shot.py (更新)

class DynamicFewShot:
    """根据行业模板动态选择Few-shot示例"""

    def __init__(self, examples: list[dict] | None, inference_client: InferenceClient):
        self.default_examples = examples or []
        self.client = inference_client
        self.example_embeddings: list[list[float]] = []
        self._initialized = False
        self._template_examples: dict[str, list[dict]] = {}

    async def load_template_examples(self, template_name: str):
        """从行业模板加载Few-shot示例"""
        if template_name in self._template_examples:
            return self._template_examples[template_name]

        try:
            loader = get_schema_loader()
            # 模板中的few_shot_examples包含nl2cypher专用示例
            template = await loader.load_schema(template_name)
            # 实际从模板API获取
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{loader.gateway_url}/api/v1/templates/{template_name}",
                    timeout=10,
                )
                data = resp.json()
                nl2cypher_examples = data.get("few_shot_examples", [])
        except Exception:
            nl2cypher_examples = []

        self._template_examples[template_name] = nl2cypher_examples
        self._initialized = False  # 需要重新计算embedding

    async def select(self, query: str, top_k: int = 5,
                     template_name: str = "") -> list[dict]:
        """选择与查询最相似的示例 (优先使用模板示例)"""
        examples = self._template_examples.get(template_name, self.default_examples)

        if not examples:
            return []

        if not self._initialized:
            await self.initialize(examples)

        resp = await self.client.embed([query])
        query_vec = resp.results[0].vector

        scores = []
        for i, emb in enumerate(self.example_embeddings):
            sim = self._cosine_similarity(query_vec, emb)
            scores.append((i, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [examples[i] for i, _ in scores[:top_k]]

    async def initialize(self, examples: list[dict]):
        """预计算示例的Embedding"""
        texts = [e["question"] for e in examples]
        resp = await self.client.embed(texts)
        self.example_embeddings = [r.vector for r in resp.results]
        self._initialized = True

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        return dot / (norm_a * norm_b + 1e-8)
```

### 23.7 gRPC请求增加template_name

```protobuf
// retrieval.proto (更新)

message RetrieveRequest {
    string query = 1;
    string rewrite_strategy = 2;
    int32 top_k = 3;
    bool enable_graph = 4;
    bool enable_rerank = 5;
    string session_id = 6;
    string project_id = 7;
    string template_name = 8;       // [新增] 行业模板名称
}

message NL2CypherRequest {
    string natural_language = 1;
    int32 max_retries = 2;
    string session_id = 3;
    string project_id = 4;
    string template_name = 5;       // [新增] 行业模板名称
}
```

### 23.8 RetrievalServicer模板集成

```python
# app/grpc_server/retrieval_servicer.py (更新)

class RetrievalServicer(pb_grpc.RetrievalServiceServicer):

    async def NL2Cypher(self, request: pb.NL2CypherRequest, context) -> pb.NL2CypherResponse:
        try:
            # 1. 加载模板相关的Few-shot
            if request.template_name:
                await self.few_shot.load_template_examples(request.template_name)
            few_shots = await self.few_shot.select(
                request.natural_language,
                template_name=request.template_name,
            )

            # 2. 生成Cypher (传入template_name用于动态Schema)
            cypher = await self.nl2cypher_gen.generate(
                request.natural_language, few_shots,
                template_name=request.template_name,
                project_id=request.project_id,
            )

            # 3. 带纠错的执行
            final_cypher, result, is_valid, correction_log = \
                await self.cypher_corrector.execute_with_correction(
                    cypher, request.natural_language, few_shots
                )

            return pb.NL2CypherResponse(
                cypher=final_cypher,
                query_result=result,
                is_valid=is_valid,
                correction_log=correction_log,
            )

        except Exception as e:
            return pb.NL2CypherResponse(
                error=pb.common.ErrorDetail(code=30002, message=str(e))
            )
```

### 23.9 NebulaGraph Space按模板初始化

```python
# app/services/index_manager.py (更新)

class IndexManager:
    async def ensure_project_index(self, project_id: str, template_name: str = ""):
        """确保项目的OpenSearch索引和NebulaGraph Space存在"""
        # OpenSearch索引
        index_name = get_index_name(project_id)
        if not await self.os_client.indices.exists(index=index_name):
            await self.os_client.indices.create(index=index_name, body=INDEX_TEMPLATE)

        # NebulaGraph Space
        space_name = f"knowledge_graph_{project_id}"
        session = self.nebula_pool.get_session("root", "nebula")

        result = session.execute(f"DESCRIBE SPACE {space_name}")
        if not result.is_succeeded():
            session.execute(f"CREATE SPACE IF NOT EXISTS {space_name}(vid_type=FIXED_STRING(256))")

            # 根据行业模板创建Tag、Edge、Index
            schema = await get_schema_for_project(project_id, template_name)
            session.execute(f"USE {space_name}")

            for vt in schema.get("vertex_types", []):
                props = schema.get("vertex_properties", {}).get(vt, [])
                prop_str = ", ".join(f"{p} string" for p in props)
                if prop_str:
                    session.execute(f"CREATE TAG IF NOT EXISTS {vt}({prop_str})")
                else:
                    session.execute(f"CREATE TAG IF NOT EXISTS {vt}")

            for et, info in schema.get("edge_types", {}).items():
                session.execute(f"CREATE EDGE IF NOT EXISTS {et}(since string)")

            # 创建索引
            for vt in schema.get("vertex_types", []):
                props = schema.get("vertex_properties", {}).get(vt, [])
                if props:
                    session.execute(f"CREATE TAG INDEX IF NOT EXISTS idx_{vt.lower()}_name ON {vt}({props[0]})")

        session.release()
```
