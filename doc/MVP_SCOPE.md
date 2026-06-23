# MVP 版本范围定义

## 1. MVP 定位

验证核心链路：**用户提问 → MCP 网关 → 单 Agent 反思闭环 → GraphRAG 检索 → 生成回答**，同时通过 2-3 个行业模板证明"新行业只需配 JSON，零引擎改动"的架构理念。

---

## 2. MVP 功能范围

### 2.1 纳入 MVP

| 模块 | 内容 | 说明 |
|------|------|------|
| **MCP 网关** | 全部 13 个 Tool 注册、JWT 鉴权、令牌桶限流、SSE 流式透传、会话管理 | Go + Gin，MVP 不做 RBAC 角色体系 |
| **编排引擎** | 单 Agent 反思闭环：NER+意图分类(并行) → 上下文补全 → 检索 → 充分性评估 → 改写重试(最多 3 轮) → 生成 → 事实校验 | Python + LangGraph，无 Handoff |
| **检索服务** | 多策略改写(HyDE/Multi-Query/Step-Back) → OpenSearch 向量+BM25 混合召回 → RRF 融合 → BGE-Reranker 精排 | Python + FastAPI + gRPC |
| **图谱查询** | 基于实体名称的简单图遍历 (GO 1-2 STEPS)，无 NL2Cypher | NebulaGraph Python SDK |
| **推理服务** | BGE-M3 Embedding(1024 维) + BGE-Reranker-v2-m3 精排 | Python + PyTorch，gRPC 暴露 |
| **行业模板** | 3 个预置模板 (it_ops / finance / customer_service)，从 JSON 文件加载 | 模板驱动 NER 实体类型、意图分类映射、Agent system_prompt |
| **认证** | API Key + 简单 JWT（无用户注册/登录体系） | 网关中间件校验 |
| **部署** | Docker Compose 一键启动全部服务 | 开发/演示环境 |
| **存储** | Redis(会话+限流)、OpenSearch(文档+向量)、NebulaGraph(图谱) | 无 PostgreSQL |
| **可观测** | 结构化 JSON 日志 + `/health` 健康检查 | 无 Prometheus/Grafana/LangFuse |

### 2.2 MVP 编排流程图

```
START
  │
  ▼
[NER实体识别] ──(并行)── [意图分类]
  │                         │
  └────── 合并结果 ─────────┘
              │
              ▼
        [上下文补全]
              │
              ▼
        [检索] ──gRPC──→ GraphRAG 服务
              │            ├── 改写 (HyDE/Multi-Query/Step-Back)
              │            ├── Embedding → OpenSearch 向量+BM25
              │            ├── NebulaGraph 图遍历
              │            ├── RRF 融合
              │            └── BGE-Reranker 精排
              │
              ▼
        [充分性评估]
              │
     ┌────────┼────────┐
     │        │        │
  充分      不充分   超过3轮
     │        │        │
     │        ▼        │
     │   [改写查询]    │
     │        │        │
     │   (回到检索)    │
     │                 │
     └────────┬────────┘
              ▼
        [生成回答]
              │
              ▼
        [事实一致性校验]
              │
         ┌────┴────┐
       通过      未通过(幻觉)
         │          │
         ▼          ▼
        END    [重新生成]
```

### 2.3 排除在 MVP 之外

| 能力 | 计划版本 | 原因 |
|------|---------|------|
| 多 Agent Handoff 协作 | v0.2 | MVP 先验证单 Agent 反思链路 |
| NL2Cypher 自然语言转图谱查询 | v0.2 | MVP 用硬编码 GO 语句遍历图谱 |
| LLM 兜底精排 | v0.2 | MVP 只用 BGE-Reranker，降低 LLM 调用成本 |
| RBAC 用户体系（登录/注册/角色） | v0.2 | MVP 用简单 JWT + API Key |
| PostgreSQL 持久化 | v0.2 | MVP 纯 Redis 存储，快速验证 |
| LangFuse 全链路追踪 | v0.2 | MVP 用结构化日志替代 |
| 断路器 | v0.2 | MVP 依赖 Docker Compose 健康检查 |
| Redis 分布式限流 | v0.2 | MVP 用进程内令牌桶 |
| 离线评测 (ragas) | v0.2 | MVP 手动构造测试用例验证 |
| 用户反馈收集 | v0.2 | MVP 先跑通核心链路 |
| 审计日志持久化 | v0.3 | |
| K8s 部署 | v0.3 | |
| Prometheus + Grafana 监控 | v0.3 | |
| mTLS 传输加密 | v0.3 | |
| 人机协同 (HITL) | v0.3 | |
| Webhook 回调 | v0.3 | |
| 模型热切换 | v0.3 | |
| 模板在线 CRUD API | v0.3 | MVP 从 JSON 文件加载模板 |
| SSO/OIDC | v1.0 | |
| 多语言支持 | v1.0 | |
| 外部知识源接入 (Confluence/飞书) | v1.0 | |

---

## 3. 架构扩展点设计（MVP 必须预留）

以下接口/结构 MVP 虽然不完全实现，但必须按设计定义，避免后续重构。

### 3.1 OrchestrateState 预留字段

```python
class OrchestrateState(TypedDict):
    # ===== MVP 使用 =====
    query: str                              # 用户原始问题
    session_id: str                         # 会话 ID
    entities: list[dict]                    # NER 识别实体
    completed_query: str                    # 上下文补全后查询
    intent: str                             # 意图分类结果
    rewrite_strategy: str                   # 改写策略
    retrieved_documents: list[dict]         # 检索结果
    graph_context: str                      # 图谱上下文
    sufficiency_score: float                # 充分性分数
    sufficiency_reason: str                 # 评估理由
    is_sufficient: bool                     # 是否充分
    reflection_round: int                   # 当前反思轮次
    rewritten_query: str                    # 改写后的查询
    answer: str                             # 最终回答
    sources: list[dict]                     # 引用来源
    confidence: float                       # 置信度
    fact_check_result: dict | None          # 事实校验结果
    needs_regeneration: bool                # 是否需要重新生成
    messages: Annotated[list[BaseMessage], reducer_messages]
    error: str

    # ===== v0.2+ 预留（MVP 声明但不写入）=====
    project_id: str                         # 多租户隔离
    template_name: str                      # 行业模板名称
    current_agent: str                      # 当前 Agent 名（Handoff 用）
    handoff_message: dict | None            # Handoff 结构化消息
    handoff_depth: int                      # Handoff 深度
    handoff_history: list[str]              # Handoff 路径（循环检测）
    agent_findings: Annotated[list[dict], reducer_list]
    llm_call_count: int                     # LLM 调用计数
    llm_token_count: int                    # Token 消耗计数
```

### 3.2 图构建的可插拔节点注册

```python
# MVP: nodes 为单 Agent 所需的 8 个节点
# v0.2: 通过 enable_handoff 参数注入 handoff_decision / agent_execute 节点

def build_graph(enable_handoff: bool = False) -> StateGraph:
    graph = StateGraph(OrchestrateState)

    # 核心节点（MVP + 后续版本共用）
    graph.add_node("ner", ner_node)
    graph.add_node("intent_classify", intent_classify_node)
    graph.add_node("context_complete", context_complete_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("sufficiency", sufficiency_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("fact_check", fact_check_node)
    graph.add_node("force_generate", force_generate_node)

    # 固定边
    graph.add_edge(START, "ner")
    graph.add_edge("ner", "context_complete")
    graph.add_edge("context_complete", "intent_classify")
    graph.add_edge("intent_classify", "retrieve")
    graph.add_edge("retrieve", "sufficiency")

    # 条件边: 充分性评估后
    graph.add_conditional_edges("sufficiency", route_after_sufficiency, {
        "generate": "generate",
        "rewrite": "rewrite_query",
        "force_generate": "force_generate",
    })
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("force_generate", "fact_check")

    # ===== v0.2 扩展: Handoff 节点 =====
    if enable_handoff:
        graph.add_node("handoff_decision", handoff_decision_node)
        graph.add_node("agent_execute", agent_execute_node)
        graph.add_conditional_edges("generate", route_after_handoff, {
            "handoff": "handoff_decision",
            "fact_check": "fact_check",
        })
        graph.add_edge("handoff_decision", "agent_execute")
        graph.add_edge("agent_execute", "sufficiency")
    else:
        # MVP: 生成后直接校验
        graph.add_edge("generate", "fact_check")

    # 条件边: 事实校验后
    graph.add_conditional_edges("fact_check", route_after_fact_check, {
        "pass": END,
        "regenerate": "generate",
    })

    return graph
```

### 3.3 认证模块的 Store 接口

```go
// MVP: RedisStore 实现此接口
// v0.2: PostgresStore 实现此接口，切换只需改依赖注入
type AuthStore interface {
    GetUser(ctx context.Context, userID string) (*User, error)
    CreateUser(ctx context.Context, user *User) error
    UpdateUser(ctx context.Context, user *User) error
    DeleteUser(ctx context.Context, userID string) error
    ListUsers(ctx context.Context, page, pageSize int) ([]*User, int, error)
    GetUserByUsername(ctx context.Context, username string) (*User, error)
}
```

### 3.4 检索 Proto 预留 NL2Cypher

```protobuf
service RetrievalService {
    rpc Retrieve(RetrieveRequest) returns (RetrieveResponse);
    // v0.2 实现，MVP 返回 UNIMPLEMENTED
    rpc NL2Cypher(NL2CypherRequest) returns (NL2CypherResponse);
}

// 请求中预留 template_name 字段，MVP 传空字符串
message RetrieveRequest {
    string query = 1;
    string rewrite_strategy = 2;
    int32 top_k = 3;
    bool enable_graph = 4;
    bool enable_rerank = 5;
    string session_id = 6;
    string project_id = 7;         // v0.2 多租户
    string template_name = 8;      // v0.2 模板感知
}
```

### 3.5 功能开关配置

```yaml
# config.yaml (所有服务共用此结构)
features:
  handoff_enabled: false           # v0.2 开启
  nl2cypher_enabled: false         # v0.2 开启
  llm_reranker_enabled: false      # v0.2 开启
  langfuse_enabled: false          # v0.2 开启
  rbac_enabled: false              # v0.2 开启（含用户注册/登录）
  postgresql_enabled: false        # v0.2 开启
  distributed_ratelimit: false     # v0.2 开启（Redis 滑动窗口）
```

---

## 4. MVP 服务架构（简化版）

```
                        ┌──────────────────────┐
                        │   业务项目接入层       │
                        │   IT运维 / 金融合规    │
                        │   智能客服             │
                        └──────────┬───────────┘
                                   │ REST + MCP (SSE) + JWT
                                   ▼
                   ┌───────────────────────────┐
                   │  gateway-service :8080     │
                   │  Go + Gin                  │
                   │  MCP网关 + JWT + 限流+ SSE │
                   └───────────┬───────────────┘
                               │ REST
                               ▼
                   ┌───────────────────────────┐
                   │  orchestrator-service :8000│
                   │  Python + FastAPI+LangGraph│
                   │  单Agent反思闭环 + 模板加载│
                   └──────┬──────────┬─────────┘
                          │ gRPC     │ gRPC
                          ▼          ▼
     ┌──────────────────────┐  ┌──────────────────────────┐
     │ inference-service    │  │ graphrag-service         │
     │ :8005 gRPC           │  │ :8003 gRPC               │
     │ BGE-M3 + Reranker    │  │ 改写 → 混合召回 → 精排    │
     └──────────────────────┘  └──────────┬───────────────┘
                                          │ SDK
                              ┌───────────┴───────────┐
                              │  基础设施               │
                              │  OpenSearch / NebulaGraph│
                              │  Redis                   │
                              └─────────────────────────┘
```

| 服务 | 端口 | 技术栈 |
|------|------|--------|
| gateway-service | 8080 (HTTP), 9090 (metrics) | Go + Gin |
| orchestrator-service | 8000 (REST) | Python + FastAPI + LangGraph |
| graphrag-service | 8002 (REST 调试), 8003 (gRPC) | Python + FastAPI + gRPC |
| inference-service | 8004 (REST 调试), 8005 (gRPC) | Python + FastAPI + gRPC + PyTorch |

---

## 5. MVP 行业模板

### 5.1 模板加载机制

MVP 从代码仓库中的 JSON 文件加载模板，非 API 在线管理：

```
shared/templates/
├── it_ops.json           # IT 运维
├── finance.json          # 金融合规
└── customer_service.json # 智能客服
```

- 网关启动时扫描 `shared/templates/*.json`，加载到 Redis `template:{name}`
- 编排服务通过网关 API 获取模板内容
- GraphRAG 服务从模板获取图谱 Schema

### 5.2 三个模板的核心差异化配置

| 配置项 | IT 运维 | 金融合规 | 智能客服 |
|--------|---------|----------|----------|
| **Agent** | coordinator(通用助手) | compliance_agent(合规专家) | service_agent(客服专家) |
| **NER 实体** | service, database, person, department, concept | regulation, product, risk_type, department, concept | product, order, policy, complaint, concept |
| **意图分类** | factual_query/analytical_query/broad_exploration/graph_navigation/casual_chat | + compliance_check/risk_assessment | + complaint_handling/order_inquiry/policy_inquiry |
| **图谱 Schema** | Service, Database, Person, Incident, Solution | Regulation, Product, Risk, Review | Product, Order, Policy, FAQ, Customer |

### 5.3 模板 JSON 结构（MVP 版本）

```json
{
  "name": "it_ops",
  "display_name": "IT运维",
  "description": "面向企业IT运维团队",
  "version": "1.0",
  "schema": {
    "vertex_types": ["Service", "Database", "Person"],
    "edge_types": {
      "depends_on": {"src": "Service", "dst": "Service"},
      "connects_to": {"src": "Service", "dst": "Database"}
    },
    "vertex_properties": {
      "Service": ["name", "language", "team"],
      "Database": ["name", "type", "connections"]
    }
  },
  "agents": [{
    "name": "coordinator",
    "description": "企业智能助手",
    "system_prompt": "你是企业智能助手，基于知识库回答运维问题...",
    "tools": ["knowledge_search", "graph_query"]
  }],
  "entity_types": [
    {"name": "service", "description": "微服务名称"},
    {"name": "database", "description": "数据库实例"}
  ],
  "intent_map": {
    "factual_query": "hyde",
    "analytical_query": "multi_query",
    "broad_exploration": "step_back",
    "graph_navigation": "none",
    "casual_chat": "none"
  },
  "few_shot_examples": [],
  "default_rewrite_strategy": "multi_query"
}
```

> 注意：MVP 每个模板只有 1 个 Agent (coordinator/compliance_agent/service_agent)。v0.2 引入 Handoff 后，模板可扩展 `agents` 数组为多个 Agent。

---

## 6. 开发计划（预估 4-6 周）

### Week 1-2：基础设施 + 推理服务

- [ ] Docker Compose 环境（Redis + OpenSearch + NebulaGraph）
- [ ] Proto 定义 + 编译脚本（common.proto / retrieval.proto）
- [ ] inference-service：BGE-M3 Embedding + BGE-Reranker，gRPC 暴露
- [ ] OpenSearch 索引初始化脚本
- [ ] NebulaGraph Schema 初始化脚本
- [ ] 3 个模板的 JSON 文件编写

### Week 2-4：检索 + 编排

- [ ] graphrag-service：改写管道（HyDE/Multi-Query/Step-Back）
- [ ] graphrag-service：OpenSearch 向量+BM25 检索器
- [ ] graphrag-service：RRF 融合 + BGE-Reranker 精排
- [ ] graphrag-service：NebulaGraph 简单图遍历（GO 语句）
- [ ] orchestrator-service：LangGraph 图构建（8 个节点）
- [ ] orchestrator-service：NER + 意图分类（并行）
- [ ] orchestrator-service：充分性评估 + 改写重试
- [ ] orchestrator-service：生成 + 事实校验
- [ ] orchestrator-service：模板加载与 Agent 注册

### Week 4-5：网关 + 联调

- [ ] gateway-service：MCP 协议解析 + Tool 注册
- [ ] gateway-service：JWT 鉴权中间件 + 令牌桶限流
- [ ] gateway-service：REST 代理转发 + SSE 透传
- [ ] gateway-service：会话管理（Redis）
- [ ] gateway-service：模板加载 + 项目创建 API
- [ ] 端到端联调：MCP → 编排 → 检索 → 推理
- [ ] 3 个场景的完整链路验证

### Week 5-6：验证 + 文档

- [ ] 准备每个模板的示例数据（IT 运维文档+CSV、金融法规文档+CSV）
- [ ] 3 个场景端到端测试用例
- [ ] README.md（项目介绍 + 快速开始）
- [ ] doc/QUICK_START.md（5 分钟启动指南）
- [ ] 验证 MVP 核心指标（检索充分率/幻觉率/延迟）

---

## 7. MVP 验收标准

| 指标 | 目标 | 测量方式 |
|------|------|----------|
| 端到端请求成功 | 3 个场景均能返回合理回答 | 手动测试 |
| 单次请求延迟 | < 10s | 日志记录 |
| 检索命中 | 返回结果与原问题相关 | 人工评估 |
| 反思闭环 | 检索不足时自动改写重试 | 日志检查 reflection_round |
| 模板切换 | 同一问题在 it_ops/finance/customer_service 下 NER 识别不同实体 | 对比测试 |
| Docker Compose 启动 | 一键启动全部 7 个容器（4 服务 + 3 存储） | `docker-compose up -d` |

---

## 8. 版本迭代路线图

```
MVP (v0.1)
  │  单Agent反思闭环 + MCP网关 + 3个模板 + Docker Compose
  │  目标: 核心链路跑通 + 模板机制验证
  │
  ▼
v0.2 — 多Agent + 生产化
  │  多Agent Handoff + NL2Cypher + PostgreSQL + RBAC + LangFuse
  │  目标: 可在小团队内部生产使用
  │
  ▼
v0.3 — 企业级能力
  │  K8s + Prometheus + mTLS + HITL + Webhook + 审计
  │  目标: 企业级部署，对外提供服务
  │
  ▼
v1.0 — 规模化
     SSO + 多语言 + 外部知识源接入 + 多AZ
     目标: 大规模生产环境，开放生态
```
