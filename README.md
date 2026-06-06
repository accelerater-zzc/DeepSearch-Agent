# DeepSearch-Agent

对抗降噪多智能体科研调研系统。核心痛点是多源文献语义矛盾——Arxiv、GitHub 与知识库对同一问题的结论常互相冲突，Naive RAG 无法识别矛盾直接输出，严重误导调研结论。本系统基于 OpenAI Agents SDK 构建 Planner/Search/Critic/Writer 四角色协作集群，以 Red-Blue 对抗 Critic 机制为核心。

## 架构

```
User Query
    │
    ▼
PlannerAgent  ──agents_as_tools──▶  SearchAgent
    │                                   │
    │                                   ├── search_arxiv (Arxiv API)
    │                                   ├── semantic_search (Qdrant + CrossEncoder)
    │                                   └── citation_lookup (Neo4j 多跳引用)
    │
    ├──────────────────────┬────────────────────────┐
    ▼                      ▼                        │
RedCritic              BlueCritic                   │
(挑刺 + 置信度)        (支撑 + 置信度)              │
    │                      │                        │
    └──────────────────────┘                        │
                │                                   │
                ▼                                   │
          WriterAgent  ◀──────────────────────────┘
          (最终报告：共识✅ / 矛盾⚠️ / 置信度)
```

## 核心设计决策

**agents_as_tools 动态编排**：Search/Critic/Writer 注册为 Planner 可调用的独立工具，子 Agent 可独立替换与并发扩展，与 LangGraph 状态图强绑定方案相比编排逻辑代码量减少约 40%。

**Neo4j 引用关系图 + CrossEncoder 精排**：向量检索的语义距离 ≠ 引用相关性。Neo4j 支持多跳引用溯源，补充向量检索的结构性盲区；召回结果经 CrossEncoder 重排序精排。

**Red-Blue 对抗 Critic**：Naive RAG 面对矛盾来源时倾向"取均值"，无法显式标注矛盾。Red 角色主动挑刺（找反例、质疑来源），Blue 角色为结论辩护（找支撑证据），两侧冲突时注入置信度分数而非强行输出。

## 技术栈

| 层 | 技术 |
|---|---|
| Agent 编排 | OpenAI Agents SDK (`agents_as_tools`) |
| 向量检索 | Qdrant + `text-embedding-3-small` |
| 引用图 | Neo4j + Cypher 多跳查询 |
| 精排 | CrossEncoder (`ms-marco-MiniLM-L-6-v2`) |
| 可观测 | LangSmith（链路追踪）+ Prometheus（指标） |
| API | FastAPI |
| 测试 | pytest + pytest-asyncio |

## 快速开始

```bash
# 1. 启动基础设施
docker compose up -d qdrant neo4j

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env，填写 OPENAI_API_KEY 和 LANGSMITH_API_KEY

# 4. 启动 API
uvicorn api.main:app --port 8000 --reload
```

## API

### POST /research
```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "retrieval augmented generation survey", "max_papers": 5}'
```

返回：
```json
{
  "query": "...",
  "report": "# Research Report\n## Summary\n...\n## Key Findings\n...",
  "elapsed_seconds": 12.4
}
```

### GET /metrics
Prometheus 格式指标，包含：
- `deepsearch_research_requests_total`
- `deepsearch_agent_calls_total{agent_name}`
- `deepsearch_tool_calls_total{tool_name, status}`
- `deepsearch_request_duration_seconds`
- `deepsearch_retrieval_duration_seconds{retrieval_type}`

### GET /health
健康检查。

## 目录结构

```
DeepSearch-Agent/
├── agents/
│   ├── planner_agent.py   # Planner — agents_as_tools 编排
│   ├── search_agent.py    # Search — Arxiv + Qdrant + Neo4j
│   ├── critic_agent.py    # Red/Blue Critic — 对抗验证
│   └── writer_agent.py    # Writer — 报告合成
├── retrieval/
│   ├── arxiv_fetcher.py   # Arxiv API 封装
│   ├── vector_store.py    # Qdrant 向量检索
│   ├── citation_graph.py  # Neo4j 引用图
│   └── reranker.py        # CrossEncoder 精排
├── observability/
│   ├── metrics.py         # Prometheus 指标
│   └── tracing.py         # LangSmith 追踪装饰器
├── api/
│   └── main.py            # FastAPI 应用
├── config/
│   └── settings.py        # Pydantic Settings
└── tests/
    └── test_agents.py     # 单元测试（mock 外部依赖）
```

## 运行测试

```bash
cd /path/to/DeepSearch-Agent
pip install -r requirements.txt
python -m pytest tests/ -v
```

## 新增工具

1. 在 `agents/search_agent.py` 中用 `@function_tool` 定义新工具函数
2. 将工具加入 `search_agent = Agent(..., tools=[..., new_tool])` 的 tools 列表
3. 更新 `planner_agent.py` 的 instructions，说明何时调用新工具

## 扩展 Critic

Critic 是纯 prompt 驱动，修改 `agents/critic_agent.py` 中的 `RED_INSTRUCTIONS` / `BLUE_INSTRUCTIONS` 即可调整评判维度（如加入期刊影响因子权重、引用频次阈值）。
