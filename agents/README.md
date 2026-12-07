# agents/

专科 Agent 目录。每个专科独立建子目录，代码（`agent.py`）与领域心智模型/提示词（`prompt.md`）就近同目录存放，内部采用受限 Tool-use Loop（设置 `max_steps` 上限与强结构化输出）。

- **视角隔离**：每个专科 Agent 只能接收 `mdd_orchestrator/` 路由分配给自己的 `CaseViews` 子视图，禁止群发完整原始大病历。
- **机制隔离红线**：严禁在任何专科 Agent 的提示词或代码中写入机制 B（跨学科证伪）或机制 C（最小充分证据门控）的逻辑。
