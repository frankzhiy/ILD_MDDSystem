# mdd_orchestrator/

团队级确定性编排层（State Machine / Workflow，禁止自由群聊）。

- **预期文件与职责**：
  - `intake.py`：病历解析、金标准标签剥离（防数据泄露）与专科视角隔离路由。
  - `workflow.py`：确定性状态机，控制并行初评、轮次上限与 `A` / `A+B` / `A+C` / `A+B+C` 消融切换。
  - `chair.py` + `chair_prompt.md`：具备 ILD 临床知识但保持专科中立的主持人（不重复呼吸科初评）。
  - `mechanism_b.py`：团队级可插拔机制 B（跨学科证伪：`SharedMDDState` → `FalsificationResult`）。
  - `mechanism_c.py`：团队级可插拔机制 C（最小充分证据门控：`SharedMDDState` → `GatingDecision`，判定 Stage 1–3）。
  - `reporter.py`：生成双层输出（结构化 JSON + 叙述性 Markdown 会诊纪要）并记录全链路 Trace 到 `outputs/`。
