# schemas/

全局共享数据契约目录（Pydantic）。

- **职责**：定义跨模块通信的强类型结构，包括 `CaseViews`、`SpecialistOpinion`、`SharedMDDState`、`FalsificationResult`、`GatingDecision` 与 `MDDDecision`。
- **约束**：所有决策结构严格限定在 Stage 1–3（拒诊补查 / 初步鉴别与下一步检查 / 明确诊断），禁止包含 Stage 4 治疗或处方字段。
