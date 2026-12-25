# 开发与验证

依据[协作规则](../AGENTS.md)、[研究目标](SYSTEM_DESIGN.md#研究目标)和[工程验收](元认知开发任务书.md#工程验收)工作。先检查受影响的源码、契约、模型输入、测试和文档。保留用户工作，临床用途、数据范围和真实服务调用须符合当次授权。

## 工程职责

| 位置 | 职责 |
| --- | --- |
| `intake/`、`schemas/` | T0 解析、脱敏、角色视图、输入输出契约 |
| `agents/` | 专科独立初评、工具使用、定向复核与署名更新 |
| `mdd_orchestrator/workflow.py` | 工作流、并发初评、分组、普通仲裁和终判 |
| `metacognition.py`、`strategies.py`、`strategy_*.py` | 版本化判断、独立监控、行动选择、材料投影、派发与回执 |
| `meta_final.py`、`clinical_minutes.py` | 定稿与安全条件、临床表达 |
| `meta_audit.py`、`meta_report.py`、`html_renderer.py`、`reporter.py` | 过程核验、展示、发布与读回 |
| `cli.py`、`batch.py`、`meta_run.py` | 单例、批次、配对、任务身份与执行锁 |
| `llm/`、`configs/`、`tools/` | 统一模型客户端、调用断点、配置和工具适配 |
| `schemas/comparison.py`、`schemas/admission.py`、`mdd_orchestrator/reasoning.py` | 候选比较、诊断准入及跨版本变化核对 |
| `evaluation/radiology.py` | 已完成运行的独立影像评价，不参与临床会诊 |

## 如何验证

在项目根目录和 ILD 环境中运行。单元与集成测试使用临时目录、合成输入及受控服务替身。测试不能读取真实病例、参考答案或调用计费服务。默认只收集 `tests/`，保留在历史实验目录中的冻结脚本按原协议验证。

```bash
python -m pytest -q tests/test_schemas_mdd_state.py tests/test_schemas_mdd_decision.py tests/test_mdd_orchestrator_workflow.py tests/test_mdd_orchestrator_cli.py tests/test_mdd_orchestrator_batch.py
python -m pytest -q
git diff --check
```

- **权限与消融**　按真实调用边界检查提示词、工具、参数、输出结构、历史、缓存和断点。用同一初评交换配对次序，核对单组输入与共享范围。
- **推理与证据**　追踪模型返回、程序实际派发、专科收到的材料、回执和下一版判断。检验无变化、部分回答、反证、撤回、受限、外部依赖及同源复述。
- **模型输入**　用[字段还原测试](../tests/test_prompt_compaction.py)核对专科事实、署名撤回与阶段权限，用[出站请求测试](../tests/test_llm_schema_compaction.py)展开工具定义逐项比较。固定答复时核对决策、过程与请求数，另行记录分词估算的范围。
- **资源与恢复**　同时检查自主结束、显式零额度、耗尽、重复请求、连接中断和结构纠错。分别在派发、收回执、终判、发布及登记时中断，核对恢复后的调用次数和身份。
- **输出与安全**　检查分级、临床依据、治疗安全条件、指南适用范围、末次署名，以及五份产物的一致性。破坏单项关联后应能检出。
- **交付**　以测试保护临床性质和工程行为。文档描述生效的设计和操作。验证报告列出实际命令、结果、局限及未覆盖范围。

## 研究运行

先完成离线验证。真实病例、影像、模型和费用按实际授权执行。保持清单和患者隔离，按时间、请求、用量及失败情况监控消耗。输入、源码、提示词、服务、模型、配置、开关及预算共同确定实验条件。冻结运行保留对应源码和原始记录。独立运行、配对共享和断点恢复分别核算，禁止根据预期效果筛选输出。

工程测试说明系统行为。临床效果需独立评价。
