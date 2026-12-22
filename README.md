# ILD-MDD 科研原型（ILD_MDDSystem）

面向间质性肺疾病多学科讨论（ILD-MDD）的辅助决策科研原型。输入结构化 `ild-record/3.1` 病例 JSON（零 LLM 确定性解析、自动脱敏剥离 `registration`）与胸部 3D HRCT DICOM，经**非对称临床隔离（C1）**路由后由专科 Agent 独立初评，在团队级编排层通过主持人仲裁（后续插拔机制 B/C）收敛至临床三档决策深度（`Stage 1–3`：材料不足补查 → 初步判断与带可行性评估的下一步检查 → 明确多学科诊断与完整治疗方案）。

---

输入前按[数据规范](docs/DATA_AND_VIEW_ISOLATION.md)完成 T0 截断和人工清洗。程序替换登记标识和影像 UID，导出的视图不保存本地路径，重新使用时可通过 `--dicom` 指定影像。影像初评独立盲读，复核可结合定向临床事实与待验证假设。缺图不固定 Stage。

Stage 1、2 不给新治疗方案。Stage 3 可包含具体剂量，须有可核对的指南原文，个体化建议还须满足患者安全条件。条件未齐时列参考方案与缺项，无可靠剂量依据时说明暂缓原因。科研输出需临床复核。

## 当前进展

| 状态 | 模块 / 能力 | 说明 |
| :--- | :--- | :--- |
| ✅ 已完成 | 契约基线（`schemas/`） | `CaseInput`、`StructuredCaseRecord`、`CaseViews`、`ClinicalSharedView`、`SpecialistOpinion`、`HRCTReadingRecord`、`SharedMDDState`（含 `RecommendedWorkup.feasibility_note`、`TreatmentGuidance`）、`MDDDecision`、`MDDTrace` |
| ✅ 已完成 | 配置与模型入口（`configs/`、`llm/`） | `llm.yaml`（按角色引用 `configs/models/<profile>.yaml` 预设，无 `intake` LLM 角色，`reporter` 独立指向 `gemini-4-neon`）、`ragflow.yaml`、`ct_reader.yaml`、`ct_quant.yaml` 校验与 `llm/client.py` 唯一构建入口（含步数/重试/Token 留痕） |
| ✅ 已完成 | Intake（`intake/`） | `ild-record/3.1` JSON 确定性解析（`parse.py`，自动脱敏与三态缺失）、非对称临床隔离投影（`project.py`）、`run.py` 与 CLI |
| ✅ 已完成 | 外部工具与适配（`tools/`） | `ct_reader/`（3D HRCT 盲读与追问会话）、`ct_quant/`（TotalSegmentator 原图定量测量 `Q1`：三档 HU 衰减区间、密度分布直方图及大血管/食管/五肺叶质控图）与 `ragflow/`（分级阶段门控：专科/仲裁锁诊断阶段，主持人终判与 Stage 3 开放全阶段含治疗与监护指南） |
| ✅ 已完成 | 四科独立初评与受控解封复核（`agents/`） | 影像（Pass 1 简洁盲读 `CT1` + `CT2`–`CT5` 结合 `Q1`，后置回填 `HRCTReadingRecord` 并校验 Pass 2 `limited_by_exam` 一致性）、呼吸与风湿（共享脱敏临床+化验，各自守住专科主轴并前置可行性评估）、病理（条件激活，按标本类型给足判断）、全科 `fact_id` 与指南引用强校验及静态团队规约 |
| ✅ 已完成 | 影像交互演示与预检（`agents/radiology_agent/`） | 面向医生现场核对的交互式影像评估（`demo.py`，主展示模式结论、定量清单、质控图与单轮上限 5 次有界追问）及只读批量 DICOM 预检脚本（`audit_images.py`） |
| ✅ 已完成 | 团队编排与双层输出（`mdd_orchestrator/` · 强基线 `A`） | 6 节点 `LangGraph StateGraph`、主持人仲裁与证据合并、Stage 1–3 临床闭环裁决（Stage 3 由主持人提供完整治疗方案）、跨轮分歧追踪、`reporter` 按经典锁定骨架撰写三甲会诊纪要与折叠参考指南列表、按「病例编号_时间_模式_run_id」统一命名目录与全部四份产物（`.html` / `.md` / `_decision.json` / `_trace.json`）及实验 CLI |
| ✅ 已完成 | 科研机制 B / C（`mdd_orchestrator/`） | 共用隔离边界探针（`boundary_probe.py`）、机制 B 可靠性感知对比证伪与 Shafer 折扣融合（`mechanism_b.py`）、机制 C 诊断与安全解耦分桶及最坏情况门控（`mechanism_c.py`），CLI 支持一键切换 `A` / `A+B` / `A+C` / `A+B+C` |

---

## 环境与凭据准备

1. 使用 conda 环境 `ILD`（Python 解释器路径：`/opt/anaconda3/envs/ILD/bin/python`）。
2. 复制根目录 `.env.example` 为 `.env` 填入凭据（`RAGFLOW_API_KEY`；仅当切换至云端 `apiyi` 预设时需要 `APIYI_API_KEY` / `APIYI_BASE_URL`，本地 `ollama` 预设默认直连 `http://localhost:11434/v1`，可选 `OLLAMA_BASE_URL` 覆盖）。团队 CLI 会自动加载根目录 `.env`，保留已有环境变量。运行独立专科或工具时先在 shell 中导入。

```bash
set -a; source .env; set +a
```

3. 影像初评、团队运行与演示共用 `tools/ct_input.py` 对 DICOM 目录按实例去重、过滤衍生与非胸部序列、做轻量物理抽样与跨采集呼吸相校验，并按临床层厚分档与重建核分别选片（保留仅有 5mm 等厚层的病例，多于一次胸部检查时报错要求人工确认）。原始序列、视觉预处理、定量测量及未用序列见 JSON 留痕和报告，详见 [影像输入规则](docs/SYSTEM_DESIGN.md)。批跑前可用 `agents/radiology_agent/audit_images.py` 执行只读批量预检。初评使用 [全胸盲读提示词](agents/radiology_agent/prompts/ct_overview.md)与五项固定预读，保留指南检索；Pass 2 支持可选 `contrast_finding` 互斥对比式视觉追问。团队命令行的 `--max-ct-probes` 仅控制 Pass 2。
4. 各角色模型选择见 `configs/llm.yaml`（通过 `profile` 引用 `configs/models/<profile>.yaml` 中的单模型参数，支持云端 `apiyi` 与本地 `ollama` 两类 provider；当前默认专科与主持人角色指向云端 `gpt-6.1-sol`（主持人 `reasoning_effort: medium`、专科 `low`），独立 `reporter` 角色指向 `gemini-4-neon`（`timeout: 240.0`）负责按经典锁定骨架撰写中文会诊纪要，参考指南列表由代码确定性折叠渲染），换模型只需修改对应角色的 `profile` 名；RAGFlow 检索参数见 `configs/ragflow.yaml`，本地 `MLX-Reason-CT` 参数见 `configs/ct_reader.yaml`，`TotalSegmentator` 定量测量参数见 `configs/ct_quant.yaml`（调用独立 `totalseg` conda 环境）。

---

## 常用命令速查

```bash
# 运行全量自动化测试
/opt/anaconda3/envs/ILD/bin/python -m pytest -q

# Intake 确定性解析 ild-record/3.1 JSON 与非对称视图投影
python -m intake.cli data/cases/case_01.json

# 专科独立初评 CLI（支持 CaseViews JSON 或 ild-record/3.1 JSON）
python -m agents.pulmonology_agent.cli data/cases/case_01.json
python -m agents.rheumatology_agent.cli data/cases/case_01.json
python -m agents.pathology_agent.cli data/cases/case_01.json
python -m agents.radiology_agent.cli data/cases/case_01.json --dicom data/images/case_01

# 影像批量只读预检（检查病例匹配、非胸/衍生过滤、呼吸相/对比剂告警与双路选片）
python agents/radiology_agent/audit_images.py

# 影像医生现场交互演示（默认复用视觉与定量缓存；需重跑时先运行 mdd_orchestrator/clear_cache.py）
python agents/radiology_agent/demo.py

# 团队编排实验运行（推荐：在 VS Code 中直接打开 mdd_orchestrator/cli.py 点击右上角 ▶ 运行，自动读取 .env，一步选择病例名称即可自动匹配 data/images/ 同名影像运行，命令行也支持直接传病例名）
python mdd_orchestrator/cli.py
python mdd_orchestrator/cli.py "case_01"
python mdd_orchestrator/cli.py "case_01" --mode A+B+C
python mdd_orchestrator/cli.py "case_01" --no-dicom

# 清理 CT 视觉与定量磁盘缓存（可在 VS Code 中直接打开点击 ▶ 运行，不影响 outputs/mdd/ 与 outputs/radiology_demo/）
python mdd_orchestrator/clear_cache.py
python mdd_orchestrator/clear_cache.py --target all --yes

# RAGFlow 指南检索命令行调试（默认锁诊断阶段；加 --allow-treatment 开放治疗/监测/支持阶段）
python -m tools.ragflow.cli "CTD-ILD UIP pattern" --disease-domain "风湿免疫相关ILD"
python -m tools.ragflow.cli "nintedanib dose" --disease-domain "纤维化性ILD与IPF/PPF" --clinical-stage "治疗与干预" --allow-treatment
```

---

## 仓库目录结构

```text
ILD_MDDSystem/
├── README.md                    # 总入口、进度清单与命令速查
├── AGENTS.md                    # 项目级协作规则与红线
├── docs/                        # 系统设计基准（Source of Truth）
├── configs/                     # LLM、RAGFlow、ct_reader 与 ct_quant 参数配置与加载校验
├── schemas/                     # 全局共享 Pydantic 契约（case_views、specialist_opinion、radiology_reading、mdd_state、mdd_decision）
├── llm/                         # pydantic-ai 模型客户端唯一构建入口（client.py）
├── intake/                      # ild-record/3.1 确定性脱敏解析（parse）、非对称投影（project）、run 与 CLI
├── agents/                      # 专科 Agent 与共用运行时
│   ├── shared_mental_model.md   # 全队唯一静态团队规约
│   ├── specialist_runtime.py    # 专科共用工具循环、人群护栏与引用校验原语（初评与受控解封复核）
│   ├── radiology_agent/         # 影像科（agent.py、reading_sheet.py、cli.py、demo.py、audit_images.py、prompts/）
│   ├── pulmonology_agent/       # 呼吸科（agent.py、cli.py、prompts/）
│   ├── rheumatology_agent/      # 风湿免疫科（agent.py、cli.py、prompts/）
│   └── pathology_agent/         # 病理科，条件激活（agent.py、cli.py、prompts/）
├── mdd_orchestrator/            # 团队级 LangGraph 确定性编排层（支持 A / A+B / A+C / A+B+C）
│   ├── chair.py                 # 专科中立主持人（仲裁、全局证据合并与共享终判成文）
│   ├── boundary_probe.py        # 机制 B/C 共用隔离反事实决策边界探针
│   ├── mechanism_b.py           # 机制 B：可靠性感知对比证伪与 Shafer 折扣融合
│   ├── mechanism_c.py           # 机制 C：诊断与安全解耦分桶与最坏情况决策不变性门控
│   ├── workflow.py              # 6 节点 LangGraph StateGraph 与四组消融模式路由
│   ├── treatment.py             # 终判治疗段落的统一呈现
│   ├── reporter.py              # gemini-4-neon 会诊纪要撰写（锁定经典骨架、无重复可行性、折叠指南列表）与 outputs/mdd/<ablation_mode>/ 落盘
│   ├── html_renderer.py         # 离线交互产物报告渲染（支持盲评视图 / 科研审计视图）
│   ├── cli.py                   # 实验运行与四组消融参数 CLI（支持交互选择 A / A+B / A+C / A+B+C，本地对照写入 data/case_run_index.csv）
│   ├── clear_cache.py           # CT 视觉与定量磁盘缓存独立清理脚本（支持 VS Code 直接点击运行）
│   └── prompts/                 # 仲裁、证据合并、边界探针、机制 B/C、基线裁决与指南检索提示词
├── tools/                       # 影像输入与外部工具（ct_input.py、ct_metadata.py、ct_reader/、ct_quant/、ragflow/）
├── data/                        # 只读临床输入（cases/、images/）与本地敏感对照表 case_run_index.csv（不入 Git）
├── models/                      # 本地模型权重（MLX-Reason-CT，只读）
├── outputs/                     # 缓存、演示记录与运行留痕
└── tests/                       # 与模块一一对应的 pytest 单元测试
```

---

## 文档导航

- 协作规则与开发红线：[AGENTS.md](./AGENTS.md)
- 系统架构基准：[docs/SYSTEM_DESIGN.md](./docs/SYSTEM_DESIGN.md)
- 数据视角隔离与流转规范：[docs/DATA_AND_VIEW_ISOLATION.md](./docs/DATA_AND_VIEW_ISOLATION.md)
- 专科 Agent 通用设计规范：[docs/SPECIALIST_AGENT_SPEC.md](./docs/SPECIALIST_AGENT_SPEC.md)
- 术语表与禁用别名：[docs/GLOSSARY.md](./docs/GLOSSARY.md)
- 逐单开发流程与检查表：[docs/DEV_PLAYBOOK.md](./docs/DEV_PLAYBOOK.md)
