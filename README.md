# ILD-MDD 科研原型（ILD_MDDSystem）

面向间质性肺疾病多学科讨论（ILD-MDD）的辅助决策科研原型。输入患者 T0 之前的大病历文本与胸部 3D HRCT，经视角隔离路由后由专科 Agent 独立初评，后续在团队级编排层通过**机制 B（跨学科证伪）**与**机制 C（最小充分证据门控）**收敛至离散决策深度（`Stage 1–3`，不含治疗方案）。

---

## 当前进展

| 状态 | 模块 / 能力 | 说明 |
| :--- | :--- | :--- |
| ✅ 已完成 | 契约基线（`schemas/`） | `CaseInput`、`IntakeRecord`、`CaseViews`、`SpecialistOpinion`、`SharedMDDState`、`MDDDecision`、`MDDTrace` |
| ✅ 已完成 | 配置与模型入口（`configs/`、`llm/`） | `llm.yaml`、`ragflow.yaml`、`ct_reader.yaml`、`ct_quant.yaml` 校验与 `llm/client.py` 唯一构建入口 |
| ✅ 已完成 | Intake（`intake/`） | 6 袋客观事实抽取、确定性视角隔离投影、磁盘缓存与 CLI |
| ✅ 已完成 | 外部工具与适配（`tools/`） | `ct_reader/`（3D HRCT 盲读与追问会话）、`ct_quant/`（TotalSegmentator 原图定量测量 `Q1` 与质控图）与 `ragflow/`（三层护栏指南检索与 CLI） |
| ✅ 已完成 | 四科独立初评与受控解封复核（`agents/`） | 影像（Pass 1 单次盲读 `CT1`，结合 `Q1` 定量测量与既往影像文字）、呼吸、风湿、病理（条件激活）独立初评、受控解封复核、全科 `fact_id` 与指南文件名一致性强校验、影像 Pass 2 定向追问约束及静态团队规约 |
| ✅ 已完成 | 影像交互演示（`agents/radiology_agent/demo.py`） | 面向医生现场核对的交互式影像评估、定量清单、测量质控图与有界追问（单轮上限 5 次）演示脚本 |
| ✅ 已完成 | 团队编排与双层输出（`mdd_orchestrator/` · 强基线 `A`） | 6 节点 `LangGraph StateGraph`、主持人仲裁与证据合并（同步收口分歧状态）、结论事实溯源与参会白名单校验、骨架锁定型叙述报告（`decision.json` + `report.md`）、离线交互报告 `report.html`、全链路 `trace.json` 与实验 CLI |
| ⏳ 待开发 | 科研机制 B / C（`mdd_orchestrator/`） | 机制 B（跨学科证伪）与机制 C（最小充分证据门控）按乐高式插拔接口接入，完善 `A+B` / `A+C` / `A+B+C` 消融对照 |

---

## 环境与凭据准备

1. 使用 conda 环境 `ILD`（Python 解释器路径：`/opt/anaconda3/envs/ILD/bin/python`）。
2. 复制根目录 `.env.example` 为 `.env` 填入凭据（`APIYI_API_KEY`、`RAGFLOW_API_KEY` 等），并在运行前由 shell 导入（程序本身不解析 `.env`）：

```bash
set -a; source .env; set +a
```

3. 影像初评、团队运行与演示共用 `tools/ct_input.py` 对 DICOM 目录按实例去重并分别选片。原始序列、视觉预处理、定量测量及未用序列见 JSON 留痕和报告，详见 [影像输入规则](docs/SYSTEM_DESIGN.md)。初评使用 [单次盲读提示词](agents/radiology_agent/prompts/ct_overview.md)，保留指南检索。团队命令行的 `--max-ct-probes` 仅控制 Pass 2。
4. 各角色模型与参数见 `configs/llm.yaml`，RAGFlow 检索参数见 `configs/ragflow.yaml`，本地 `MLX-Reason-CT` 参数见 `configs/ct_reader.yaml`，`TotalSegmentator` 定量测量参数见 `configs/ct_quant.yaml`（调用独立 `totalseg` conda 环境）。

---

## 常用命令速查

```bash
# 运行全量自动化测试
/opt/anaconda3/envs/ILD/bin/python -m pytest -q

# Intake 分袋抽取与视图投影（生成 outputs/intake/*_views.json）
python -m intake.cli data/cases/03.txt

# 专科独立初评 CLI（支持 *_views.json 或大病历 .txt）
python -m agents.pulmonology_agent.cli outputs/intake/03_views.json
python -m agents.rheumatology_agent.cli outputs/intake/03_views.json
python -m agents.pathology_agent.cli outputs/intake/03_views.json
python -m agents.radiology_agent.cli outputs/intake/03_views.json --dicom data/images/CHEN_QUAN_ZHONG/2025_09_29_10_05_06

# 影像医生现场交互演示（分别选择视觉与定量缓存，回车默认复用；加 --no-ct-cache 跳过询问并禁用两者缓存）
python agents/radiology_agent/demo.py

# 团队编排实验运行（推荐：在 VS Code 中直接打开 mdd_orchestrator/cli.py 点击右上角 ▶ 运行，自动读取 .env 并进入交互式选参菜单；也可命令行批跑）
python mdd_orchestrator/cli.py
python -m mdd_orchestrator.cli data/cases/03.txt --dicom data/images/03 --mode A
python -m mdd_orchestrator.cli data/cases/03.txt --mode A

# RAGFlow 指南检索命令行调试
python -m tools.ragflow.cli "CTD-ILD UIP pattern" --disease-domain "风湿免疫相关ILD"
```

---

## 仓库目录结构

```text
ILD_MDDSystem/
├── README.md                    # 总入口、进度清单与命令速查
├── AGENTS.md                    # 项目级协作规则与红线
├── docs/                        # 系统设计基准（Source of Truth）
├── configs/                     # LLM、RAGFlow、ct_reader 与 ct_quant 参数配置与加载校验
├── schemas/                     # 全局共享 Pydantic 契约（case_views、specialist_opinion、mdd_state、mdd_decision）
├── llm/                         # pydantic-ai 模型客户端唯一构建入口（client.py）
├── intake/                      # 6 袋客观事实抽取（extract）、视图投影（project）、缓存与 CLI
├── agents/                      # 专科 Agent 与共用运行时
│   ├── shared_mental_model.md   # 全队唯一静态团队规约
│   ├── specialist_runtime.py    # 专科共用工具循环、人群护栏与引用校验原语（初评与受控解封复核）
│   ├── radiology_agent/         # 影像科（agent.py、cli.py、demo.py、prompts/）
│   ├── pulmonology_agent/       # 呼吸科（agent.py、cli.py、prompts/）
│   ├── rheumatology_agent/      # 风湿免疫科（agent.py、cli.py、prompts/）
│   └── pathology_agent/         # 病理科，条件激活（agent.py、cli.py、prompts/）
├── mdd_orchestrator/            # 团队级 LangGraph 确定性编排层（强基线 A 已落地，B/C 待插拔接入）
│   ├── chair.py                 # 专科中立主持人（仲裁、全局证据合并与基线裁决）
│   ├── workflow.py              # 6 节点 LangGraph StateGraph 与消融模式路由
│   ├── reporter.py              # 骨架锁定 + 逐段润色防漂移叙述纪要生成与 outputs/mdd/ 落盘
│   ├── html_renderer.py         # 离线交互产物报告渲染（支持盲评视图 / 科研审计视图）
│   ├── cli.py                   # 实验运行与消融参数 CLI
│   └── prompts/                 # 仲裁、证据合并、基线裁决、指南检索与纪要撰写提示词
├── tools/                       # 影像输入与外部工具（ct_input.py、ct_metadata.py、ct_reader/、ct_quant/、ragflow/）
├── data/                        # 只读临床输入（cases/、images/，不入 Git）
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
