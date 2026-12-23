# ILD-MDD 科研原型（ILD_MDDSystem）

面向间质性肺疾病多学科讨论（ILD-MDD）的辅助决策科研原型。输入结构化 `ild-record/3.1` 病例 JSON（零 LLM 确定性解析、自动脱敏剥离 `registration`）与胸部 3D HRCT DICOM，经**非对称临床隔离（C1）**路由后由专科 Agent 独立初评，在团队级编排层通过主持人仲裁（可独立启用机制 B 和 C）收敛至临床三档决策深度（`Stage 1–3`：材料不足补查 → 初步判断与带可行性评估的下一步检查 → 明确多学科诊断与完整治疗方案）。

---

输入前按[数据规范](docs/DATA_AND_VIEW_ISOLATION.md)完成 T0 截断和人工清洗。程序剥离姓名并替换影像 UID，病例编号默认保留登记号，实验可用 `--case-id` 指定研究编号。导出的视图不保存本地路径，重新使用时可通过 `--dicom` 指定影像。影像初评独立盲读，复核可结合定向临床事实与待验证假设。单例无图时直接登记影像缺项，跳过阅片和影像复核，诊断深度由可用证据决定。指定的影像路径无效、影像会话建立失败或必需的定量失败时停止本次会诊。影像准备通过后才并行启动各科初评。

已回报、在途和未提供的资料分开传递。部分肺功能保留已测值和剩余缺项。组织取材情况、病理正文与待回报的追加检查分别处理。年龄不能确定适用人群时暂停指南检索，继续核对本例可用资料。待回报项目在临床纪要中可追踪，治疗启动前提尚未核实时保留限制。

专科按各自的临床框架完整评估，影像科初评和复核共用[八步阅片框架](agents/radiology_agent/prompts/clinical_reasoning.md)。团队根据各科实际可见材料提出复核问题，交流结论和直接依据，纪要分别呈现综合判断及各参会专科的署名意见。主持人可以把核实后的影像或书面病理事实交给依赖该事实的临床专科复议，保留原意见供审计。跨领域诊断依据由主持人查证，分歧的核心属性保持不变，另记当前影响。四组消融均独立保留已确认的肺部病变、影像模式和病因判断。分析新版决策 JSON 时，`conclusions` 中的 `phenotype` 表示已确认的肺部病变，`primary` 和 `secondary` 表示主次诊断观点，`working_pattern` 保存影像模式，混合模式的组成见 `pattern_components`。

Stage 1、2 不给新治疗方案。Stage 3 可包含具体剂量，须有可核对的指南原文，个体化建议还须满足患者安全条件。条件未齐时列参考方案与缺项，无可靠剂量依据时说明暂缓原因。科研输出需临床复核。

四组共享多序列调阅。影像科从同次检查的可用目录中选择主序列，初评与复核都可按需查看其他序列，记录每条观察对应的图像和原始问答。只提供部分影像时照常阅片。系统分别核对呼吸相和体位，确认缺失的写明“本次未提供”，标注不足时保留可调阅图像并说明无法确认。定量测量独立选片。未解决的核心分歧可单独安排定向复核，检查与安全事项在纪要中分列。

临床盲评单独使用每组目录中的 `clinical.html`。该页与临床 Markdown 均显示检查项目和执行条件。检查的决策依据留在科研记录中。分发前另行随机编号并复核自由文本。带运行标识的 HTML 仍有切换至科研审计的入口。结构化决策、阶段、机制审计和原始证据保留在 JSON 与科研视图。新版专科意见、复核和 B/C 审计契约有变化，旧结果请按生成时的版本读取。[机制与消融说明](docs/SYSTEM_DESIGN.md)

## 当前进展

基线 A 用于代表常规多智能体会诊。A 的可靠性、B 和 C 各自及联合使用的效果均待验证。已确认的[研究目标](docs/SYSTEM_DESIGN.md)与待试评的[临床评价方案](docs/CLINICAL_EVALUATION.md)分别记录。

[全流程审查、修改与验收计划](docs/REVIEW_PLAN.md)记录变更范围、离线验收结果和后续实验边界。当前功能以本页及系统设计为准。

| 状态 | 模块 / 能力 | 说明 |
| :--- | :--- | :--- |
| ✅ 已完成 | 契约基线（`schemas/`） | `CaseInput`、`StructuredCaseRecord`、`CaseViews`、`ClinicalSharedView`、`SpecialistOpinion`、`HRCTReadingRecord`、`SharedMDDState`（含 `RecommendedWorkup.feasibility_note`、`TreatmentGuidance`）、`MDDDecision`、`MDDTrace` |
| ✅ 已完成 | 配置与模型入口（`configs/`、`llm/`） | `llm.yaml`（按角色引用 `configs/models/<profile>.yaml` 预设，无 `intake` LLM 角色，`reporter` 独立指向 `gemini-4-neon`）、`ragflow.yaml`、`ct_reader.yaml`、`ct_quant.yaml` 校验与 `llm/client.py` 唯一构建入口（含步数/重试/Token 留痕） |
| ✅ 已完成 | Intake（`intake/`） | `ild-record/3.1` JSON 确定性解析（`parse.py`，自动脱敏与三态缺失）、非对称临床隔离投影（`project.py`）、`run.py` 与 CLI |
| ✅ 已完成 | 外部工具与适配（`tools/`） | `ct_reader/`（3D HRCT 盲读与追问会话）、`ct_quant/`（TotalSegmentator 原图定量测量 `Q1`：三档 HU 衰减区间、密度分布直方图及大血管/食管/五肺叶质控图）与 `ragflow/`（分级阶段门控：专科/仲裁锁诊断阶段，主持人终判与 Stage 3 开放全阶段含治疗与监护指南） |
| ✅ 已完成 | 四科独立初评与受控解封复核（`agents/`） | 影像（Pass 1 简洁盲读 `CT1` + `CT2`–`CT6` 结合 `Q1`，后置回填 `HRCTReadingRecord` 并校验 Pass 2 `limited_by_exam` 一致性）、呼吸与风湿（共享脱敏临床+化验，各自守住专科主轴并前置可行性评估）、病理（条件激活，按标本类型给足判断）、全科 `fact_id` 与指南引用强校验及静态团队规约 |
| ✅ 已完成 | 影像交互演示与预检（`agents/radiology_agent/`） | 面向医生现场核对的交互式影像评估（`demo.py`，主展示模式结论、定量清单、质控图与单轮上限 5 次有界追问）及只读批量 DICOM 预检脚本（`audit_images.py`） |
| ✅ 已完成 | 团队编排与双层输出（`mdd_orchestrator/` · 基线 `A`） | `LangGraph StateGraph`、主持人仲裁与证据合并、Stage 1–3 临床闭环裁决（Stage 3 由主持人提供完整治疗方案）、跨轮分歧追踪、`reporter` 撰写简短综合判断，直接保留各参会专科最终意见与主持人定稿安排、急症项目优先且只列一次，按「病例编号_时间_模式_run_id」统一命名目录及科研 HTML、会诊 Markdown、决策与留痕 JSON，另存独立盲评页 `clinical.html`及实验 CLI |
| 已实现，待临床验证 | 科研机制与配对消融 | [机制 B](mdd_orchestrator/mechanism_b.py)追踪关键依据，集中核实证据质量和解释范围，包括各科引用的影像细节是否实际记录。更正的影像所见用于后续独立评估，保留原始出处。[机制 C](mdd_orchestrator/mechanism_c.py)独立探索病因，审查正向依据及反证。核对诊断检查的实际指征后，逐项评估结果对病因判断的影响。四组均可单独运行，也可共享同一次常规讨论。 |


---

## 环境与凭据准备

1. 使用 conda 环境 `ILD`（Python 解释器路径：`/opt/anaconda3/envs/ILD/bin/python`）。
2. 复制根目录 `.env.example` 为 `.env` 填入凭据（`RAGFLOW_API_KEY`；仅当切换至云端 `apiyi` 预设时需要 `APIYI_API_KEY` / `APIYI_BASE_URL`，本地 `ollama` 预设默认直连 `http://localhost:11434/v1`，可选 `OLLAMA_BASE_URL` 覆盖）。团队 CLI 会自动加载根目录 `.env`，保留已有环境变量。运行独立专科或工具时先在 shell 中导入。

```bash
set -a; source .env; set +a
```

3. 影像初评、团队运行与演示共用 `tools/ct_input.py` 对 DICOM 目录按实例去重、过滤衍生与非胸部序列、做轻量物理抽样与跨采集呼吸相校验，并按临床层厚分档与重建核分别选片（保留仅有 5mm 等厚层的病例，多于一次胸部检查时报错要求人工确认）。原始序列、视觉预处理、定量测量及未用序列见 JSON 留痕和报告，详见 [影像输入规则](docs/SYSTEM_DESIGN.md)。批跑前可用 `agents/radiology_agent/audit_images.py` 执行只读批量预检。初评保留[全胸盲读](agents/radiology_agent/prompts/ct_overview.md)和五项固定预读。团队命令行的 `--max-ct-probes` 分别限制每次初评和复核的自主补问。设为零仍保留固定五问。省略时初评补问按角色步数限制，复核受原工具循环步数限制。
4. [角色配置](configs/llm.yaml) 通过 `profile` 引用 `configs/models/<profile>.yaml`，支持 APIYI 与本地 Ollama。专科默认使用 `qwen4-max` 低档推理，主持人的仲裁、B 选取、合并、C 审查及终判均使用同一模型中档推理。独立评估使用 `gpt-6.2-sol` 中档推理，名称等价判断用低档。综合意见仍由 `gemini-4-neon` 撰写。RAGFlow 检索参数见 `configs/ragflow.yaml`，本地 `MLX-Reason-CT` 参数见 `configs/ct_reader.yaml`，`TotalSegmentator` 定量测量参数见 `configs/ct_quant.yaml`（调用独立 `totalseg` conda 环境）。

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

# 团队会诊。无参数启动交互菜单，传病例名时默认运行 A 组并允许使用已有影像缓存。
python mdd_orchestrator/cli.py
python mdd_orchestrator/cli.py "case_01"
python mdd_orchestrator/cli.py "case_01" --mode A+B+C
python mdd_orchestrator/cli.py "case_01" --mode A+B+C --resume
python mdd_orchestrator/cli.py "case_01" --mode A+B+C --fresh
python mdd_orchestrator/cli.py "case_01" --no-dicom

# 按本地清单逐例运行，从原片开始。同一命令可以重启未完成批次。
python mdd_orchestrator/batch.py
python mdd_orchestrator/batch.py --paired

# 同一次会诊的四组配对消融。若中断，使用相同参数加 --resume
python mdd_orchestrator/cli.py "case_01" --paired
python mdd_orchestrator/cli.py "case_01" --paired --resume

# 清理 CT 视觉与定量磁盘缓存（可在 VS Code 中直接打开点击 ▶ 运行，不影响 outputs/mdd/ 与 outputs/radiology_demo/）
python mdd_orchestrator/clear_cache.py
python mdd_orchestrator/clear_cache.py --target all --yes

# RAGFlow 指南检索命令行调试（默认锁诊断阶段；加 --allow-treatment 开放治疗/监测/支持阶段）
python -m tools.ragflow.cli "CTD-ILD UIP pattern" --disease-domain "风湿免疫相关ILD"
python -m tools.ragflow.cli "nintedanib dose" --disease-domain "纤维化性ILD与IPF/PPF" --clinical-stage "治疗与干预" --allow-treatment
```

### 在 VS Code 中运行和续跑

选择已安装项目依赖的 Python 环境，打开 [cli.py](mdd_orchestrator/cli.py)，点击右上角的“在终端中运行 Python 文件”。输入列表序号、病例名或文件名末尾以空格分隔的登记号，再选择消融组。第 4 项是单独运行 A+B+C，第 5 项是四组配对消融。程序会读取项目根目录的 `.env` 并匹配同名影像。新增 CT 观察需要在能访问 Metal GPU 的 Mac 环境运行。

**批量运行**。在 VS Code 中打开 [batch.py](mdd_orchestrator/batch.py)，用本机 ILD 环境点击运行。默认按本地 `data/cohort.csv` 的顺序执行 A+B+C。清单为 UTF-8 CSV，两列分别为 `case_id`（研究编号）和 `source_file`（病例文件名）。病例与同名影像放在 `data/cases/` 和 `data/images/`。清单不含医生标签。启动前逐行检查清单、重复编号、重复文件、病例结构和配图情况。每例使用独立影像目录。保持病例、影像、配置、提示词和实验参数不变时，失败后再次点击会跳过已完成的病例，从断点继续。修改项目 Python 源码、提示词或模型配置后会产生新的任务标识。重新启动批量入口可能重新计费。缺图时停止。结果保存到 `outputs/mdd_batch/`。可用 `--cohort` 指定另一份清单，用 `--mode` 选单组或 `--paired` 选配对。独立重复实验请用 `--output-dir` 指定新的输出目录。

如终端设置了 SOCKS 代理，请在所选解释器安装 HTTPX 的可选依赖 `python -m pip install 'httpx[socks]'`。使用 HTTP 或 HTTPS 代理无需这项依赖。

配对时，四组共用常规讨论，A 与 A+C 共用一次证据合并，A+B 与 A+B+C 共用一次 B 审查和对应的合并结果。各组单独终判并生成报告。决策 JSON 与 Trace 用 `pair_id` 关联。中断后重新选择第 5 项，按回车续跑。程序核对任务身份与五份产物后跳过已完成组，恢复未完成组中已成功的调用。单组和配对续跑均可在发布后中断时补登记索引。文件残缺、内容不一致时明确报错。新一组独立采样用 `--paired --fresh`。

遇到已识别的网关断流，程序会自动重试，最多两次。中断后修复问题，再次选择相同病例和消融组，看到续跑提示时按回车。已完成的模型调用会从本地恢复，未完成的调用会重新执行。续跑前请保留影像缓存。

命令行指定病例时，`--resume` 只接受匹配的未完成任务，找不到就退出。`--fresh` 从原片重算视觉观察和定量，并隔离本次会诊的断点。正常单例运行仍可复用全局影像缓存。详见[断点与实验统计](docs/SYSTEM_DESIGN.md#75-中断恢复与实验统计)。

---

## 仓库目录结构

```text
ILD_MDDSystem/
├── README.md                    # 总入口、进度清单与命令速查
├── AGENTS.md                    # 项目级协作规则与红线
├── docs/                        # 系统设计基准（Source of Truth）
├── configs/                     # LLM、RAGFlow、ct_reader 与 ct_quant 参数配置与加载校验
├── schemas/                     # 全局共享 Pydantic 契约（case_views、specialist_opinion、radiology_reading、mdd_state、mdd_decision）
├── llm/                         # 模型客户端（client.py）与未完成会诊的本地断点（checkpoint.py）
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
│   ├── mechanism_b.py           # 机制 B 的证据可靠性审查与定向复核
│   ├── mechanism_c.py           # 机制 C 的病因探索、实证审查与缺项压力测试
│   ├── workflow.py              # LangGraph 状态机与配对分支
│   ├── treatment.py             # 终判治疗段落的统一呈现
│   ├── reporter.py              # 综合判断、各科署名意见和临床安排与 outputs/mdd/<ablation_mode>/ 落盘
│   ├── html_renderer.py         # 离线交互产物报告渲染（默认临床纪要，可切换科研审计视图）
│   ├── cli.py                   # 实验运行与四组消融参数 CLI（支持独立运行、配对消融与续跑，本地对照写入 data/case_run_index.csv）
│   ├── batch.py                 # 按本地病例清单执行有图单组或配对会诊，自动续跑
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
