# ILD-MDD 辅助决策系统架构设计（v1.0）

> 本文档是 `ILD_MDDSystem` 的系统设计基准（Source of Truth）。所有新增模块、Schema 定义、编排流程与消融开关均应与本文档保持一致。

---

## 1. 项目定位与范围（Scope & Non-Goals）

### 1.1 研究定位与核心科学矛盾
* **系统目标**：构建一个贴近真实临床间质性肺疾病多学科讨论（ILD-MDD）的拟真辅助决策科研原型，输入为结构化病例 JSON 与可选胸部 HRCT，输出具备临床边界感与可解释性的决策结论。
* **常规解法（Baseline A）**：多模态 LLM + 多 Agent 模拟 MDD（各专科独立评估后直接汇总共识）。
* **核心科学矛盾**：在真实信息不完备、开源通用视觉模型存在感知短板的临床场景中，常规解法 A 容易出现双向失准：
  * **左端失准**：幻觉与过度自信（在关键证据缺失或视觉误报/漏报时强行下诊断）；
  * **右端失准**：过度小心与防御性拒答（简单约束后遇不确定性即盲目拒诊或滥开有创检查）。
* **破局思路**：在团队级编排层引入一对对称机制——**机制 B（跨学科证伪，压制幻觉与过度自信）**与**机制 C（最小充分证据门控，压制过度小心与盲目拒答）**，实现临床决策边界的双向校准。

### 1.2 明确边界（Non-Goals）
* **决策边界**　仅设 Stage 1–3。治疗与具体用药方案归属主持人 Stage 3 终判，供临床复核，系统不执行医嘱。
* **不做重型生产级工程**：仅构建服务于科研对照与真人临床评测的轻量原型，采用 `pydantic-ai`（单 Agent 工具循环与结构化输出）与 `langgraph` `StateGraph`（团队级确定性编排），不引入无关的 Web 平台、微服务、权限系统、自由群聊或重型黑盒框架。
* **不重训底层 CT 视觉模型**：HRCT 阅片复用基于开源 `MLX-Reason-CT` 的 `tools/ct_reader/`，通过系统级协同补偿单模态视觉短板。
* **数据边界**　人工完成 T0 截断、自由文本与影像清洗。程序剥离登记信息、替换原始标识、隔离本地路径，详见[数据规范](DATA_AND_VIEW_ISOLATION.md)。

---

## 2. 现有资产与目录约定

| 目录 / 文件 | 定位与职责 | 开发约束 |
| :--- | :--- | :--- |
| `README.md` | 仓库总入口、当前进展清单与命令速查 | 随模块进展同步更新 |
| `AGENTS.md` | 项目级总纲与不可违背的工程/实验红线 | 保持精简（< 150 行），规则变更需同步审视本文档 |
| `docs/SYSTEM_DESIGN.md` | 系统架构、角色边界与核心数据契约 | 编码前必读 |
| `docs/DATA_AND_VIEW_ISOLATION.md` | 数据输入边界、Intake 分袋规范与全生命周期视角隔离权限 | 数据处理、Intake 与跨科信息流转开发必读 |
| `docs/SPECIALIST_AGENT_SPEC.md` | 四科通用的专科 Agent 定位、静态团队规约、提示词规范与验收标准 | 新建或重构任何专科 Agent 必读 |
| `docs/DEV_PLAYBOOK.md` | 逐单开发流程、交付检查表 | 改动任何模块前必读 |
| `docs/GLOSSARY.md` | 项目术语与禁用别名 | 新增术语必须先登记 |
| `tools/ct_input.py` | DICOM 目录按序列和 `SOPInstanceUID` 去重、硬过滤衍生/非胸序列、轻量物理抽样校验（含肺容积/均 HU/FOV）与跨采集物理呼吸相判定，供视觉与定量工具分别选片 | 同一实例按路径排序保留首份；保留 5mm 等厚层不丢弃；多于一次有效胸部检查时报错要求人工确认。 |
| `tools/ct_metadata.py` | 记录视觉预处理几何参数，统一生成影像科与报告的技术说明 | 与原始序列、定量测量分开呈现 |
| `tools/ct_reader/` | 现有 HRCT 纯英文 3D 视觉感知工具（封装 `MLX-Reason-CT`，含 DICOM 选片、缓存与追问会话） | 外部只读工具，仅在外部通过接口与 `configs/` 参数调用，不改动底层模型与推理 |
| `tools/ct_quant/` | 常驻 3D CT 全分辨率定量分割与几何测量工具（跨独立 `totalseg` 环境调用 `TotalSegmentator`，产出 `Q1` 与质控图） | 通过 `configs/ct_quant.yaml` 隔离调度，先于 `ct_reader` 执行并释放显存 |
| `tools/ragflow/` | 知识库向量化、Docker 部署与检索工具（ILD 指南已入库，按专科维度检索） | 外部只读工具，仅在外部通过接口与 `configs/` 参数调用，不改动底层部署与入库 |
| `data/` | 输入病例数据目录（`data/cases/` 存放结构化病例 JSON，`data/images/` 存放患者 HRCT） | 只读输入源，不纳入 Git 版本控制 |
| `models/` | 本地模型权重目录（`MLX-Reason-CT`） | 只读资产 |
| `outputs/` | 缓存、演示记录、双层输出与全链路 Trace 日志 | 每次运行完整留痕 |

**项目目录结构**：

```text
ILD_MDDSystem/
├── README.md                    # 仓库总入口、当前进展与命令速查
├── AGENTS.md                    # 项目级规则与红线
├── docs/                        # 系统蓝图（SYSTEM_DESIGN.md 等）
├── configs/                     # 全局配置与消融开关（llm.yaml + models/、ragflow / ct_reader / ct_quant）
├── schemas/                     # 全局共享 Pydantic 契约（case_views、specialist_opinion、radiology_reading、mdd_state、mdd_decision）
├── llm/                         # 共享 LLM 调用层：pydantic-ai 模型客户端构建（唯一入口）
├── intake/                      # 结构化病例确定性解析、视图隔离投影与 CLI
├── agents/                      # 各专科 Agent、共用运行时与唯一静态规约
│   ├── shared_mental_model.md   #   全队唯一静态团队规约
│   ├── specialist_runtime.py    #   专科共用运行时原语
│   ├── radiology_agent/         #   agent.py + reading_sheet.py + cli.py + demo.py + audit_images.py + prompts/
│   ├── pulmonology_agent/       #   agent.py + cli.py + prompts/
│   ├── rheumatology_agent/      #   agent.py + cli.py + prompts/
│   └── pathology_agent/         #   仅在病例含已回报肺/纵隔组织病理时条件激活
├── mdd_orchestrator/            # 团队级 LangGraph StateGraph、主持人、边界探针、机制 B/C、双层输出、离线 HTML 与 Trace
├── tools/                       # 外部非 Agent 可调用工具（ct_reader/、ct_quant/、ragflow/）
├── data/                        # 输入病例数据（cases/、images/）
├── models/                      # 本地大模型权重（只读）
├── outputs/                     # 运行结果、缓存与 Trace 日志
└── tests/                       # 与模块一一对应的自动化测试
```

### 2.1 命名约定（无序号原则）

系统结构一律不用序数描述。原因：序数没有语义，插入一步就要全局重排；而真实的 MDD 流程本身会分叉（病理是条件分支）也会回退（定向质询回到专科复核），单向递增的编号表达不了这两种情况，只能把分支藏进代码里的 `if`。

* **序数只用于闭集枚举。** 全项目唯一允许保留编号的闭集枚举是决策深度 `Stage 1–3` 与影像阅读轮次 `Pass 1 / Pass 2` —— 两者均有限、有语义且不会扩张。
* **数据用名词。** 契约链上的每一环是一个类型名，新增一环是插入类型，不改既有名字。
* **过程用动词短语。** 运行时节点名标识状态机位置，天然支持条件边与回边。
* **禁止用序数命名过程。** 不使用「Phase 0/1/2/3」「第一步/第二步」这类标签描述系统结构或文档组织。
* **开发里程碑不编号为 phase**，用版本号或完成清单。

六条状态机节点（`LangGraph StateGraph` 节点 ID）：

| 节点 | 职责 | 主要产物 |
| :--- | :--- | :--- |
| `intake` | `ild-record/3.1` JSON 确定性脱敏解析、非对称临床隔离投影 | `StructuredCaseRecord`、`CaseViews` |
| `specialist_review` | 各专科并行独立初评；病理为**条件入边**而非固定一段 | 各科 `SpecialistOpinion` |
| `chair_arbitration` | 主持人仲裁、定向核查与影像 Pass 2，可叠加机制 B | 冲突记录、复核结果 |
| `evidence_merge` | 全局合并，核销局部「假缺失」，锁定全局真缺失并同步收口分歧状态 | 合并后证据集、缺口清单与更新后分歧状态 |
| `evidence_gating` | 主持人终判，机制 C 可替换基线裁决 | `GatingDecision`（Stage 1 / 2 / 3） |
| `emit_decision` | 双层输出与 Trace 落盘 | `MDDDecision`、叙述报告、运行留痕 |

新增节点只增名、不改序，也不存在「第几个节点」这种说法。

---

## 3. 角色与心智模型设计

### 3.1 信息解析与视角隔离路由层（Intake & View Isolation）
* **输入形态**：病例临床资料采用确定性结构化 `ild-record/3.1` JSON（零 LLM 抽取、自动脱敏剥离 `registration`），配合 3D HRCT DICOM；严格区分 `inactive`（条件不适用跳过）、`missing`（应查缺失清单）与未列入 `missing` 的选填 `null`。
* **非对称临床隔离（C1）**　影像独立盲读后按临床问题复核。病理仅在有已回报的肺或纵隔组织报告时激活。呼吸与风湿共享脱敏临床及化验，初评互不可见，也不见当次影像与病理报告。
* **详细规范**：见 [DATA_AND_VIEW_ISOLATION.md](./DATA_AND_VIEW_ISOLATION.md)。

### 3.2 专科 Agent 与领域认知框架（Domain Mental Models）
各专科 Agent 的通用定位、提示词标准、RAG 挂载护栏与工程验收要求见 [SPECIALIST_AGENT_SPEC.md](./SPECIALIST_AGENT_SPEC.md)。总体遵循**「硬边界 + 原则驱动」**：视角隔离、专科知识库可见池与诊断阶段边界由代码与工具护栏物理锁定；红线之内不写死线性推理脚本或候选数量配额，由专科医生围绕当前病例实际线索与矛盾自适应推理和查证，并通过**强 Schema 与事实/指南溯源校验**约束输出，禁止跳过证据链直接猜测诊断名称：

1. **影像 Agent（Radiology）**
   * **选片**：同次检查先硬过滤衍生投影/非诊断序列（`LOCALIZER`/`SCOUT`/`MIP`/`MINIP`/`VR`/`VNC`/`IODINE`/剂量与协议截图等）及非胸部序列（结合序列描述、部位标签与轻量像素抽样粗估体内肺含气容积 `< 0.25 L` 双校验；标签误标为非胸但物理含肺的序列仍保留）。过滤后若存在多次胸部检查（多 `StudyInstanceUID`）则明确报错要求人工确认 T0。有效序列中结合中英文标签（含 `IN`/`EX`）与跨采集时间物理呼吸相判定识别吸/呼气相，并识别俯卧与对比剂线索。优选顺序：原生轴位 > 完整胸腔视野（局部小视野软降级）> 非呼气/非俯卧 > 平扫 > 间距均匀 > 临床层厚分档（黄金薄层 `0.5–1.5 mm` > 超薄 `< 0.5 mm` > 亚薄层 `1.5–3.0 mm` > 厚层 `3.0–5.5 mm` > 极厚 `> 5.5 mm`，绝不丢弃仅有厚层的病例）> 重建核（视觉优先肺核/锐利核，定量优先常规核）> 层厚与层间距细分 > 默认显示窗 > 帧数。重建核支持 GE、Siemens、Philips（含 `L`）、Canon/Toshiba、联影、东软常见核名，未知核保持未分类。选择依据记录与次优序列的首个差异。
   * **参数留痕与推理脱敏**：DICOM 选片的 `parameters` 记录设备、重建核、层厚、实际层间距及标签、像素间距和默认显示窗。视觉序列的 `alternatives` 为同次检查的其他可用序列，其中可能含定量所用序列。视觉处理参数记录在 `CT1.ct_geometry` 并通过 `format_scan_metadata` 展示于演示、Markdown 与 HTML 审计视图；而通过 `format_scan_metadata_for_agent` 喂给影像 Agent 大脑的参数仅保留临床扫描参数（排除重采样 `2×2×2 mm`、`192×192×192` 裁剪及主动告警式缺失呼气/俯卧提示）。未标注时相不能判定未采集。
   * **工具挂载**：`tools/ct_quant/`（常驻全分辨率 3D 分割与几何测量清单 `Q1`）+ `tools/ct_reader/`（纯英文基线观察 `CT1`、固定 5 项 Pass 1 多维度预读 `CT2`–`CT6` 与支持 `contrast_finding` 互斥对比式核查的 Pass 2 聚焦追问）+ 影像学指南 RAG（开放全部 11 个诊断域）。
   * **独立初评（Pass 1）与后置回填**：有影像时先运行 `ct_quant`，待子进程退出释放显存后，使用 [英文盲读提示词](../agents/radiology_agent/prompts/ct_overview.md) 调用 `ct_reader` 一次（`CT1`），再顺序执行 [Pass 1 固定预读短问](../agents/radiology_agent/prompts/ct_pass1_probes.md)（`CT2`–`CT6`），仅提供图像。影像 Agent 主推理产出纯净 `SpecialistOpinion`（专注标准化 HRCT 影像模式识别与胸内伴随线索，不越界下临床终诊）；主推理完成后由独立的无工具后置步骤 `backfill_hrct_reading` 将 `CT1`–`CT6`、`Q1`、Pass 2 定向核查问答及结论中实际观察到的征象客观回填至 `HRCTReadingRecord`（团队编排中初评结束产出 `radiology_reading_initial`，若常规仲裁发生影像 Pass 2 复核则在进入机制 B 规划前即时刷新 `radiology_reading_latest`，若无机制 B 则在 `evidence_merge` 并行更新，跳过中间轮次重复回填；扫描参数与 `Q1` 肺动脉 2D/3D 实测备注及差异提醒由代码直填，肺动脉四态判定交由影像科综合评估，不以固定阈值覆写；Pass 2 遇 `limited_by_exam` 受限征象严禁回填为 `absent`；四态征象 `明确无`/`未见报告`/`有`/`受限无法评估`，选受限无法评估时必填 `unassessable_reason`；分布项与吸气质量区分 `未明确`/`受限无法评估`，细分属性未描述标 `未细化`）供医生审阅与 Pass 2 记忆，且不写入共享板。初评不注册 `inspect_ct`。
   * **初评输入**　仅本次影像及年龄、性别，不提供当次文字报告或临床背景。缺图时说明限制并留空候选。
   * **认知关注点**　从技术条件、分布、纤维化、实质、小气道、囊性病变及伴随征象综合判断模式。影像依据须对应实际观察或测量。
   * **Pass 2**　可结合定向事实和待验证的临床假设，回答影像是否支持鉴别方向，说明维持或修订意见的依据。原始视觉工具仍只接收客观征象请求。证据约束见[专科规范](SPECIALIST_AGENT_SPEC.md)。
2. **呼吸 Agent（Pulmonology）**
   * **工具挂载**：呼吸/ILD 综合指南 RAG（物理排除 `风湿免疫相关ILD`，锁定诊断阶段）。
   * **输入视图**：与风湿共享脱敏完整临床与化验记录（`PulmonologyView`，含主诉、症状、既往史、暴露史、体征、肺功能、心超、常规检验、自身抗体与 `missing_fields`），初评不见本次 HRCT 与病理。
   * **认知关注点**：起病急缓与呼吸生理严重度/代偿状态主轴、所有检查建议前置临床可行性与安全评估（如低氧吹不动肺功能时先以脉氧/血气替代）、分层补查与克制有创取样；守住呼吸专科分工，初评不开药。
3. **风湿 Agent（Rheumatology）**
   * **工具挂载**：风湿免疫相关 ILD 与通用规范指南 RAG（可见池锁定 `风湿免疫相关ILD` 与 `通用ILD`，锁定诊断阶段）。
   * **输入视图**：与呼吸共享脱敏完整临床与化验记录（`RheumatologyView`），初评不见本次 HRCT 与病理。
   * **认知关注点**：紧扣自身免疫分层收口主轴、按表型与感染/全身状态实行分层风湿排查（区分一线基础排查与线索驱动的二线扩查）、前置有创风湿检查可行性与免疫抑制安全底座提示；初评不开药。
4. **病理 Agent（Pathology，条件激活）**
   * **激活条件**：仅当 `biopsy.biopsy_done == true` 且存在已回报的肺或纵隔组织病理结果时唤醒。空值、占位符和在途状态不激活。
   * **工具挂载**：肺活检规范、形态学分类与跨病种病理诊断指南 RAG（可见池覆盖 `通用ILD` 及除 `间质性肺异常(ILA)` 外的其余 9 个诊断域，锁定诊断阶段）。
   * **输入视图**：基础人口学锚点与医院直接给出的书面病理结果（独立形态学评估，隔离临床病史、化验与 HRCT）。
   * **认知关注点**：按标本类型给足判断（不拿外科活检标尺苛责微创活检或简略书面报告）、正面交代确立了什么与排除了什么、附加染色与再次有创活检双克制并前置耐受可行性考量；初评不开药。

### 3.3 主持人与团队共享心智模型（Chair & Shared Mental Model）
* **主持人（Chair / Orchestrator）**：具备 ILD 临床诊断知识背景（理解各专科证据权重与指南逻辑），但在系统职责上保持**专科中立**——不重复做呼吸专科初评，维护全局共享状态板（进入团队讨论后可只读查阅经过质量检查的三维定量测量清单 `Q1` 以核对客观数值与发现跨科矛盾，禁止绕过影像科直接将裸数值翻译为形态学诊断），负责基线仲裁、证据合并与终判。机制 B 与机制 C 由团队层按实验设计接入。
* **共享心智模型（Shared Mental Model）**：分为**静态团队规约**（全队唯一一份极简分工与视角隔离说明，落位 [shared_mental_model.md](../agents/shared_mental_model.md)，设计约束见 [SPECIALIST_AGENT_SPEC.md](./SPECIALIST_AGENT_SPEC.md)）与**动态共享状态**（[SharedMDDState](../schemas/mdd_state.py)，由 `mdd_orchestrator/` 维护当前已证实证据、未解分歧、证据缺口与质询记录），不做无依据的“心理揣测（Theory of Mind）”。

### 3.4 共用 RAG 指南检索策略（`tools/ragflow/`）
各专科共享同一只读检索底座（`RagFlowRetriever`），不将库内实时库存状态硬编码进提示词，通过**元数据三层分工**与**双保险专科隔离**保证检索既自适应又不越界：

* **8 字段元数据三层分工**：
  1. **系统硬护栏（代码强制，分级阶段门控）**：四个专科与主持人仲裁阶段默认锁定 `allow_treatment_stages=False`（仅开放诊断相关阶段，拦截纯治疗/康复/姑息文献）；主持人终判与 Stage 3 用药指导阶段显式开启 `allow_treatment_stages=True`（开放全阶段含 `治疗与干预`、`监测与随访`、`支持照护与转诊`，激活库内全部治疗与药学监护指南）。`population` 成人/儿科隔离与 `allowed_domains` 可见池始终强制生效。
  2. **Agent 主动聚焦（自主决策）**：`disease_domains` 设为**必传非空列表**（限定在当前专科合法枚举内，查跨病种通用规范或呼吸生理时传 `通用ILD`）；`special_scenarios` 与 `clinical_stages` 保持可选，非必要不叠加以免小库过度筛空。
  3. **召回后标牌仲裁（不过滤，随片段展示）**：`evidence_level`、`publication_year`、`region_scope`、`doc_role` 随检索片段返回，由 Agent 按循证指南优先、同等级新优先、兼顾国际与中国口径自主裁决。
* **Strict → 受控 Fallback 执行闭环**：先按 Agent 选定条件严格检索；命中不足时自动取消可选的 `special_scenarios` / `clinical_stages` 限制，并将 `通用ILD` 与 `基础规范与标准` 并入候选池补充检索，但上述三条系统硬护栏始终生效；未检出时如实回报供 Agent 换角度追查或依托临床推理，同时通过 `output_validator` 强校验引用 `chunk_id` 必须来自本轮真实召回。
* **检索范围**　专科与仲裁仅采信诊断及检查依据，主持人终判可检索治疗与监护原文。严格检索与放宽检索均在返回前复核角色可见领域。

---

## 4. 执行范式与共享状态板（Shared State）

### 4.1 宏观确定性 Workflow + 微观受限 Loop

* **宏观层（多 Agent 之间）**：基于 `langgraph` `StateGraph` 实现**确定性状态机（Workflow / State Machine）**，由代码严格控制流转、分支与轮次上限，不使用不可控的自由群聊。
* **微观层（单专科 Agent 内部）**：基于 `pydantic-ai` 实现**受限 Tool-use Loop（Bounded Loop）**，允许 Agent 根据病例按需检索 RAGFlow 或复核影像，通过 `UsageLimits` 控制 `max_steps` 上限并强制产出强 Schema 结构化结果。

```text
CaseInput（ild-record/3.1 JSON + HRCT）
   │
   ▼  node: intake ────────── 确定性脱敏解析 → StructuredCaseRecord → 非对称临床隔离投影 → CaseViews
   ▼  node: specialist_review  各科并行初评（病理为条件入边，不是固定的一段）
   │      · 影像 Pass 1：ct_reader 原始盲读 → raw_ct_observation
   │      · 各科产出 SpecialistOpinion
   ▼  node: chair_arbitration   共享板仲裁（可叠加机制 B，max_rounds 为零时跳过仲裁）
   │      · 未消解且未达轮次上限 → 定向质询 / 影像 Pass 2 ──┐
   │      · 已消解或达上限 → 继续                            │
   │      ▲──────────────────────────────────────────────────┘
   ▼  node: evidence_merge      全局合并，核销局部假缺失，锁定全局真缺失并收口分歧状态
   ▼  node: evidence_gating     主持人裁决（可替换为机制 C）→ GatingDecision（Stage 1 / 2 / 3）
   ▼  node: emit_decision       双层输出：MDDDecision(JSON) + 叙述性 MDD 报告 + Trace
```

以上节点名为状态机图节点 ID（定义见 §2.1）；`mdd_orchestrator/` 按职责拆分为 `workflow.py`、`chair.py`、`boundary_probe.py`、`mechanism_b.py`、`mechanism_c.py`、`reporter.py`、`treatment.py`、`html_renderer.py`、`cli.py`、`clear_cache.py`（独立清理 `ct_reader` / `ct_quant` 磁盘缓存）。

### 4.2 核心数据契约（Contract-First，按消费方收敛）

契约链：`CaseInput → StructuredCaseRecord → CaseViews → SpecialistOpinion → SharedMDDState → MDDDecision`。

* **已落地契约**：`CaseInput`、`StructuredCaseRecord`、`CaseViews`、`ClinicalSharedView`、`SpecialistOpinion`、`HRCTReadingRecord`（及 `HRCTReadingAssessment`、`HRCTScanInfo`）、`SharedMDDState`（含 `QueryIntent`、`TargetedQuery`、`QueryResponse`、`SpecialistRecheckResult`、`MergedEvidenceSummary`、`DiagnosticConclusion`、`RecommendedWorkup`（含 `feasibility_note`）、`MedicationPlan`、`TreatmentGuidance`、`GatingDecision`）、`MDDDecision`、`MDDRunMetrics`、`MDDTrace`。

其中 `SpecialistOpinion` 及待定契约的语义要求：

1. `SpecialistOpinion`：各专科统一的返回结构，含临床核心摘要、由病例实际线索直接溯源 `fact_id` 的推理链、按支持度排序的候选鉴别诊断（证据极缺时允许仅给宽泛方向或留空）、本域真实缺失项/不确定点、给其他专科的去偏置质询建议，以及真实采信的指南引用。
2. `SharedMDDState` 保留每轮分歧快照。分歧编号唯一，主题和核心属性跨轮及合并时不变。消解须写明依据，不可用同数替换。每个派发问题恰有一条对应答复。
3. `MDDDecision`：最终双层输出对象（见第 7 节）。

## 5. 决策深度定义（Stage 1–3）

系统必须根据当前全局证据完备度与患者安全边界，严格收敛到以下三个离散状态之一：
* **Stage 1**　无法建立初步判断。至少列一项最小必要补查。无病例证据时不列诊断，有依据时可列次要待排方向。
* **Stage 2**　已有初步判断，关键鉴别仍待核实。至少列一项候选和一项分层检查。所有检查都须写明可行性与安全前提。Stage 1、2 不给新治疗方案。
* **Stage 3**　明确诊断或高置信度工作诊断，至少一个主结论有中等或强支持，且无未解核心分歧。给出完整治疗方案。各阶段每条诊断均须引用已参会专科与真实病例证据。缺图本身不决定决策深度。

治疗方案包括选择理由、安全核查、支持与合并症管理、监测随访。逐药列出剂量、途径、频次、疗程或复评节点和调整条件，引用实际召回的治疗指南片段（可附参考摘录）。个体化建议须按药物列明安全核查结果和可追溯的临床事实，核实禁忌、相互作用和相关基线。条件未齐时仅给有依据的参考方案并列出缺项与启动条件。不宜用药或缺乏剂量依据时说明暂缓原因和复评条件。给药资料缺失本身不推翻诊断。程序校验结构、指南与事实编号及个体化安全分层，具体剂量与临床适用性仍需专业复核。

---

## 6. 核心科研机制（B & C）的解耦实现

> **乐高式插拔原则**：机制 B 与机制 C 共用隔离边界探针 `mdd_orchestrator/boundary_probe.py`（复用 `chair` 模型并压低推理强度），与强基线 `A` 完全解耦且互不导入，支持 CLI 一键切换 `A` / `A+B` / `A+C` / `A+B+C`：
> * **机制 B 叠加式插拔**（`mdd_orchestrator/mechanism_b.py`）：仅在 `A+B` / `A+B+C` 的 `chair_arbitration` 节点内于基线常规仲裁收敛后运行，最多追加 1 次主动证伪复核（单独记入 `falsification_rounds_used` 与 `round_source="mechanism_b"`），复用现有 `TargetedQuery` / `QueryResponse` 与影像 `Pass 2` 通道，零修改专科初评代码；
> * **机制 C 替换式插拔**（`mdd_orchestrator/mechanism_c.py`）：仅在 `A+C` / `A+B+C` 的 `evidence_gating` 节点内替换基线门控判定，输出硬约束给 `chair.py` 共享的 `synthesize_gating_decision`，保证 `GatingDecision`、Stage 3 治疗方案校验与下游报告在四组消融模式间完全同构。

### 6.1 机制 B（团队级 — 可靠性感知对比证伪与可靠度折扣融合）
* **职责定位**：以对比解释（$\text{CXp}$）向内探测已观测证据集，主动识别脆弱承重前提并抑制盲目共识；以 Shafer 可靠度折扣与 Dempster 正交融合在团队层补偿弱感知短板，严守角色边界且不内置病种或单征象特判。
* **输入 / 输出契约**：
  * 输入：`SharedMDDState`、团队层只读 `HRCTReadingRecord`（不透传给其他专科，守住 C1 隔离）、`raw_ct_observations` 与 `ct_quant`。
  * 契约复用：`DiagnosticAxisState.imaging_pattern` 直接复用权威 14 项 `HRCTPattern` 闭集；`ObservedEvidenceItem.sign_key` 直接复用权威 23 项 `HRCTSignKey` 闭集；`boundary_probe.py` 对 `primary_etiology` 采用通用字符清洗 + 仅字面不同且均非空时的无状态轻量语义等价判定，不维护手工病种别名表。
  * 输出：`FalsificationResult`（含基线轴状态、对比支点集、确定性可靠度 $\alpha$、定向复核请求与答复、折扣融合记录、降权支点与改判指令）。
* **核心算法**：候选承重证据抽取（上限 5 条；`disputed_axes` 强制使用简短规范标签，禁止长括号解释子句）→ 并发留一删改边界探针定位实证对比支点 → 对全部 23 项 `HRCTSignKey` 统一按 `unassessable` / `not_reported` / 明确阴性 / 阳性细分字段完整度占比（覆盖单值与列表字段）、全部 20 项极性征象的跨观察中英文矛盾检测（含简短单征象探针 `prompt` 联合极性判定）与 `limited_by_exam`（封顶 `0.35`）/ `not_recorded`（封顶 `0.50`）计算客观可靠度 $\alpha \in [0.25, 1.0]$ → 对低可靠或跨模态张力支点拦截派发最多 2 条去偏置 `verify_conflict` 复核（进入机制 B 规划前及影像复核完成后均即时刷新 `radiology_reading_latest`）→ 复核后重算各参会专科 $\alpha'$ 并执行 Shafer 折扣融合（`imaging_pattern` 轴仅采信具备 CT 一手观测权的影像科，防他科转述回音室投票；`primary_etiology` 轴按去重并发语义匹配执行多源正交融合；单源低可靠或影像前后矛盾且受限时解除原标签锁死，由主持人校验无论 `strong` 或 `moderate` 均须体现竞争/待定状态）。

### 6.2 机制 C（团队级 — 诊断与安全解耦分桶 + 最坏情况决策不变性门控）
* **职责定位**：依据 Pauker–Kassirer 双阈值与 Minimax-VoI / 溯因充分性（$\text{AXp}$）向外探测未观测缺口集，抑制防御性保守与检查单膨胀。
* **输入 / 输出契约**：
  * 输入：`SharedMDDState`（含 `merged_evidence` 与最新分歧状态）。
  * 输出：`GatingAuditResult`（分桶清单、单向与联合最坏探测记录（含 `flipped_axes` 与影像模式前后变化）、最小翻转集、安全移交项、锁定阶段与依据）以及同构 `GatingDecision`。
* **核心算法**：将 `true_gaps` 与 `pending_gaps` 解耦分桶为 `diagnostic`（上限 6 项且必填临床最不利假设；仅限真正未查/待回报且由既有客观异常线索直接驱动的单一结果，**严禁否定多维坐实阳性结果，仅当孤立单项阳性缺乏佐证且专科或机制 B 明确提示方法学复核疑问时允许进入诊断缺口评估；严禁对无对应线索空白项脑补复合剧情**）、`treatment_safety`（不翻转慢性主诊断的急症/肿瘤/安全基线，移交 Stage 3 治疗方案）、`auxiliary`、`infeasible` → 并发执行一阶最坏情况注入边界探针（有图时同步检查 `primary_etiology` 与 `imaging_pattern` 双轴翻转）收敛最小翻转集（单项均不翻转时追加一次联合最坏情况兜底检验）→ 确定性锁死 `Stage 1 / 2 / 3`（无稳定锚定或无至少中等支持候选锁 Stage 1；存在未解核心分歧或机制 B 触发修订指令、或最小翻转集非空锁 Stage 2 并仅限缩 `category="diagnostic"` 的核心检查规模，`safety_baseline` 独立分组不占诊断名额且校验禁止单条标题打包堆砌；其余锁 Stage 3），经 `output_validator` 硬校验后成文。

---

## 7. 消融开关、双层输出与可复现规范

### 7.1 实验消融配置（Ablation Flags）
系统编排器必须支持通过顶层配置干净切换以下四组对照实验，且切换时**底层专科 Agent 定义与知识库保持完全不变**：
* `A`（强基线，Strong Baseline）：多专科独立初评 → 主持人组织常规多学科仲裁与受控解封定向核查（自动核销可在共享板直接回答的跨科疑问，对未解疑问与显性分歧派发去偏置核查及影像 `Pass 2`，不做主动跨学科证伪）→ 全局证据合并核销假缺失 → 主持人常规综合判定 `Stage 1–3`（关闭 B 与 C）。
* `A + B`：在强基线 `A` 常规讨论之上叠加团队级机制 B 跨学科证伪，关闭 C 门控。
* `A + C`：保留强基线 `A` 常规讨论（关闭 B 证伪），在 `evidence_gating` 节点切入团队级机制 C 最小充分证据门控。
* `A + B + C`：完整双向校准系统（叠加 B + 切入 C）。

### 7.2 双层输出（Dual-Layer Output）与离线交互报告
* **结构化层（`<stem>_decision.json`）**：用于自动化客观指标与消融评测，包含 `ablation_mode`、`final_stage (1-3)`、`stage_rationale`、`conclusions`（区分 `primary` 主结论与 `secondary` 次要观点，每条均附**跨专科事实/CT 观察编号 `supporting_fact_ids`**、参会白名单内支持专科、限制点与真实一致的指南引用）、`recommended_workups`（含优先级与指南依据）、`resolved_conflicts`、`unresolved_conflicts`、`resolved_false_gaps`、`pending_gaps`、`true_gaps`、`cited_guideline_ids` 、`treatment_guidance` 与 `metrics`。
* **叙述层（`<stem>.md`）**：由独立 `reporter` 角色（默认 `gemini-4-neon`）按代码锁定的经典临床会诊纪要骨架撰写自然连贯的中文正文（「抬头（`case_id`、`Stage`、参会专科，不含消融模式）→ 开篇总述 → 一、综合会诊意见（引言 + 编号主次结论）→ 二、各专科会诊意见 → 三、下一步检查安排（可行性与安全前提自然融入正文，不重复拼接括号）→ 四、治疗方案与用药指导（Stage 3 原值直出）→ 五、参考指南（由代码确定性渲染为突出文献名称的折叠 `<details>` 列表，不经 reporter 扩写长摘要）」）。
* **离线交互产物报告（`<stem>.html`）**：单文件零外部依赖 HTML（与运行目录同名，便于脱离目录分发审计），抬头与 `<title>` 直接显示 `case_id`（优先登记号 `registration_number`，回退 `record_id`），支持**「临床盲评视图」**（隐藏消融模式与审计元数据）与**「科研审计视图」**一键切换，在科研审计视图下按需展开机制 B 证伪与折扣融合表、机制 C 缺口分桶与翻转审计表；在影像科评估附近独立展示**「三维定量影像分析」**（核心 KPI、五肺叶容积与三档 HU 衰减区间分布、SVG 密度分布直方图、大血管 2D/3D 差异提醒及 base64 内嵌的大血管/食管/五肺叶多平面质控图，盲评视图默认可见），并可展开查看主次结论逐点事实/CT 观察原文溯源与指南原文片段、各专科初评与复核前后对比、每轮仲裁质询记录（含 `consult` / `verify_conflict` 意图标识与 `round_source`）、假缺失核销、影像科后置回填完整结构化阅片记录以及 `raw_ct_observation`。

### 7.3 可复现与 Trace 日志
每次病例运行在 `outputs/mdd/<ablation_mode>/<stem>/`（`<ablation_mode>` ∈ `A` / `A+B` / `A+C` / `A+B+C`，`<stem>` 为 `<case_id>_<timestamp>_<safe_mode>_<run_id>`，其中 `<case_id>` 优先取登记号 `registration_number`，回退 `record_id`）下完整落盘 `<stem>_decision.json`、`<stem>.md`、`<stem>.html` 与 `<stem>_trace.json`（全链路使用同一 `case_id`，含 `run_id`、时间戳、消融模式、各角色模型非敏感参数 `llm_metadata`、外部工具非敏感运行配置 `tool_metadata`（`ragflow` / `ct_reader` / `ct_quant`）、各专科初评与复核前后 `SpecialistOpinion`、影像科初评与复核后 `HRCTReadingRecord`、仲裁轮次记录、可选 `falsification_result` 与 `gating_audit`、RAGFlow 召回片段原文（同会话向模型返回时对重复片段去重提示，Trace 保留完整召回）、`tools/ct_reader` 原始返回 `raw_ct_observation`、`MDDRunMetrics`（含 `falsification_rounds_used`、`boundary_probes_used`、各节点耗时与逐次 LLM 步数/重试/Token/思考用量 `llm_calls`）与最终 `MDDDecision`）。CLI 落盘同时将仅本地可见的 `病例编号 ↔ 原病例文件 / record_id ↔ 输出目录` 对照关系追加至 `data/case_run_index.csv`（位于 `outputs/` 之外且不入 Git）。
