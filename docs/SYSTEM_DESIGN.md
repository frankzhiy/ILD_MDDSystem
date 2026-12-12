# ILD-MDD 辅助决策系统架构设计（v1.0）

> 本文档是 `ILD_MDDSystem` 的系统设计基准（Source of Truth）。所有新增模块、Schema 定义、编排流程与消融开关均应与本文档保持一致。

---

## 1. 项目定位与范围（Scope & Non-Goals）

### 1.1 研究定位与核心科学矛盾
* **系统目标**：构建一个贴近真实临床间质性肺疾病多学科讨论（ILD-MDD）的拟真辅助决策科研原型，输入为患者大病历与胸部 HRCT，输出具备临床边界感与可解释性的决策结论。
* **常规解法（Baseline A）**：多模态 LLM + 多 Agent 模拟 MDD（各专科独立评估后直接汇总共识）。
* **核心科学矛盾**：在真实信息不完备、开源通用视觉模型存在感知短板的临床场景中，常规解法 A 容易出现双向失准：
  * **左端失准**：幻觉与过度自信（在关键证据缺失或视觉误报/漏报时强行下诊断）；
  * **右端失准**：过度小心与防御性拒答（简单约束后遇不确定性即盲目拒诊或滥开有创检查）。
* **破局思路**：在团队级编排层引入一对对称机制——**机制 B（跨学科证伪，压制幻觉与过度自信）**与**机制 C（最小充分证据门控，压制过度小心与盲目拒答）**，实现临床决策边界的双向校准。

### 1.2 明确边界（Non-Goals）
* **不做 Stage 4（治疗/处方建议）**：系统决策深度严格限定在诊断与补查阶段（Stage 1–3）。
* **不做重型生产级工程**：仅构建服务于科研对照与真人临床评测的轻量原型，采用 `pydantic-ai`（单 Agent 工具循环与结构化输出）与 `langgraph` `StateGraph`（团队级确定性编排），不引入无关的 Web 平台、微服务、权限系统、自由群聊或重型黑盒框架。
* **不重训底层 CT 视觉模型**：HRCT 阅片复用基于开源 `MLX-Reason-CT` 的 `tools/ct_reader/`，通过系统级协同补偿单模态视觉短板。
* **不做数据脱敏与数据安全模块**：所有输入病例均已由人工预处理完毕，系统设计不涉及隐私脱敏、合规审计或数据安全相关模块。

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
| `tools/ct_input.py` | DICOM 目录按序列和 `SOPInstanceUID` 去重，提取序列参数，供视觉与定量工具分别选片 | 同一实例按路径排序保留首份，按实际帧数计数。缺少实例编号时保留文件。 |
| `tools/ct_metadata.py` | 记录视觉预处理几何参数，统一生成影像科与报告的技术说明 | 与原始序列、定量测量分开呈现 |
| `tools/ct_reader/` | 现有 HRCT 纯英文 3D 视觉感知工具（封装 `MLX-Reason-CT`，含 DICOM 选片、缓存与追问会话） | 外部只读工具，仅在外部通过接口与 `configs/` 参数调用，不改动底层模型与推理 |
| `tools/ct_quant/` | 常驻 3D CT 全分辨率定量分割与几何测量工具（跨独立 `totalseg` 环境调用 `TotalSegmentator`，产出 `Q1` 与质控图） | 通过 `configs/ct_quant.yaml` 隔离调度，先于 `ct_reader` 执行并释放显存 |
| `tools/ragflow/` | 知识库向量化、Docker 部署与检索工具（ILD 指南已入库，按专科维度检索） | 外部只读工具，仅在外部通过接口与 `configs/` 参数调用，不改动底层部署与入库 |
| `data/` | 输入病例数据目录（`data/cases/` 存放大病历，`data/images/` 存放患者 HRCT） | 只读输入源，不纳入 Git 版本控制 |
| `models/` | 本地模型权重目录（`MLX-Reason-CT`） | 只读资产 |
| `outputs/` | 缓存、演示记录、双层输出与全链路 Trace 日志 | 每次运行完整留痕 |

**项目目录结构**：

```text
ILD_MDDSystem/
├── README.md                    # 仓库总入口、当前进展与命令速查
├── AGENTS.md                    # 项目级规则与红线
├── docs/                        # 系统蓝图（SYSTEM_DESIGN.md 等）
├── configs/                     # 全局配置与消融开关（llm / ragflow / ct_reader / ct_quant）
├── schemas/                     # 全局共享 Pydantic 契约（已落地 case_views、specialist_opinion、mdd_state、mdd_decision）
├── llm/                         # 共享 LLM 调用层：pydantic-ai 模型客户端构建（唯一入口）
├── intake/                      # Intake：病历客观抽取、视图隔离投影、缓存与 CLI
├── agents/                      # 各专科 Agent、共用运行时与唯一静态规约
│   ├── shared_mental_model.md   #   全队唯一静态团队规约
│   ├── specialist_runtime.py    #   专科共用运行时原语
│   ├── radiology_agent/         #   agent.py + cli.py + demo.py（医生演示）+ prompts/
│   ├── pulmonology_agent/       #   agent.py + cli.py + prompts/
│   ├── rheumatology_agent/      #   agent.py + cli.py + prompts/
│   └── pathology_agent/         #   仅在病例含已回报肺/纵隔组织病理时条件激活
├── mdd_orchestrator/            # 团队级 LangGraph StateGraph、主持人、双层输出、离线 HTML 与 Trace（强基线 A 已落地；B/C 待接入）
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
| `intake` | 6 袋分袋、视角隔离投影 | `IntakeRecord`、`CaseViews` |
| `specialist_review` | 各专科并行独立初评；病理为**条件入边**而非固定一段 | 各科 `SpecialistOpinion` |
| `chair_arbitration` | 共享板维护、机制 B 跨学科证伪、定向质询与影像 Pass 2 | 冲突记录、复核结果 |
| `evidence_merge` | 全局合并，核销局部「假缺失」，锁定全局真缺失并同步收口分歧状态 | 合并后证据集、缺口清单与更新后分歧状态 |
| `evidence_gating` | 机制 C 最小充分证据门控 | `GatingDecision`（Stage 1 / 2 / 3） |
| `emit_decision` | 双层输出与 Trace 落盘 | `MDDDecision`、叙述报告、运行留痕 |

新增节点只增名、不改序，也不存在「第几个节点」这种说法。

---

## 3. 角色与心智模型设计

### 3.1 信息解析与视角隔离路由层（Intake & View Isolation）
* **T0 预处理前提**：输入系统的病例文本均由离线人工预处理完成（已剥离本次住院定性拟诊/出院诊断/会诊结论、末尾 MDT 讨论指令与本次待讨论胸部 CT 文字描述，仅保留 T0 之前客观临床记录）；`intake` 只负责将干净的 T0 文本无损分袋与视角隔离投影。
* **防角色同质化**：不将完整原始大病历原封不动群发给所有 Agent，而是解析为结构化临床视图，按专科职责做主视图分配与受控解封流转。
* **详细规范**：多模态输入边界、Intake 6 袋分装规则、`tools/ct_reader/` 隔离边界及全生命周期信息流转权限，见 [DATA_AND_VIEW_ISOLATION.md](./DATA_AND_VIEW_ISOLATION.md)。

### 3.2 专科 Agent 与领域认知框架（Domain Mental Models）
各专科 Agent 的通用定位、提示词标准、RAG 挂载护栏与工程验收要求见 [SPECIALIST_AGENT_SPEC.md](./SPECIALIST_AGENT_SPEC.md)。总体遵循**「硬边界 + 原则驱动」**：视角隔离、专科知识库可见池与诊断阶段边界由代码与工具护栏物理锁定；红线之内不写死线性推理脚本或候选数量配额，由专科医生围绕当前病例实际线索与矛盾自适应推理和查证，并通过**强 Schema 与事实/指南溯源校验**约束输出，禁止跳过证据链直接猜测诊断名称：

1. **影像 Agent（Radiology）**
   * **选片**：同次检查中优先原生轴位，避免优先使用明确标注的呼气、俯卧或有对比剂记录的序列。优先间距规则的序列，再取层厚与层间距两者较大值更小的序列。层间距取切片位置在法向上的相邻距离中位数，缺乏足够位置时保留标签来源。采样相当时，视觉优先肺核或锐利核，定量优先常规核，再按层厚、层间距、帧数及默认显示窗排序。常见核名按厂商及通用名称识别，未知核保持未分类。选择依据记录与次优序列的首个差异。
   * **参数留痕**：DICOM 选片的 `parameters` 记录设备、重建核、层厚、实际层间距及标签、像素间距和默认显示窗。视觉序列的 `alternatives` 为同次检查的其他可用序列，其中可能含定量所用序列。视觉处理参数记录在 `CT1.ct_geometry`，原图与重采样间距由仿射矩阵计算，裁剪尺寸和 HU 截断范围按当前 MLX 处理器固定规格记录。定量测量间距来自 `ct_quant.spacing_mm`。演示及团队 Markdown、HTML 审计视图分别展示实际使用及未用序列。未标注时相不能判定未采集。
   * **工具挂载**：`tools/ct_quant/`（常驻全分辨率 3D 分割与几何测量清单 `Q1`）+ `tools/ct_reader/`（纯英文基线观察 `CT1` 与聚焦英文追问 `CT2`…）+ 影像学指南 RAG（开放全部 11 个诊断域）。
   * **独立初评（Pass 1）**：有影像时先运行 `ct_quant`，待子进程退出释放显存后，使用 [英文盲读提示词](../agents/radiology_agent/prompts/ct_overview.md) 调用 `ct_reader` 一次，仅提供图像。影像 Agent 结合 `CT1`、`Q1`、基础人口学信息与既往影像文字独立评估，按需检索指南。定量指标以 `Q1` 实测为准，视觉观察不足处保留不确定性。初评不注册 `inspect_ct`。
   * **输入视图**：HRCT 影像 + 最基础人口学锚点（年龄、性别、BMI）+ 带时间的既往历史影像客观文字（全程隔离临床拟诊、暴露史、风湿抗体及本次 CT 文字报告；缺图时如实收口并留空候选方向）。
   * **认知关注点**：扫描技术与局限评估、解剖分布（上/下叶、胸膜下/支气管血管束）、优势征象（网格/蜂窝/磨玻璃/结节）、纤维化特征、定量体积/血管/食管客观指标、伴随胸内线索、影像模式归类（UIP / NSIP / HP 等）及不确定点标注，所有推论严格绑定真实返回的 `CT*`、`Q1` 与既往历史影像 `I*` 编号。
   * **二次复核能力（Pass 2）**：支持接收其他专科或主持人发起的定向征象核查请求，带着具体医学假设重新调用阅片工具；针对本次 CT 形态征象给出证实或排除答复时须基于本轮新增定向追问编号（纯核对既往历史影像文字、纯核对 `Q1` 已测定量指标或受限改判除外）。
2. **呼吸 Agent（Pulmonology）**
   * **工具挂载**：呼吸/ILD 综合指南 RAG（物理排除风湿专属域）。
   * **输入视图**：主诉、病程急缓、带时间的既往历史影像客观文字、吸烟及职业/环境/药物暴露史、肺功能（FVC/DLCO）、血气、支气管镜/BALF 及共享全身基线。
   * **认知关注点**：起病急缓与病程时间轴意识、急性可逆及已知继发病因优先于特发性排他归类、呼吸生理与支气管镜/BALF 综合判读及指标分离警惕、具体标准按需查指南与去偏置跨科核查。
3. **风湿 Agent（Rheumatology）**
   * **工具挂载**：风湿免疫相关 ILD 与通用规范指南 RAG（可见池锁定 `风湿免疫相关ILD` 与 `通用ILD`）。
   * **输入视图**：基础锚点、1 句主诉与起病急缓、肺外自身免疫症状体征、自身抗体谱、肌酶、补体/免疫球蛋白、风湿肺外检查及共享全身基线与既往核心用药反应。
   * **认知关注点**：肺外多系统与血清学线索综合评估、肺部首发或隐匿起病警惕、检测谱覆盖度与指标特异性权衡、既往激素/免疫抑制掩盖效应识别、按证据充分度分层收口与稀疏病例不勉强归类。
4. **病理 Agent（Pathology，条件激活）**
   * **激活条件**：仅当病例存在已回报（非 `pending`）的肺组织活检或纵隔淋巴结活检（EBUS-TBNA）组织形态学记录时唤醒；无已回报病理时跳过，避免制造冗余“建议活检”噪音（BALF 常规细胞学归呼吸、唇腺活检归风湿，均不触发病理）。
   * **工具挂载**：肺活检规范、形态学分类与跨病种病理诊断指南 RAG（可见池覆盖 `通用ILD` 及除 `间质性肺异常(ILA)` 外的其余 9 个诊断域）。
   * **输入视图**：基础锚点、取样部位与方式（`sampling_context`）及肺/纵隔组织形态学记录（形态学盲读，隔离临床病史、抗体与 HRCT）。
   * **认知关注点**：标本代表性与取样方式局限评估先于模式定级、组织形态学模式与最终临床病因诊断严格区分、已查阴性/在途待回报/标本层附加检测边界及克制对待再活检。

### 3.3 主持人与团队共享心智模型（Chair & Shared Mental Model）
* **主持人（Chair / Orchestrator）**：具备 ILD 临床诊断知识背景（理解各专科证据权重与指南逻辑），但在系统职责上保持**专科中立**——不重复做呼吸专科初评，专门负责维护全局共享状态板，并执行团队级机制 B 与机制 C。
* **共享心智模型（Shared Mental Model）**：分为**静态团队规约**（全队唯一一份极简分工与视角隔离说明，落位 [shared_mental_model.md](../agents/shared_mental_model.md)，设计约束见 [SPECIALIST_AGENT_SPEC.md](./SPECIALIST_AGENT_SPEC.md)）与**动态共享状态**（`SharedMDDState`，留待 `mdd_orchestrator/` 开发时引入，维护当前已证实证据、未解分歧、证据缺口与质询记录），不做无依据的“心理揣测（Theory of Mind）”。

### 3.4 共用 RAG 指南检索策略（`tools/ragflow/`）
各专科共享同一只读检索底座（`RagFlowRetriever`），不将库内实时库存状态硬编码进提示词，通过**元数据三层分工**与**双保险专科隔离**保证检索既自适应又不越界：

* **8 字段元数据三层分工**：
  1. **系统硬护栏（代码强制，不可绕过）**：`clinical_stages` 仅开放诊断相关阶段（拦截纯治疗/康复/姑息文献）、`population` 按年龄隔离成人/儿科（禁止拿成人文献兜底儿科）、`allowed_domains` 锁定各专科合法可见池。
  2. **Agent 主动聚焦（自主决策）**：`disease_domains` 设为**必传非空列表**（限定在当前专科合法枚举内，查跨病种通用规范或呼吸生理时传 `通用ILD`）；`special_scenarios` 与 `clinical_stages` 保持可选，非必要不叠加以免小库过度筛空。
  3. **召回后标牌仲裁（不过滤，随片段展示）**：`evidence_level`、`publication_year`、`region_scope`、`doc_role` 随检索片段返回，由 Agent 按循证指南优先、同等级新优先、兼顾国际与中国口径自主裁决。
* **Strict → 受控 Fallback 执行闭环**：先按 Agent 选定条件严格检索；命中不足时自动取消可选的 `special_scenarios` / `clinical_stages` 限制，并将 `通用ILD` 与 `基础规范与标准` 并入候选池补充检索，但上述三条系统硬护栏始终生效；未检出时如实回报供 Agent 换角度追查或依托临床推理，同时通过 `output_validator` 强校验引用 `chunk_id` 必须来自本轮真实召回。
* **中英双语与防治疗泄漏**：提示词引导在问句中自然融入中英文核心术语以覆盖英文原版指南；检索提问与采信内容严格限定为诊断与检查判读依据，忽略综合指南边缘附带的治疗段落。

---

## 4. 执行范式与共享状态板（Shared State）

### 4.1 宏观确定性 Workflow + 微观受限 Loop

* **宏观层（多 Agent 之间）**：基于 `langgraph` `StateGraph` 实现**确定性状态机（Workflow / State Machine）**，由代码严格控制流转、分支与轮次上限，不使用不可控的自由群聊。
* **微观层（单专科 Agent 内部）**：基于 `pydantic-ai` 实现**受限 Tool-use Loop（Bounded Loop）**，允许 Agent 根据病例按需检索 RAGFlow 或复核影像，通过 `UsageLimits` 控制 `max_steps` 上限并强制产出强 Schema 结构化结果。

```text
CaseInput（大病历文本 + HRCT）
   │
   ▼  node: intake ────────── 6 袋分袋 → IntakeRecord → 视角隔离投影 → CaseViews
   ▼  node: specialist_review  各科并行初评（病理为条件入边，不是固定的一段）
   │      · 影像 Pass 1：ct_reader 原始盲读 → raw_ct_observation
   │      · 各科产出 SpecialistOpinion
   ▼  node: chair_arbitration   共享板 + 机制 B 跨学科证伪
   │      · 未消解且未达轮次上限 → 定向质询 / 影像 Pass 2 ──┐
   │      · 已消解或达上限 → 继续                            │
   │      ▲──────────────────────────────────────────────────┘
   ▼  node: evidence_merge      全局合并，核销局部假缺失，锁定全局真缺失并收口分歧状态
   ▼  node: evidence_gating     机制 C 最小充分证据门控 → GatingDecision（Stage 1 / 2 / 3）
   ▼  node: emit_decision       双层输出：MDDDecision(JSON) + 叙述性 MDD 报告 + Trace
```

以上节点名为状态机图节点 ID（定义见 §2.1）；`mdd_orchestrator/` 按职责拆分为 `workflow.py`、`chair.py`、`reporter.py`、`html_renderer.py`、`cli.py`，后续机制 B 与机制 C 分别独立落位 `mechanism_b.py` 与 `mechanism_c.py`。

### 4.2 核心数据契约（Contract-First，按消费方收敛）

契约链：`CaseInput → IntakeRecord → CaseViews → SpecialistOpinion → SharedMDDState → MDDDecision`。

* **已落地契约**：`CaseInput`、`IntakeRecord`、`CaseViews`、`SpecialistOpinion`、`SharedMDDState`（含 `TargetedQuery`、`QueryResponse`、`SpecialistRecheckResult`、`MergedEvidenceSummary`、`DiagnosticConclusion`、`RecommendedWorkup`、`GatingDecision`）、`MDDDecision`、`MDDRunMetrics`、`MDDTrace`。

其中 `SpecialistOpinion` 及待定契约的语义要求：

1. `SpecialistOpinion`：各专科统一的返回结构，含临床核心摘要、由病例实际线索直接溯源 `fact_id` 的推理链、按支持度排序的候选鉴别诊断（证据极缺时允许仅给宽泛方向或留空）、本域真实缺失项/不确定点、给其他专科的去偏置质询建议，以及真实采信的指南引用。
2. `SharedMDDState`：全局共享状态板，维护当前轮次、各专科最新 `SpecialistOpinion`、已识别冲突节点、质询与影像复核记录、全局证据缺口清单。
3. `MDDDecision`：最终双层输出对象（见第 7 节）。

## 5. 决策深度定义（Stage 1–3）

系统必须根据当前全局证据完备度，严格收敛到以下三个离散状态之一：
* **Stage 1（证据不足，拒绝诊断）**：核心基线缺失或跨模态存在无法消解的根本矛盾 → 明确拒诊，给出至少包含 `essential` 最小必要补查的清单（可保留 `secondary` 待排方向或空结论，禁止 `primary` 主诊断）。
* **Stage 2（初步鉴别 + 下一步检查建议）**：已有明确候选方向，但指南要求的确诊/排他关键证据缺失 → 输出 Top-K 鉴别诊断排序 + **针对性下一步检查建议及指南依据**。
* **Stage 3（MDD 明确诊断）**：多学科证据闭环、无未解决的核心冲突，已满足最小充分诊断条件 → 输出**明确 ILD 亚型诊断**及可追溯证据链。

---

## 6. 核心待研究机制（B & C）的接口定义与占位说明

> **重要开发约束与乐高式插拔原则**：机制 B 与机制 C 是本课题的核心科研创新点。两者必须在代码层面与强基线 `A` 保持**低耦合、可插拔（Lego-style）**：
> * 强基线 `A` 统一沉淀团队共享板（`SharedMDDState`）、受控解封复核派发与影像 `Pass 2` 复用通道、全局证据合并以及统一的 `GatingDecision` / `MDDDecision` / `MDDRunMetrics` 评测契约；
> * **机制 B 叠加式插拔**：开启 `A+B` / `A+B+C` 时，`mechanism_b.py` 仅在 `chair_arbitration` 节点内**叠加**于常规仲裁之上，复用同一套 `TargetedQuery` / `QueryResponse` 与专科复核通道，不入侵任何专科初评提示词或内部实现；
> * **机制 C 替换式插拔**：开启 `A+C` / `A+B+C` 时，`mechanism_c.py` 仅在 `evidence_gating` 节点内替换基线主持人裁决实现，消费相同的 `SharedMDDState` 并输出相同的 `GatingDecision` 契约，保证双层报告与评测维度在四组消融模式间完全同构。

### 6.1 机制 B（团队级 — 跨学科证伪机制，压制幻觉与过度自信）
* **职责定位**：主动暴露多专科间的隐性矛盾与集体幻觉，防止“互相附和”。
* **输入 / 输出契约**：
  * 输入：`SharedMDDState`（当前各专科 `SpecialistOpinion`）。
  * 输出：`FalsificationResult`（是否触发质询、定位到的冲突/脆弱节点或承重证据、派发给指定专科的定向质询问题或影像 Pass 2 复核指令）。
* **待研究占位说明（Placeholder）**：
  * **触发策略**：倾向于由客观结构信号（跨专科诊断冲突、推理链断裂、排他风险，或竞争假设下的承重证据脆弱性）驱动；模型自报置信度校准较差，是否及如何使用待后续实验论证，默认不作为唯一触发器。
  * **备选路线 · 层级推理图比对**：将特定问题下各专科的推理思路转化为**受限层级图结构**，由主持人比对不同专科的推理图节点与支持边，精准定位冲突或无证据跳跃节点后再发起质询。
  * **备选路线 · 已观测证据最小证伪支点（反事实删改探针）**：不依赖专科间的表面分歧，强制拉出当前主诊断 `H1` 与最强竞争诊断 `H2`；先粗筛少量候选承重证据（上限 `K_B`），再由代码在隔离沙盒中程序化删改或取反单条已观测证据，并发实测 `H1` / `H2` 是否翻转，定位“一推翻即令主诊断坍塌”的最小证伪支点。若该支点源自低可靠或受视角隔离影响的证据（如 `ct_reader` Pass 1 不确定征象），则派发定向核查或影像 Pass 2 复核。调用开销为线性 `O(K_B)`。

### 6.2 机制 C（团队级 — 最小充分证据门控，压制过度小心与盲目拒答）
* **职责定位**：在全局证据层面区分“缺了就不能断的决定性缺口”与“虽不完美但已足够决策的非决定性缺失”，精准判定系统应停在 Stage 1、Stage 2 还是 Stage 3。
* **输入 / 输出契约**：
  * 输入：`SharedMDDState`（含经过机制 B 质询/复核后的最新证据与 RAG 指南约束）。
  * 输出：`GatingDecision`（`stage: Literal[1, 2, 3]`、决定性证据缺口清单、是否允许收敛诊断的依据）。
* **待研究占位说明（Placeholder）**：
  * **备选路线 · 指南证据树下钻**：针对当前候选诊断，将临床指南诊断门槛按预设 Schema 拆解为带 `AND` / `OR` 逻辑的**证据树/图结构**，把病例已有证据与各科上报的缺失项映射到不可再分的**最小原子叶子节点（已证实 / 已排除 / 缺失）**，核销已被 `OR` 替代或仅用于严重度评估的辅助项后，基于叶子节点满足度给出客观门控结论。
  * **备选路线 · 缺失证据最坏情况决策不变性检验（反事实代入探针）**：与机制 B 的已观测证据删改构成严格对偶，无需预建静态图或树。在核销跨科假缺失后，由代码对剩余原子缺失项（共 `|M|` 项）并发执行隔离沙盒检验——逐项代入针对 `(H1, H2)` 最不利的临床合理结果，结合指南片段评判主诊断是否翻转，收敛出**最小翻转集**（若单项均未翻转，放行 Stage 3 前追加一次同向联合最坏情况检验以防多域联合漏判，仍保持线性开销 `O(|M|)`）。翻转集为空则输出 Stage 3；存在极小翻转集（兼顾无创优先）则输出 Stage 2 并仅建议该集合；基线严重残缺导致无法锚定稳定候选方向则输出 Stage 1 拒诊。

---

## 7. 消融开关、双层输出与可复现规范

### 7.1 实验消融配置（Ablation Flags）
系统编排器必须支持通过顶层配置干净切换以下四组对照实验，且切换时**底层专科 Agent 定义与知识库保持完全不变**：
* `A`（强基线，Strong Baseline）：多专科独立初评 → 主持人组织常规多学科仲裁与受控解封定向核查（自动核销可在共享板直接回答的跨科疑问，对未解疑问与显性分歧派发去偏置核查及影像 `Pass 2`，不做主动跨学科证伪）→ 全局证据合并核销假缺失 → 主持人常规综合判定 `Stage 1–3`（关闭 B 与 C）。
* `A + B`：在强基线 `A` 常规讨论之上叠加团队级机制 B 跨学科证伪，关闭 C 门控。
* `A + C`：保留强基线 `A` 常规讨论（关闭 B 证伪），在 `evidence_gating` 节点切入团队级机制 C 最小充分证据门控。
* `A + B + C`：完整双向校准系统（叠加 B + 切入 C）。

### 7.2 双层输出（Dual-Layer Output）与离线交互报告
* **结构化层（`decision.json`）**：用于自动化客观指标与消融评测，包含 `ablation_mode`、`final_stage (1-3)`、`stage_rationale`、`conclusions`（区分 `primary` 主结论与 `secondary` 次要观点，每条均附**跨专科事实/CT 观察编号 `supporting_fact_ids`**、参会白名单内支持专科、限制点与真实一致的指南引用）、`recommended_workups`（含优先级与指南依据）、`resolved_conflicts`、`unresolved_conflicts`、`resolved_false_gaps`、`pending_gaps`、`true_gaps`、`cited_guideline_ids` 与 `MDDRunMetrics`。
* **叙述层（`report.md`）**：采用**「骨架代码锁定 + 逐段临床润色」**，由 `reporter` 模型逐段产出流畅临床叙述后，由代码确定性锁定 `Stage`、主次结论名称与定位、参会专科列表、检查项目与优先级及全量去重采信指南书名拼装成文，并拦截结论极性反转与治疗越界。
* **离线交互产物报告（`report.html`）**：单文件零外部依赖 HTML，支持**「临床盲评视图」**（隐藏消融模式与审计元数据）与**「科研审计视图」**一键切换，可展开查看主次结论逐点事实/CT 观察原文溯源与指南原文片段、各专科初评与复核前后对比、每轮仲裁质询记录、假缺失核销及 `raw_ct_observation`。

### 7.3 可复现与 Trace 日志
每次病例运行在 `outputs/mdd/<case_id>_<ablation_mode>_<timestamp>/` 下完整落盘 `decision.json`、`report.md`、`report.html` 与 `trace.json`（含 `run_id`、时间戳、消融模式、各角色模型非敏感参数、各专科初评与复核前后 `SpecialistOpinion`、仲裁轮次记录、RAGFlow 召回片段原文、`tools/ct_reader` 原始返回 `raw_ct_observation`、`MDDRunMetrics` 与最终 `MDDDecision`）。
