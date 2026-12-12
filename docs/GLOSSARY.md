# 术语表

> 一个概念只允许一个词。新增术语必须先在本表登记再使用；表中「禁用别名」一栏的写法一律视为错误，即使只是出现在中文注释里。

| 术语 | 定义 | 禁用别名 |
| :--- | :--- | :--- |
| 契约 Contract | `schemas/` 中的 Pydantic 类型，跨模块通信的唯一形状 | 数据结构、DTO、Model（与 ML 模型混淆） |
| 契约链 | `CaseInput → IntakeRecord → CaseViews → SpecialistOpinion → SharedMDDState → MDDDecision` | 流程、pipeline、链路 |
| 袋 Bag | Intake 的 6 类客观事实归属：基础锚点 / 既往历史影像 / 呼吸 / 风湿 / 呼吸+风湿共享 / 肺与纵隔病理 | 分桶、bucket、分类 |
| 视图 View | 某个专科能看到的输入子集，类型名统一为 `<Role>View` | 视角、view model、子集 |
| 视角隔离 | 不把完整病历群发给所有专科，只路由各自的视图 | 信息隔离、权限控制 |
| 受控解封 | 定向质询时仅对目标专科追加「己方原视图 + 己方意见 + 去偏置质询包」 | 解锁、放开权限 |
| `raw_ct_observation` | `ct_reader` 输出的纯英文客观视觉观察长文（基线 `CT1` 及追问 `CT2`…），仅影像 Agent 可见 | CT 报告、阅片结果 |
| `ct_quant`（`Q1`） | `tools/ct_quant/` 基于 `TotalSegmentator` 与原生薄层原图计算的 3D 定量测量清单（含大血管径线、肺叶容积/密度与胸段食管口径） | 定量表格、分割报告 |
| Pass 1 / Pass 2 | 影像的两次阅读：单次纯图像盲读 `CT1` 后结合 `Q1` 与既往影像文字独立初评 / 带假设定向复核。闭集，保留编号 | 第一轮、第二轮 |
| Stage 1 / 2 / 3 | 决策深度：拒诊补查 / 初步鉴别与下一步检查 / 明确诊断。闭集，保留编号；不存在 Stage 4 | 等级、阶段、等级判定 |
| 状态机节点 | `intake` / `specialist_review` / `chair_arbitration` / `evidence_merge` / `evidence_gating` / `emit_decision` | Phase、步骤、step、环节 |
| round（轮） | 一次团队质询—复核循环 | turn、iteration、循环、轮次迭代 |
| 机制 B | 团队级跨学科证伪，压制幻觉与过度自信 | 质询机制、B 模块 |
| 机制 C | 团队级最小充分证据门控，压制过度小心与拒诊 | 门控机制、C 模块 |
| 消融模式 | `A` / `A+B` / `A+C` / `A+B+C` 四组对照 | 实验组、baseline 变体 |
| `polarity` | 单条事实的状态：`positive` / `negative` / `pending` / `neutral` | 极性值、状态（与 State 混淆） |
| 假缺失 | 专科因视角隔离而上报的「缺他科信息」，全局合并后可能被核销为已查明 | 伪缺失、missing |
| 拒诊 | 系统输出 Stage 1 并给出最小必要补查清单 | 弃权、abstain（除代码标识符外） |
