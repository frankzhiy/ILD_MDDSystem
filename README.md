# ILD 多学科会诊系统

系统综合分析间质性肺疾病（ILD）的病史、检查、影像和病理资料。专科独立初评后，主持人组织核查，形成有依据的诊断、未决问题和后续安排。研究目标是检验团队能否识别有价值的推理进展，并据此调整决策。系统用于科研和临床复核，不执行医嘱。

## 在 VS Code 启动

1. 打开项目根目录，选择 Python 解释器 `/opt/anaconda3/envs/ILD/bin/python`。
2. 在「运行和调试」中选择「ILD 会诊 · 选择病例和组别」，按 F5。输入脱敏研究编号，在集成终端选择对应病例，核对影像匹配结果。
3. 选择单组或五组配对。直接回车运行完整组。完成后，终端会显示结果目录。
4. 单例中断时选「ILD 会诊 · 继续上次中断的单例或配对」，保持研究编号、病例、影像、分组和运行配置一致。仅做工程测试可选「ILD 会诊 · 离线工程回归」。

## 运行条件

- 自动化测试使用合成病例和工具替身，无需真实服务。项目根目录执行 `python -m pytest -q`。
- 真实会诊需要授权和可用的模型、检索服务。按 [.env.example](.env.example) 在本机配置环境变量。团队入口读取根目录的 `.env`，优先使用已设置的环境变量。
- [角色配置](configs/llm.yaml)引用 `configs/models/` 中的模型预设。专科和主持人使用不同推理强度的 `qwen4-max`，独立监控使用 `gpt-6.2-sol`。指南检索使用 [RAGFlow](configs/ragflow.yaml)。
- 影像运行需要 Metal、[视觉模型](configs/ct_reader.yaml)及独立的 [totalseg 定量环境](configs/ct_quant.yaml)。可用[影像预检](agents/radiology_agent/audit_images.py)核对授权目录内的文件匹配和序列情况。
- 默认由主持人决定何时结束。团队会诊未指定探索上限时，实际时间和费用没有固定上界。运行参数及故障处理见[运行与审计](docs/元认知运行说明.md)。

## 五组运行

| 菜单 | 组别 | 独立监控反馈 | 行动选择 |
| --- | --- | --- | --- |
| 1 | `usual` 常规 | 关 | 常规仲裁、核查与综合 |
| 2 | `base` 基础 | 关 | 直接选择 |
| 3 | `feedback` 反馈 | 开 | 回应反馈后直接选择 |
| 4 | `compare` 行动比较 | 关 | 比较不同后果与现在结束的得失 |
| 5 | `full` 完整 | 开 | 回应反馈并比较行动后果 |
| 6 | `--paired` 配对 | 按组 | 同一病例分别执行五组 |

配对共用独立初评。命令行用 `--pair usual full` 只运行常规和完整两组，用 `--paired` 运行全部五组。配对中的元认知组共享首版综合，两个反馈组只在输入等价时共享首次监控。后续各组独立取证和决策。专科权限和临床安全条件在所有组中一致。

以下示例在项目根目录执行。`case_01` 表示已授权的病例文件名或路径。单例默认在 `data/images/` 匹配同名目录或 NIfTI 文件。可用 `--dicom PATH` 指定影像，确认无图时用 `--no-dicom`。

```bash
python mdd_orchestrator/cli.py case_01 --case-id STUDY-001 --mode full
python mdd_orchestrator/cli.py case_01 --case-id STUDY-001 --pair usual full
python mdd_orchestrator/cli.py case_01 --case-id STUDY-001 --paired
python mdd_orchestrator/cli.py case_01 --case-id STUDY-001 --paired --resume
python mdd_orchestrator/batch.py --cohort data/cohort.csv --mode full --limit 1
python mdd_orchestrator/batch.py --cohort data/cohort.csv --mode full --resume
python mdd_orchestrator/batch.py --cohort data/cohort.csv --pair usual full
python mdd_orchestrator/batch.py --cohort data/cohort.csv --paired
```

批量 CSV 表头为 `case_id,source_file`，编号与文件各自唯一，一行一例。单例省略 `--resume` 会开启独立运行。批次按任务身份保留完整结果，换条件可能产生新调用。

## 阅片与决策

五组共用 B 方案。影像科按医生八步框架完成全胸概览和九项固定观察，至多提名三个有图像依据的完整模式。其他序列按任务需要调阅。团队可以请影像科核实征象，只在原候选内逐对比较和改排。混合模式按一个完整候选处理。临床纪要保留一个判断，有图时定稿后一次性生成医生阅片表。无图、无可提名模式或全部依据已被推翻时如实记录未定。

所有专科及团队根据原文、反证、限制和鉴别依据做取舍。模型自评等级不参与比较。进入 Stage 3 前须逐项验证主要病因的成立路径、反证、竞争或并存解释、缺口和分歧。个体化用药另查临床安全条件。具体规则见[系统设计](docs/SYSTEM_DESIGN.md)与[开发任务书](docs/元认知开发任务书.md)。

生效协议为 `metacognition-2`。旧运行留在原目录。新协议使用自己的输出、缓存和断点，历史结果请用对应版本查阅。

## 查看结果

- 单例目录为 `outputs/mdd/metacognition-2/<组别>/`，批次为 `outputs/mdd_batch/<任务摘要前16位>/metacognition-2/<组别>/`。
- 医护人员可打开 `clinical.html` 或 Markdown 纪要。科研 HTML 展示证据、推理过程及调用，决策 JSON 和 Trace 可用于核对结构化结果。科研页切换到临床视图后，文件仍含科研材料。
- 按[数据规范](docs/DATA_AND_VIEW_ISOLATION.md)保护清单、输出、图像、日志、断点和对照表。开发病例仅供工程验证。
- 用 `python -m evaluation.paired_usage outputs/mdd_batch` 离线汇总常规与完整组的已发布配对，核对分流后请求量、行动批次、反馈及停止情况。缺组配对单列。统计口径见[运行说明](docs/元认知运行说明.md#离线核对常规与完整组)。

## 独立评价影像模式

仅在科研分析时对已完成的脱敏 Trace 运行[评价模块](evaluation/radiology.py)。参考标签和人工复核批注不进入会诊。标签文件按研究代号映射完整模式名，混合成分用 `+` 连接。缺失标签可省略或填 `null`。可选批注按运行编号列出每次实际影像复核的有效性，依次使用 `true`、`false` 或 `null`。未批注者不纳入有效率的分母。

```bash
python -m evaluation.radiology --references labels.json --annotations rechecks.json path/to/*_trace.json
```

按组输出逐例结果和汇总。初评前一、二、三项覆盖和定稿准确率按完整模式计算，另列至少一项成分相符的比例。混合成分顺序不影响完整命中。无图、无标签分别列出，有图有标签但无候选或未定计为未命中。分别统计保持、纠偏、负向改判与候选遗漏。重复运行一致率按同组、同例、同任务摘要的有图运行两两比较首选、候选集合及定稿，分母仅含两边都有该项的运行对。无分母时返回 `null`。缺少摘要者只与同样缺摘要的运行配对。分析者仍须确认采样独立及实验条件相同，配对共享的初评不能当作跨组独立重复。

## 项目文档

| 内容 | 入口 |
| --- | --- |
| 研究问题与设计依据 | [系统设计](docs/SYSTEM_DESIGN.md) · [元认知机制](docs/元认知机制改进方案.md) |
| 机制与验收标准 | [开发任务书](docs/元认知开发任务书.md) · [开发与验证](docs/DEV_PLAYBOOK.md) |
| 专科与数据权限 | [专科职责](docs/SPECIALIST_AGENT_SPEC.md) · [资料隔离](docs/DATA_AND_VIEW_ISOLATION.md) |
| 运行、恢复和字段 | [运行说明](docs/元认知运行说明.md) · [术语表](docs/GLOSSARY.md) |
