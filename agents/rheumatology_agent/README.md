# rheumatology_agent/

风湿免疫专科 Agent。

- **输入视图**：自身抗体谱、炎症指标、肌酶、关节/皮肤/雷诺现象等肺外系统体征。
- **认知路径**：自身免疫特征筛查 → 特异性结缔组织病或 IPAF 标准逐项比对 → 识别隐匿 CTD-ILD 线索。
- **挂载工具**：`tools/ragflow/`（CTD-ILD / IPAF 指南）。
- **预期文件**：`prompt.md`（风湿心智模型与提示词）、`agent.py`。
