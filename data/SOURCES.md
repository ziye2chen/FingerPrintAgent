# 数据来源

首版使用用户提供的 [Name That LLM 官方比赛数据](https://www.kaggle.com/competitions/name-that-llm/data)。官方压缩包中，只有 `train.csv` 进入训练及评测，按 `prompt_id` 划分。冻结发布版本后，演示入口另载入 `test.csv` 中最多三篇无标签段落。项目内的示例、训练检索片段和模型文件用于本地演示。

增强分类器额外使用两份公开语料。`support.csv.gz` 保留原始段落、原始标签以及带来源前缀的 ID。按每个模型的样本 ID 哈希排序，最多取 250 篇。OpenRouter 数据只保留返回模型名与标签一致的记录。两份语料共享 Extra API Passages 的独立提示词库。它们只参与增强分类器拟合。开发集、留出集、轻量分类器和检索库均取自官方训练数据。

- Will Rice，Name That LLM OpenRouter Harvest，Kaggle 归档版本 5。作者记录了请求模型、实际服务模型和服务方。[数据与采集说明](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest)
- Kaggle 用户 seyitkaangunes，Name That LLM — Extra API Passages，Kaggle 归档版本 2。作者记录了来自官方 Claude API 的输出并核对了返回的模型标识。[段落及提示词来源](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages)

两份补充数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。处理步骤和归档 SHA-256 固定在 `scripts/prepare_support.py` 中。运行 `python scripts/prepare_support.py` 可重建快照。
