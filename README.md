# FingerprintAgent

一个可在本机运行的英文文本来源归因工作台。给它一段模型输出，它会在 Name That LLM 的 18 个候选模型中排序，展示每次工具调用的依据，并在需要时列出相似的训练段落。研究页可以根据开发集错误试验新的决策策略。仓库包含训练好的模型、检索索引、冻结评测和 HPC 实验记录。

## Kaggle 正式成绩与 V62 对比

评估按提示词分组，指标为 18 个候选模型的平均召回率（平衡准确率）。V62 代理基线使用公开预测回放 V62 的最终决策，两种方法在相同的回答上评分。

| 评估集 | 提示词数 | 回答数 | V62 代理基线 | FingerprintAgent | 绝对提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发集（五折验证） | 120 | 2,159 | 0.7206 | **0.7266** | +0.0060 |
| 预留集（固定参数后评估） | 30 | 540 | 0.7167 | **0.7315** | +0.0148 |

FingerprintAgent V1 的正式 Kaggle Public Score 为 **0.728**。12 月 3 日提交的 `59285919` 已完成评分，比 V62 的历史最佳 **0.730** 低 0.002。下一阶段的公开榜目标为 **严格超过 0.800**。[正式提交记录](competition/release/kaggle-submission.json) · [Kaggle 提交页](https://www.kaggle.com/competitions/name-that-llm/submissions)

在 2,159 条开发回答上，保留 V1 首选并补入代理模型排名最高的另外两个标签，三个候选覆盖真实标签的平均召回率为 **0.9467**。Thor 上的 GPT 5.6 配对词序分类实验净损失 9 条正确预测。下一轮将优先验证 Claude 与 GLM 的保护规则，并训练能为各候选模型独立计算文本生成概率的模型。[错误分析与实验记录](competition/release/shortlist-study.json) · [训练与提交说明](competition/README.md) · [云端预览](competition/release/kaggle-preview.json) · [Thor 回放](competition/release/verification.json)

## 启动与演示

Windows 双击 [Start-Demo.cmd](Start-Demo.cmd)。启动器会打开 [本机工作台](http://127.0.0.1:8765/)。本次交付已配置好 Python 环境，日常使用可以离线运行。换到新机器时，首次创建环境需要 Python 3.11 或 3.12，并安装 `requirements.txt` 中的依赖。

也可直接观看 [操作录屏](demo/FingerprintAgent-demo.mp4)。

1. **文本归因**。首页自动对开发集示例 1 做一次真实预测。查看前三名、展开全部 18 类，再点击「查看示例标签」。向下可见工具轨迹和带 ID 的检索证据。
2. **预算与提前停止**。在首版发布配置下，示例 1 会用完三次调用，示例 6 一次就会停止。将预算降至 1 后重跑示例 1，可以看到预算如何改变决策。也可粘贴新段落，或选择官方压缩包中的三条无标签测试输入。
3. **研究实验**。保留均衡起点和三轮预算，点击「运行实验」。逐轮查看验证错误、候选方案、目标值和采用决定。下方可以查看同预算的固定顺序、去重消融和 HPC 语言模型实验。新结果超过当前部署目标值时，后续归因会自动采用新策略。
4. **评测报告**。选择自适应、固定顺序或单工具配置，查看平衡准确率、Macro-F1、实测耗时、各类召回率和完整混淆矩阵。本页对应发布时冻结的策略。

命令行从项目根目录运行，下列命令中的 `python` 指项目环境里的 Python。

```shell
python -m fingerprint_agent serve
python -m fingerprint_agent attribute --file passage.txt --budget 2
python -m fingerprint_agent research --strategy guided --budget 3 --start balanced
python -m fingerprint_agent report
python -m unittest discover -s tests -v
```

Windows 可用 `.\.venv\Scripts\python.exe` 直接执行以上命令。Linux 或 macOS 可执行以下命令启动。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m fingerprint_agent serve
```

## 首版实测

官方有标签数据含 2,699 篇、150 个提示词。固定种子 `20261129` 将整个提示词分配到一个集合，得到训练 106 题 / 1,907 篇，开发 22 题 / 396 篇，留出 22 题 / 396 篇。每个集合均覆盖 18 个模型。增强分类器额外使用 4,020 篇带来源记录的公开输出，覆盖其中 17 类。检索库只收录官方训练部分。两个公开补充来源与处理方式见[数据说明](data/SOURCES.md)。

### 归因质量与开销

以下是冻结发布版本在 **396 篇留出段落**上的结果。耗时为本机 Windows CPU、单进程、数值库单线程、工具预热后的逐篇平均值，包含特征提取、路由、融合和证据生成。浏览器通信及 SQLite 写入发生在测量区间之外。

| 配置 | 平衡准确率 | Macro-F1 | 工具调用 / 篇 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: |
| 自适应归因 | 34.09% | 0.336 | 2.64 | 5.86 ms |
| 固定三工具 | 33.59% | 0.333 | 3.00 | 6.92 ms |
| 轻量线性分类器 | 21.46% | 0.188 | 1.00 | 0.89 ms |
| 增强分类器 | 32.58% | 0.325 | 1.00 | 3.83 ms |
| 自适应，移除检索 | 33.59% | 0.332 | 1.91 | 3.92 ms |
| 自适应，移除增强分类 | 23.99% | 0.216 | 1.91 | 3.15 ms |

自适应策略有 36 篇只调用一次，72 篇调用两次，288 篇调用三次。相对固定流程，合计省去 144 次调用（12.1%），多识别正确 2 篇。两种 Gemini Flash 版本之间双向各有 7 篇误判。约 0.5 个百分点的差距来自一次按提示词划分的评测。

### 研究模式

所有策略从同一均衡配置出发，使用三次候选试验和相同的开发集工具输出。规划器只看到聚合诊断和此前的试验结果。保留标准为 `平衡准确率 − 0.01 ×（平均工具调用 − 1）`。预算按试验轮数计，规划器自身的计算资源另计。

| 选择方式 | 开发集平衡准确率 | 工具调用 / 篇 | 目标值 | 不同试验数 |
| --- | ---: | ---: | ---: | ---: |
| 预定义顺序 | 42.42% | 2.43 | 0.4099 | 3 |
| 验证反馈驱动 | 43.18% | 2.64 | 0.4155 | 3 |
| 反馈驱动，关闭试验去重 | 43.18% | 2.64 | 0.4155 | 2 |
| Qwen 语言模型规划 | 43.18% | 2.40 | 0.4178 | 3 |

HPC 的 Slurm 作业 `915837` 在一张 NVIDIA H100 80GB 上运行 `Qwen/Qwen2.5-Math-1.5B`。每轮由模型对仍可选的实验字母进行打分，从而选择一个可执行方案。三轮依次试验提高复核门槛、扩大增强复核范围、提高增强模型权重，采用了第一和第三项。回传的决策已在本机用同一份开发数据重放核对。工作台中的「HPC 实测」打开这次运行的记录。

默认在线归因使用构建阶段由反馈驱动研究选定的 `verify` 配置。HPC 对比实验单独记录，不回写已经冻结的留出评测。

## 四个模块

| 模块 | 实现与接口 |
| --- | --- |
| 指纹与检索 | `models.py` 保留功能词、粗粒度词形和标点模式，提取词长、句长及标点频率等数值特征。`retrieve(text, k)` 返回训练样本、相似度和来源投票。 |
| 归因模型 | `predict(text, model_type)` 调用单词 TF-IDF + LinearSVC 轻量分类器，或字符 n-gram、文体 n-gram、数值特征联合训练的增强分类器。仅段落文本进入分类和检索。 |
| 评测与实验 | `data.py`、`build.py`、`research.py` 实现分组划分、开发集缓存、`analyze_errors`、`run_experiment`、基线与消融。各候选策略回放同一组工具输出，留出评测实际执行推理。 |
| Agent 协调 | `controller.py` 实现按分差、可用工具和预算决策。`research.py` 根据开发错误选择有限配置目录中的下一项实验。`workbench.py` 持久化归因摘要和完整试验记录，通过 SQLite 事务更新部署策略。 |

排名是 18 个候选中的归一化相对得分，未经概率校准。适用输入为这些候选模型生成的英文原始段落。模型家族内部的小版本区分尤其困难。人工写作、未知模型及经过翻译或重写的段落超出本次评测范围。

## 重新训练与运行 HPC 实验

可传入官方 ZIP，或含 `id,prompt_id,text,model` 的 UTF-8 CSV。按固定样本及方法构建的版本会自动复用。指定新的 `--artifacts` 目录即可独立复现。默认加入仓库内的训练补充快照，`--official-only` 可构建仅使用官方训练数据的版本。

```powershell
.\.venv\Scripts\python.exe -m fingerprint_agent --artifacts artifacts-rebuilt build --data "$env:USERPROFILE\Downloads\name-that-llm.zip"
.\.venv\Scripts\python.exe -m fingerprint_agent --artifacts artifacts-rebuilt serve --port 8766
```

发布目录包含 `tools.joblib`、`development.npz`、分组清单、界面示例、评测 JSON 和可选 HPC 记录。运行记忆位于 `.fingerprint`，按版本独立保存。归因日志记录模型、预算和耗时等摘要。原始输入段落只用于本次推断。

HPC 语言模型研究只需要 `development.npz`、`manifest.json`、`fingerprint_agent` 中的协调与研究代码，以及 `scripts/llm_research.py` 和 `scripts/research.slurm`。在集群项目目录设置环境变量，使用装有 NumPy、PyTorch 和 Transformers 的 Python 及本地模型权重。首版实测环境为 Python 3.12、PyTorch 2.9 和 Transformers 4.57。

```bash
export RELEASE_DIR=/path/to/release
export PLANNER_MODEL=/path/to/Qwen2.5-Math-1.5B
export PLANNER_NAME=Qwen/Qwen2.5-Math-1.5B
export PLANNER_PYTHON=/path/to/environment/bin/python
sbatch scripts/research.slurm
```

完成后将 `llm-research.json` 放入对应发布目录即可查看。服务也支持可选的实时语言模型端点，例如 `python -m fingerprint_agent serve --planner-url http://127.0.0.1:8080/v1 --planner-model your-local-model`。配置后，研究页会出现该规划选项。请求包含聚合错误统计、可选实验和试验记忆。
