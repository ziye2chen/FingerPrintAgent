# Fingerprint Agent 参赛模型

[FingerprintAgent.ipynb](release/FingerprintAgent.ipynb) 可以导入 Kaggle。它在 flexonafft 的 V62 之后运行一次类别校准，并用 Qwen3-4B-Base 的中间层表示区分候选模型。V62 的公开成绩为 0.730。本项目以 Kaggle 给新提交返回严格高于 0.730 的 Public Score 为验收条件。[V62 的参赛 notebook](https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm)

## 离线结果

| 评测 | 提示词 | 文本 | 同组代理基线 | Fingerprint Agent | 净增正确数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发集，五折验证 | 120 | 2,159 | 0.7206 | 0.7266 | 13 |
| 预留评估集 | 30 | 540 | 0.7167 | 0.7315 | 8 |

指标为 18 个模型召回率的算术平均值。开发阶段比较了 52 组设置，每组都在三种公开预测组合上评估。选定的设置在三种组合上的增益分别为 0.0060、0.0023 和 0.0037。固定参数后才评估留出的 30 个提示词。540 条回答中有 23 条预测发生改变，13 条从错误变成正确，5 条从正确变成错误，另 5 条变成了另一种错误。按提示词重抽样得到的增益 95% 区间约为 0.0000 至 0.0296。[验证记录](release/validation.json)

代理基线结合公开的折外预测和外部语料分类器。每折用其训练部分重训 PB115 似然分类器，并在验证部分回放 V62 的最终决策代码。公开特征模型沿用各自的训练折和外部数据。这种代理验证可以比较两种方法在相同回答上的差异，Kaggle 隐藏集成绩需要提交后读取。[公开预测资源](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets) · [PB115 特征](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

## 最终配置

类别校准根据整批概率估计各模型获得的概率质量。它只对原模型有合理概率的候选作有限幅度调整。新分类器使用 Qwen3 的两个中间层，分别汇总全文、功能词、标点和结尾词元的表示。开发阶段比较了按提示词建模的官方数据分类器，以及用 18,000 条外部回答训练的分类器。最终选择外部分类器，每个来源模型 1,000 条，校正权重为 0.08。权重随 notebook 分发。GLM 似然保护和上游排版约束继续参与决策。运行报告记录额外 GPU 实际处理的行数，接近 9 小时时限时其余行使用类别校准。[外部语料 v19](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) · [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)

在 55,143 条外部回答上训练的序列分类器、Qwen 词元概率统计，以及对 GLM 评分队列的修改都经过了开发集比较。发布包采用了验证选中的配置。[早期消融记录](release/sequence-ablation.json)

## 在 Kaggle 评分

1. 在参考 notebook 的版本历史中选择 V62，使用 **Copy & Edit** 创建私人副本，使其继承比赛、模型和数据挂载。[参考 notebook](https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm)
2. 在编辑器导入 [FingerprintAgent.ipynb](release/FingerprintAgent.ipynb)。保留参考版本的 47 个输入、T4 GPU 和关闭网络的设置，使用 **Save & Run All**。
3. 预览成功后，将这一版本的 `submission.parquet` 提交到 Name That LLM。在比赛的 **Submissions** 中读取 **Public Score**。公开预览的三行仅供检查输出格式。[比赛提交页](https://www.kaggle.com/competitions/name-that-llm/submissions)

使用已认证的 Kaggle CLI 时，可从项目根目录执行下列命令。`YOUR_HANDLE` 是个人资料用户名，最后一行的版本号取自刚完成运行的版本。

```powershell
python competition/prepare_upload.py YOUR_HANDLE --out .fingerprint/kaggle-upload
kaggle kernels push -p .fingerprint/kaggle-upload
kaggle kernels status YOUR_HANDLE/fingerprint-agent-ntl-calibrated-probe
kaggle competitions submit name-that-llm -k YOUR_HANDLE/fingerprint-agent-ntl-calibrated-probe -v VERSION -f submission.parquet -m "Fingerprint Agent calibrated probe" --wait
```

notebook 内嵌 V62 的 47 个版本化输入标识。CLI 元数据使用 Kaggle 提供的公开资源名和原始 Docker 镜像摘要。网页从 V62 复制可直接继承其挂载版本。

## 复现实验

本机的官方压缩包在 `C:/Users/Zie/Downloads/name-that-llm.zip`。以下命令从项目根目录运行。训练环境使用 Python 3.11、NumPy 1.26.4、SciPy 1.15.3、pandas 2.3.3、scikit-learn 1.7.2、LightGBM 4.6.0、PyArrow 20、PyTorch 2.13 CUDA、Transformers 4.57.6 和 nbformat 5.10.4。文件哈希见 [assets-lock.json](assets-lock.json)。

```powershell
$official = 'C:/Users/Zie/Downloads/name-that-llm.zip'
$assets = '.fingerprint/competition'
$trained = "$assets/trained"
python competition/fetch_public.py --assets $assets --qwen
python competition/train_sequence.py --official $official --pool "$assets/ntl_open_pool.parquet" --out $trained --write-probe-corpus
python competition/validation.py --official $official --assets $assets
python competition/activation_probe.py --input $official --model "$assets/qwen3-4b-base" --out "$trained/probe-official.npz"
python competition/activation_probe.py --input "$trained/probe-corpus.csv" --model "$assets/qwen3-4b-base" --out "$trained/probe-external.npz"
python competition/fit_probe.py --official $official --trained $trained
python competition/train_fusion.py --official $official --assets $assets --release competition/release
python competition/build_notebook.py --assets $assets --release competition/release
python competition/check_release.py --official $official --assets $assets --release competition/release
```

参赛 notebook 保留了上游作者与来源说明，新增代码及权重嵌入在最后的预测阶段。[上游 Apache 2.0 许可](release/LICENSE-Apache-2.0.txt)
