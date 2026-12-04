# Fingerprint Agent 参赛模型

参赛 notebook 在 flexonafft 的 V62 之后运行一次类别校准，并用 Qwen3-4B-Base 的中间层表示区分候选模型。Kaggle 已完成对 V1 提交 `59285919` 的评分，Public Score 为 **0.728**，V62 历史最佳为 **0.730**。下一阶段的目标是取得 **高于 0.800** 的正式 Public Score。[参赛文件](release/FingerprintAgent.ipynb) · [V1 提交记录](release/kaggle-submission.json) · [V62 的参赛 notebook](https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm)

## 离线结果

| 评测 | 提示词 | 文本 | 同组代理基线 | Fingerprint Agent | 净增正确数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发集，五折验证 | 120 | 2,159 | 0.7206 | 0.7266 | 13 |
| 预留评估集 | 30 | 540 | 0.7167 | 0.7315 | 8 |

指标为 18 个模型召回率的算术平均值。开发阶段比较了 52 组设置，每组都在三种公开预测组合上评估。选定的设置在三种组合上的增益分别为 0.0060、0.0023 和 0.0037。固定参数后才评估留出的 30 个提示词。540 条回答中有 23 条预测发生改变，13 条从错误变成正确，5 条从正确变成错误，另 5 条变成了另一种错误。按提示词重抽样得到的增益 95% 区间约为 0.0000 至 0.0296。[验证记录](release/validation.json)

代理基线结合公开的折外预测和外部语料分类器。每折用其训练部分重训 PB115 似然分类器，并在验证部分回放 V62 的最终决策代码。公开特征模型沿用各自的训练折和外部数据。这种代理验证可以比较两种方法在相同回答上的差异，Kaggle 隐藏集成绩需要提交后读取。[公开预测资源](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets) · [PB115 特征](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

## 冲击 0.800 的实验依据

2026 年 12 月 4 日复核了五折开发集的 590 个错误。取 V1 的最终标签为首选，依次补入 V62 代理概率最高的其他标签，两个候选的按类平均覆盖率为 0.8782，三个为 0.9467。在首选错误的样本中，第二候选正确的有 327 条。开发集与 Kaggle 隐藏集分别评分，候选覆盖率衡量的是理想选择器能够利用的空间。[逐组计数](release/shortlist-study.json)

| 检查的两个候选 | 两个候选符合条件的回答数 | 首选错、另一候选正确 |
| --- | ---: | ---: |
| Gemini 3.7 Flash 与 3.8 Flash | 200 | 68 |
| GPT 5.6 Luna、Sol、Terra 中任意两个 | 272 | 53 |
| 一个 Claude 与一个 GLM | 405 | 49 |

只在表中三组交换前两个候选，即使 170 次可挽回的错误全部纠正、所有原正确项都保住，开发分也仅到 0.8054。61 条 Claude 回答被判作 GLM 时全部触发了 GLM 保护规则。第一项实验应让独立证据在 GLM 似然较弱时有机会推翻该决定，同时统计损失的原正确项。第二项实验是在 HPC 上训练一个以 18 个来源标签为条件的轻量语言模型，推理时给前三候选分别计算文本的逐词生成概率。每次改动按提示词做配对验证，另用独立来源和新的提示词检验泛化。比赛的公榜和私榜模型比例不同，验证还需改变各类所占比例。[比赛评估说明](https://www.kaggle.com/competitions/name-that-llm/overview/evaluation)

已在 Jetson Thor 上用 Open Pool v19 的 1,977 组 GPT 5.6 提示词、5,931 条回答训练了一个轻量对照模型。每组三个回答来自同一数据源且有匹配的服务端模型标识。分类器学习两种模型在同一提示词下词序、用词和标点特征的差异。对相应的前两名在代理概率上相差不超过 0.10 的 83 条开发样本，它改判 42 条，纠正 13 条、改错 22 条，整体平衡准确率从 0.7266 降至 0.7225。此次实验使用开发集，未产生 Kaggle 提交。[实验代码](shortlist_study.py) · [结果](release/shortlist-study.json) · [Open Pool v19](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool/versions/19)

生成开发集预测后可复现实验。

```bash
python competition/shortlist_study.py --official /path/to/name-that-llm.zip --trained .fingerprint/competition/trained --pool .fingerprint/competition/ntl_open_pool.parquet --out shortlist-study.json
```

## 最终配置

类别校准根据整批概率估计各模型获得的概率质量。它只对原模型有合理概率的候选作有限幅度调整。新分类器使用 Qwen3 的两个中间层，分别汇总全文、功能词、标点和结尾词元的表示。开发阶段比较了按提示词建模的官方数据分类器，以及用 18,000 条外部回答训练的分类器。最终选择外部分类器，每个来源模型 1,000 条，校正权重为 0.08。权重随 notebook 分发。GLM 似然保护和上游排版约束继续参与决策。运行报告记录额外 GPU 实际处理的行数，接近 9 小时时限时其余行使用类别校准。[外部语料 v19](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) · [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)

在 55,143 条外部回答上训练的序列分类器、Qwen 词元概率统计，以及对 GLM 评分队列的修改都经过了开发集比较。发布包采用了验证选中的配置。[早期消融记录](release/sequence-ablation.json)

## 在 Kaggle 评分

1. 账号 `ziechan` 可以直接从已完成预览的私有 V1 提交。2026 年 12 月 3 日的实测输出包含 47 个输入的检查记录、25 个 GLM 分片的实际挂载路径，以及 3 条经过 GPU 探针的预测。[已验证的 Kaggle notebook](https://www.kaggle.com/code/ziechan/fingerprint-agent-ntl-calibrated-probe) · [运行记录](release/kaggle-preview.json)
2. 其他账号可用下方 CLI 创建自己的私有版本。使用网页编辑器时，从参考 notebook 的 V72 复制挂载，再导入本仓库的 V62 派生模型，选择 T4 并关闭网络。已有 V62 副本需要在 **Add Input** 中移除 `jamesliebel` 的三个旧镜像，换成下表的三个 V1 数据集，然后 **Save & Run All**。[参赛 notebook 文件](release/FingerprintAgent.ipynb) · [上游版本历史](https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm)
3. 在成功版本的 **Submit to Competition** 中选择 `submission.parquet`。Kaggle 将在隐藏集上重新运行完整模型，成绩显示在比赛的 **Submissions** 页。[比赛提交页](https://www.kaggle.com/competitions/name-that-llm/submissions)

| GLM 数据集（版本 1） | 分片数 | Kaggle 数据版本 ID |
| --- | ---: | ---: |
| [Flash](https://www.kaggle.com/datasets/tbn12321/glm53-flash-iq3xxs-segs-mirror2/versions/1) | 6 | 22817465 |
| [GLM-5.3 A](https://www.kaggle.com/datasets/tbn12321/glm53-iq3xxs-segs-a-mirror2/versions/1) | 10 | 22820298 |
| [GLM-5.3 B](https://www.kaggle.com/datasets/tbn12321/glm53-iq3xxs-segs-b-mirror2/versions/1) | 9 | 22822584 |

25 个分片共 395,698,802,464 字节。核对镜像时逐项比对了 Kaggle 存储端返回的 MD5、长度和原发布者的同名文件。notebook 启动时检查文件名、精确字节数和 GGUF v3 文件头，通过后才写预测。完整评分时使用同一组已检查的分片。文件缺失时，日志列出缺失项和数据集版本链接。[文件清单与校验值](glm-segments.json)

使用已认证的 Kaggle CLI 时，可从项目根目录执行下列命令。`YOUR_HANDLE` 是个人资料用户名，最后一行的版本号取自刚完成运行的版本。

```powershell
python competition/prepare_upload.py YOUR_HANDLE --out .fingerprint/kaggle-upload
kaggle kernels push -p .fingerprint/kaggle-upload
kaggle kernels status YOUR_HANDLE/fingerprint-agent-ntl-calibrated-probe
kaggle competitions submit name-that-llm -k YOUR_HANDLE/fingerprint-agent-ntl-calibrated-probe -v VERSION -f submission.parquet -m "Fingerprint Agent calibrated probe" --wait
```

发布文件内嵌 47 个版本化输入标识，包括 V62 的 44 个原始标识和上表的 3 个替换标识。CLI 元数据包含公开资源名和原始 Docker 镜像摘要。

新构建的文件首次做云端验证时，在 `prepare_upload.py` 命令上加 `--for-verification`。预览完成后，用 `kaggle kernels pull REF/VERSION -m` 取回同一版本的源文件和元数据，用 `kaggle kernels output REF/VERSION` 取回输出。把这两个目录分别传给 `check_cloud_preview.py --pulled` 和 `--output`，并指定 `--version` 和官方压缩包 `--official`。它会逐项复核云端代码、挂载、文件哈希以及可见测试 ID 的顺序。

## 远程 Linux 开发环境

Jetson Thor 使用 ARM64 原生 PyTorch/CUDA，项目目录是 `~/fingerprint-agent/kaggle`。GLM 服务提供三个只读数据集，文件按需向 Kaggle 存储读取，每次请求都会核对范围、长度及存储端 MD5。第二个服务按 notebook 的数字版本 ID 解析另外 43 个公开输入，包含 1,701 个文件。比赛 CSV 来自参赛压缩包，PB115 与 Qwen3-4B 可使用校验过的本地副本。Thor 使用公开数据服务取得文件，代码提交在 Kaggle 的关闭网络环境执行。

```bash
cd ~/fingerprint-agent/kaggle
systemctl --user is-active fingerprint-kaggle-glm fingerprint-kaggle-sources
venv/bin/python app/check_mounts.py input --metadata app/release/kernel-metadata.template.json
bash app/run_jetson_preview.sh
```

挂载服务使用 Linux FUSE、`fusepy==3.0.1` 和 `requests`。两个用户级服务随登录启动。公开文件目录记录资源名、版本和文件名，下载时重新取得相应版本的短期链接。更换发布版本后，运行 `venv/bin/python app/public_inputs.py --release app/release --out assets/kaggle-catalog.json`，随后重启 `fingerprint-kaggle-sources` 服务。在其他备齐输入的 Linux 目录上，`python competition/check_mounts.py /path/to/input` 可直接执行相同预检。[GLM 服务](fingerprint-kaggle-glm.service) · [其他输入服务](fingerprint-kaggle-sources.service) · [版本目录生成代码](public_inputs.py)

x86_64 的 HPC 使用 Singularity 和 Kaggle GPU 镜像。将 `competition/release` 放到 `$KAGGLE_PROJECT_DIR/app/release`，将实际比赛输入放入 `$KAGGLE_PROJECT_DIR/inputs`。在分配到的 GPU 节点运行以下命令。集群无法从公网上拉取镜像时，`KAGGLE_OCI_DIR` 可指向预先传入的 OCI 布局目录；构建前会核对镜像摘要和所有层的 SHA-256。

```bash
export KAGGLE_PROJECT_DIR="$HOME/fingerprintagent_kaggle"
bash competition/run_kaggle.sh image
bash competition/run_kaggle.sh smoke
bash competition/run_kaggle.sh notebook
```

同一发布文件已经在 Thor 上从头执行全部 32 个代码单元。该机使用 PRoot 5.5.0 映射 `/kaggle` 路径，原生运行 Python 3.12、PyTorch 2.12 和 CUDA 13.0。3 条可见样本的 ID 和预测标签与 Kaggle T4 逐项一致。单独回放的 540 条预留样本中，329 条经过 GPU 探针，最终标签全部与冻结评估记录一致。[PRoot 版本](https://github.com/proot-me/proot/releases/tag/v5.5.0) · [Thor 验证记录](release/verification.json) · [Kaggle T4 验证记录](release/kaggle-preview.json)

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
