# 拆分学习中的差分隐私标签保护

本项目在 SecretFlow 中复现论文 [Differentially Private Label Protection in Split Learning](https://arxiv.org/abs/2203.02073v1) 的二分类 TPSL，将 §3.2 的 GradPerturb 和 §4.2 的单次耦合扰动用于三份表格数据。通过隐语内置的 NormAttack 评估标签泄漏，并用独立留出集评估模型的预测能力。

## 交付内容

| 内容 | 位置 |
| --- | --- |
| 实验报告 | [`submission/TPSL-report.pdf`](submission/TPSL-report.pdf)，另附可编辑的 [`TPSL-report.md`](submission/TPSL-report.md) |
| 汇报 PPT | [`submission/TPSL-presentation.pptx`](submission/TPSL-presentation.pptx)，共 14 页并附逐页讲稿 |
| 实验代码 | 根目录的数据处理、扰动机制、双端模型、攻击评测与训练脚本 |
| 主实验结果 | [`results/runs.json`](results/runs.json)、[`runs.csv`](results/runs.csv) 和 [`summary.csv`](results/summary.csv) |
| 补充实验 | [`results/robustness/`](results/robustness/) 和 [`comparisons.csv`](results/comparisons.csv) |

报告和 PPT 的数值都能追溯到 `results/` 中的逐次记录，没有手工补写实验结果。目录内另有[数据说明](data/README.md)、[结果字段说明](results/README.md)和[提交说明](submission/README.md)。

## 课程汇报

- [演示文稿](submission/TPSL-presentation.pptx) 共 14 页，含逐页讲稿。第 3–5 页以信用卡违约预测为例讲解隐私预算、梯度扰动和 TPSL 的两路更新。第 6–9 页介绍 SecretFlow 实现、实验配置和评价指标，第 10–13 页展示攻击与防御结果。
- [实验报告](submission/TPSL-report.pdf) 和 [Markdown 源文件](submission/TPSL-report.md) 收录完整对照表、补充实验及复现方法。
- 在仓库根目录运行 `python3 analyze_results.py` 可只读核对数据指纹、逐次记录、主实验汇总表、补充实验与配对统计。该命令只需要 Python 标准库。

## 实测结果

主实验包含 90 次 SecretFlow 训练。Laplace ε=1 时，9 组同数据、同种子的配对中，Norm AUC 全部比无防御更接近 0.5。下表为三个随机种子的均值。SDA 是白盒标签推断，攻击 AUC 越接近 0.5，该打分越难区分正负类。测试 AUC 衡量留出数据上的预测排序，越高越好。

| 数据 | 无防御测试 AUC | Laplace ε=1 测试 AUC | 无防御 SDA AUC | Laplace ε=1 SDA AUC | Laplace ε=0.1 SDA AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bank` | 0.7721 | 0.7704 | 1.0000 | 0.7270 | 0.5291 |
| `credit` | 0.6963 | 0.6918 | 1.0000 | 0.7277 | 0.5288 |
| `bank_marketing` | 0.5572 | 0.5691 | 1.0000 | 0.7426 | 0.5447 |

在 ε=1 时，三套数据的 Laplace Norm AUC 为 0.559–0.567，白盒 SDA AUC 仍为 0.727–0.743。两者的差距显示，只用 Norm Attack 会低估此设置下白盒观察者能推断的标签信息。将 ε 降到 0.1 后，`bank` 和 `credit` 的 SDA AUC 更接近 0.5，测试 AUC 分别降到 0.7256 和 0.5817。`bank_marketing` 只有 905 条测试记录，其 ε=0.1 测试 AUC 的三次运行标准差为 0.0473，均值波动不足以判断加噪能提升效用。

校验程序核对了全部运行配置，以及每组的攻击批次、样本数和指标范围。全部无防御组的 SDA AUC 均为 1，90 次运行中实测 SDA AUC 与相应噪声模型的理论预测最大相差 0.0369。逐次配置与指标见 [runs.json](results/runs.json)，各方法的均值和标准差见 [summary.csv](results/summary.csv)。

## 补充实验与配对分析

对 `bank_marketing` 更换 5 个划分种子，并保留主实验划分作参照。Laplace ε=0.1 相对无防御的测试 AUC 在 4 种划分中上升、2 种下降，平均差值随划分从 −0.0907 到 +0.0564 变化。二元交叉熵（BCE，越小越好）在 6 种划分中均上升。单一划分上的排序提升不能说明概率预测一起改善。六种划分共享样本，不能视为独立数据集。

[原始记录](results/robustness/) 按划分种子归档。补充实验的 54 条记录中，2026 对应原配置复跑，用于跨环境检查。2027 至 2031 对应 45 次新划分训练，均未合并到主实验。原配置的测试 AUC、AP、BCE 和三种攻击 AUC 与主实验逐项绝对差均小于 0.000001。

[配对比较表](results/comparisons.csv) 按 `series` 区分主实验（main）与补充实验（robustness）。对于每种防御，先在相同数据、划分和训练种子下减去无防御值，再计算三个差值的均值（`_delta`）和样本标准差（`_delta_sd`）。`norm_closer_to_chance` 是 Norm AUC 更接近 0.5 的配对数。用 `python3 analyze_results.py --write` 可重建该表。用 `python3 -m unittest -v test_analysis` 可单独运行 5 项分析测试。

## 在本机重跑

运行 `python3 validate_results.py results` 会只读校验主实验、数据指纹及 CSV/JSON 一致性；只有显式添加 `--rewrite-summary` 才会重建 `summary.csv`。重跑训练需使用可运行 SecretFlow 1.12.0b0 的 Python 3.10 环境。主实验环境为 Apple Silicon macOS、Python 3.10.22、Ray 2.42.0 和 PyTorch 2.5.1。`data/` 已包含输入数据。Ray 单机模拟会启动本地进程并绑定端口。

```bash
python -m unittest -v test_tpsl test_analysis
python run_experiment.py --out reruns/full
python validate_results.py reruns/full
```

完整运行应通过 90 次校验，`reruns/full/summary.csv` 会汇总 30 种数据集与方法参数的组合。每种组合重复三个随机种子。只验证流程时，可使用 `python run_experiment.py --datasets bank_marketing --methods plain laplace --epsilons 1 --seeds 42 --out reruns/smoke`。每次运行使用新的输出目录。

补充实验使用 `secretflow/secretflow-anolis8:1.12.0b0` 的 Linux ARM64 镜像，Python 3.10.13、Ray 2.42.0、PyTorch 2.5.1，容器共享内存 3 GiB。下面的命令在已配置好的隐语环境中运行，输出到独立目录。每个目录的 `runs.json` 对应 `results/robustness/<划分种子>.json`。耗时和环境字段会随机器变化。

```bash
for split in 2026 2027 2028 2029 2030 2031; do
    python run_experiment.py --datasets bank_marketing --methods plain laplace \
        --epsilons 0.1 1 --seeds 42 43 44 --split-seed "$split" \
        --out "reruns/robustness/$split" || break
done
```

macOS arm64 可以按 `requirements-macos-arm64.txt` 重建环境。该文件记录实测环境的版本，使用 `--no-deps` 避免旧版 SecretFlow 重新解析依赖。只在重建数据时额外安装 `xlrd==2.0.2`，然后执行 `prepare_data.py`。脚本从 UCI 下载并校验原始 ZIP，也支持使用 `--bank-archive` 和 `--credit-archive` 指向本地副本。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --no-deps -r requirements-macos-arm64.txt
source .venv/bin/activate
```

## 数据与训练设置

题目未附 `bank` 和 `credit` 的文件链接，下表记录本实验采用的具体版本。题目中的 `bankmarketing` 对应代码里的 `bank_marketing`。实验四日志中的原始 `bank.csv` 与隐语数据的 SHA-256 相同，`prepare_data.py` 将其转换为 `bank_marketing.csv.gz`。仓库中的 `bank.csv.gz` 则来自扩展版。

| 实验名 | 采用的数据 | 总行数 | 标签 |
| --- | --- | ---: | --- |
| `bank` | UCI Bank Marketing 的 `bank-additional-full.csv` | 41,188 | 是否订阅定期存款 |
| `credit` | UCI Default of Credit Card Clients | 30,000 | 下月是否违约 |
| `bank_marketing` | SecretFlow 教程中的 UCI `bank.csv` 小样本 | 4,521 | 是否订阅定期存款 |

两套银行数据来自同一 UCI 项目，结果不作为三个相互独立的数据来源来解释。银行数据排除通话结束才知道的 `duration`，信用卡数据排除行号 `ID`。固定种子 2026 只打乱行号，按 80%/20% 划分训练和测试。Bob 持有全部特征，在自己的 PYU 上只用训练行拟合标准化与独热编码。Alice 持有标签。可信实验入口用公开文件对齐行号，训练期由 `SLModel` 调度双方前向和反向。[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

`data/` 根据 UCI 原始 ZIP 转为 gzip 压缩 CSV。Bank Marketing 数据署名 Sérgio Moro、Paulo Rita、Paulo Cortez，Default of Credit Card Clients 数据署名 I-Cheng Yeh，两者均使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。

论文在 Avazu 和 Criteo 上使用 Wide&Deep。课程实验采用两端各两层宽度为 64 的 ReLU MLP，标签方再接一个二分类 logit 层。每个条件用同一划分、配对的初始化种子和批次顺序，单遍 SGD，批大小 256，学习率 0.25。各方法统一将双方本地参数的梯度范数限制在 0.5，以稳定高噪声对照。裁剪发生在参数更新时，回传给 Bob 的切分梯度仍是机制产生的梯度。

## 防御与评测

二分类 BCE 对 logit `z` 的导数为 `sigmoid(z) - y`。`mechanism.py` 为每行采样一个 `u`，Laplace 使用尺度 `1/ε`，Discrete 使用翻转概率 `1/(1+exp(ε))`。`models.py` 以 `y + u(1-2y)` 作为梯度系数，自动微分将同一随机系数用于回传给 Bob 的切分梯度和 Alice 的参数梯度。这等价于把真实标签和相反标签的梯度按论文算法 2 混合，并使用 §4.2 的耦合方案。

无防御组直接使用原始 BCE 梯度。Laplace 和 Discrete 各取 `ε=0.1、1、10`。Gaussian 对照在回传梯度上加入各向同性高斯噪声，标准差为系数 `σ` 乘以两个候选梯度的距离。Alice 的参数更新另外使用尺度 `σ` 的独立标量高斯噪声。`σ=10、1.25、0.2` 提供三档对照，结果表中不为该对照填报纯 DP 预算。

Bob 对实际收到的训练梯度调用隐语 `NormAttack` 的评分回调。Spectral 在每个批次上计算中心化梯度在首个主方向上的绝对投影。SDA 评测模拟白盒观察者，Bob 额外获得 Alice 当前模型在标签 0 和 1 下的两个候选梯度，并计算实际回传梯度在两者之间的归一化投影。投影 0.5 对应最近距离判决边界，两个候选重合时按平局处理。Norm 和 Spectral 的分数乘以实际批大小，恢复逐样本梯度的尺度。攻击分数回到 Alice，与真实训练标签计算 ROC AUC。测试效用另用从未训练过的行计算 ROC AUC、平均精确率和 BCE。程序只导出汇总指标。

论文的 `(ε,0)` 界针对理想随机机制、单个训练标签翻转、每行训练访问一次，以及攻击方观察的训练通信和模型更新。数据划分和特征处理独立于标签。课程运行固定了可公开复现的随机种子，也用公开真实标签计算攻击 AUC。此处的种子和评测输出属于实验设置，理论预算仅用于解释论文机制。

## 文件入口

| 文件 | 用途 |
| --- | --- |
| `prepare_data.py`、`datasets.py` | 下载与校验数据，划分行号，拟合特征编码 |
| `mechanism.py`、`models.py` | 实现 GradPerturb、耦合反传和 Gaussian 对照 |
| `evaluation.py` | 调用隐语 Norm Attack，并计算 Spectral、SDA 和测试效用 |
| `run_experiment.py` | 启动隐语、训练双方模型、保存每次运行的指标和配置 |
| `test_tpsl.py`、`validate_results.py` | 校验梯度公式、采样、数据分区、评测行对齐和运行完整性 |
| `analyze_results.py`、`test_analysis.py` | 检查跨环境复现和归档一致性，生成并测试同种子配对分析 |
