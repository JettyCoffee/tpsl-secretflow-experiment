# 拆分学习中的标签保护：TPSL-Laplace 实验

这份《隐私计算》课程实验考察一个问题：特征方即使拿不到标签，仍会收到受标签影响的梯度；对梯度施加标签差分隐私保护后，模型在三个金融二分类任务上还能保留多少分类效用？

## 两条梯度路径如何保护

按 Yang 等人 [Differentially Private Label Protection in Split Learning](https://arxiv.org/abs/2203.02073) 的算法 2、3 实现。特征方持有全部预测特征和底部网络，向标签方发送中间表示；标签方持有标签和分类头。对每个样本，标签方沿两个候选标签的梯度之差加 Laplace 噪声。回传给特征方的切分层梯度与标签方更新分类头的参数梯度各自独立抽样，再做批内聚合。回传梯度用更新前的分类头权重计算。

正式结果来自 SecretFlow 双 PYU 单机调试模式。这里比较的是**测试集分类效用**，并核对扰动的实现；没有运行 SecretFlow 的标签推断攻击，也没有验证跨机构部署。论文表 2、3 的 Avazu / Criteo 攻击 AUC 只作为文献对照，不能当成这三个数据集的攻击结果。

## 36 次训练结果

| 数据集 | 正类及处理口径 | 训练 / 测试 |
| --- | --- | ---: |
| `bank`：银行客户流失 | 流失；去掉行号、客户 ID 和姓氏 | 8,000 / 2,000 |
| `credit`：UCI German Credit | 信用不良；使用 `german.data` | 800 / 200 |
| `bank_marketing`：UCI Bank Marketing | 认购定期存款；使用 `bank-full.csv`，去掉通话结束后才知道的 `duration` | 36,168 / 9,043 |

三份数据各用固定的 80/20 划分（种子 1729），预处理只在训练集拟合。底部网络为 16 单元 tanh，顶部为二分类线性头；SGD 训练 8 轮，批量 256，学习率 0.08。每份数据比较无保护和三档单次扰动预算，每档用 17、37、73 三个初始化与训练顺序种子独立运行。

| 测试集 ROC-AUC（均值 ± 样本标准差，3 次） | 无保护 | ε = 0.1 | ε = 1 | ε = 10 |
| --- | ---: | ---: | ---: | ---: |
| `bank` | 0.7665 ± 0.0105 | 0.6452 ± 0.0960 | 0.7646 ± 0.0102 | 0.7669 ± 0.0104 |
| `credit` | 0.6739 ± 0.0486 | 0.5224 ± 0.0944 | 0.6785 ± 0.0448 | 0.6739 ± 0.0478 |
| `bank_marketing` | 0.7616 ± 0.0061 | 0.5822 ± 0.1077 | 0.7529 ± 0.0030 | 0.7618 ± 0.0061 |

ε = 0.1 时，三个任务的平均 AUC 都下降，银行营销降幅最大（约 0.1793）；ε = 1 和 10 时，各组平均 AUC 与基线相差不到 0.01。每组只有三次重复，表里的标准差用于描述波动，不是置信区间。银行营销测试集的正类只占约 11.7%，因此结果同时记录平均精确率（AP），不只比较准确率。

这里的 ε 是**每条样本、每条梯度路径、每次调用**的预算，不是整次训练的预算。理想机制下，对单次训练按两条路径和 8 轮做基本组合，保守上界为 `2 × 8 × ε`；它不是观测到的泄漏率。结果里 `epsilon_per_call: null` 表示无保护，不是零预算。

## 查看与复现

- [`src/`](src/) 包含数据处理、训练、机制测试和结果核验脚本。
- [`results/runs.jsonl`](results/runs.jsonl) 是 36 次实测明细；[`results/summary.json`](results/summary.json) 是不舍入的 12 组统计。目录中另有对应 CSV、数据与环境记录、日志、机制测试输出，以及九组无保护基线的跨后端核对。
- [`results/datasets.json`](results/datasets.json) 记录每份数据的来源、SHA-256、切分和特征字段；仓库不分发原始数据。

从仓库根目录运行。核验已有结果不需要安装 SecretFlow，也不下载数据：

```sh
python src/verify_results.py results
```

复跑正式训练需先准备可运行 SecretFlow 的 Python 3.10 环境。实测使用 macOS arm64、Python 3.10.22、SecretFlow 1.12.0b0；[`src/environment-macos-arm64.txt`](src/environment-macos-arm64.txt) 是实测环境快照，不是跨平台安装锁文件。然后运行：

```sh
python -c "import secretflow, numpy, pandas, sklearn; print(secretflow.__version__)"
python -m unittest discover -s src -p test_mechanism.py -v
python src/train.py --backend secretflow --cache .cache --out reruns/secretflow
```

训练会下载并校验三份公开源文件。若需离线复跑，把原始 CSV 和两个原始 ZIP 分别以 `bank.raw`、`credit.raw`、`bank_marketing.raw` 放入 `.cache/`，不要先解压。正式结果目录不会被上面的命令覆盖。保护组的噪声未固定，因此应比较多个种子的统计量，而不是要求逐次小数完全一致。`--backend numpy` 可用于核对数值实现（另设输出目录），不替代 SecretFlow 实测。
