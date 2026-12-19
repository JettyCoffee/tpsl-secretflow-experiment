# 拆分学习中的差分隐私标签保护

隐私计算课程实验报告（第六题）  
贾馨雨（组长、汇报人）、马舒童、陈子谦

## 1 实验目的

这次实验考察的是拆分学习中标签的泄漏。特征方 Bob 用下端模型计算中间表示，发给持有标签的 Alice。Alice 完成前向计算，再把模型切分处的梯度传回 Bob。标签没有传给 Bob，但二分类交叉熵对预测分数（logit）$z$ 的导数是 $\sigma(z)-y$，其中 $y$ 是真实标签。给定同一条样本和同一个模型，把标签从 0 换成 1，回传的梯度就可能不同。我们先用无防御实验检查这个差别能不能被观察到，再比较加扰动后的梯度和模型在留出集上的表现。

Alice 的本地更新也要考虑进去。如果只给 Bob 收到的梯度加噪，Alice 仍用真实标签更新自己的模型，那么下一批样本的回传梯度会受到这个模型状态的影响。因此，我们复现 Yang 等人提出的 TPSL 中共用一次扰动的做法。[1] 原论文用 Avazu、Criteo 和改造的 Wide & Deep；课程实验改用三套指定的表格数据和双端 MLP，不直接对比两边的 AUC 数值。

## 2 TPSL 的实现

```mermaid
sequenceDiagram
    participant B as Bob（特征方）
    participant A as Alice（标签方）
    B->>A: 发送中间表示
    Note over A: 计算预测值，对标签系数做一次随机化
    A-->>B: 回传切分梯度
    Note over A: 用同一系数更新上端模型
    Note over B: 用切分梯度更新下端模型
```

图 1　TPSL 中的双端通信与模型更新

设同一样本在两种标签下的候选梯度是 $g_0,g_1$。GradPerturb 在两者的差方向上做扰动。二分类时，这一步等价于把反向传播中的标签项 $y$ 换成 $y^{*}$：

$$
g^{*}=g_y+u(g_{1-y}-g_y),\qquad y^{*}=y+u(1-2y).
$$

实现里用 $\operatorname{softplus}(z)-zy^{*}$ 反传。Alice 对每条样本只采样一次：同一个系数既用于计算发给 Bob 的梯度，也用于更新 Alice 自己的参数。真实标签和扰动后的系数都留在 Alice 端。Laplace 的 $u$ 从均值为 0、尺度为 $1/\varepsilon$ 的拉普拉斯分布中采样，得到的系数可能超出 0 到 1，不能当成概率。Discrete 以 $1/(1+e^\varepsilon)$ 的概率令 $u=1$，对应标签翻转，否则取 0。预算越小，前者的噪声越大，后者的翻转概率越接近一半。[2]

论文固定特征，只替换一个训练标签，比较 Bob 可见的整个训练通信记录。在每条样本只访问一次、且随机化满足论文假设时，两路分别扰动的上界是 $(2\varepsilon,0)$。共用一次扰动后，回传梯度、本地模型更新及后续由此产生的消息都属于这次随机化的后处理，上界是 $(\varepsilon,0)$。实验中的梯度裁剪只限制本地参数更新的幅度，不参与这个保证。[1]

## 3 数据与实验设置

表 1　数据版本、留出划分与单遍训练批数

| 数据集 | 数据版本与预测目标 | 训练 / 留出 | 批次 |
| --- | --- | ---: | ---: |
| `bank` | UCI `bank-additional-full.csv`；是否订阅定期存款 | 32,950 / 8,238 | 129 |
| `credit` | UCI Default of Credit Card Clients；下月是否违约 | 24,000 / 6,000 | 94 |
| `bank_marketing` | 隐语教程用的 UCI `bank.csv`；是否订阅定期存款 | 3,616 / 905 | 15 |

两套银行数据来自同一个 UCI 项目。[3] 划分时用种子 2026 打乱行号，约八成用于训练、两成用于测试，不按标签分层。银行数据去掉通话结束后才知道的 `duration`；信用卡数据去掉 `ID`，把 `SEX`、`EDUCATION`、`MARRIAGE` 按类别处理。标准化和独热编码只用训练行拟合，两方按公开数据的行号对齐，没有做隐私求交。[4]

数据分区和拆分训练用隐语（SecretFlow），TPSL 的扰动与反传用 PyTorch 自己实现。两端都是两层、宽度为 64 的 ReLU MLP，Alice 再接一个二分类输出层。每次只训练一遍，批大小为 256，SGD 学习率为 0.25，两端本地参数梯度的裁剪上限为 0.5。不同方法沿用同一划分和批次顺序，用 42、43、44 三个种子配对重复。每套数据有 10 种配置，三套共跑了 90 次。[4]

表 2　每套数据使用的对照配置

| 方法 | 参数 | 反向传播方式 |
| --- | --- | --- |
| 无防御 | — | 使用真实标签反传 |
| Laplace TPSL | ε = 0.1、1、10 | 连续扰动，两路梯度共用采样结果 |
| Discrete TPSL | ε = 0.1、1、10 | 随机翻转，两路梯度共用采样结果 |
| Gaussian | σ = 10、1.25、0.2 | 切分梯度加入各向同性噪声，尺度随两候选梯度的距离变化；本地更新另加独立标量噪声 |

攻击评测用实际收到的训练梯度，预测评测用留出集，两边都看 ROC-AUC；预测另外记录平均精确率（AP）和二元交叉熵（BCE）。隐语的 NormAttack 用梯度范数打分，Spectral 用梯度在批内主方向上的投影幅度打分。两者都按实际批大小还原梯度尺度，以免最后一个小批次影响比较。SDA 评测额外提供标签为 0 和 1 时的候选梯度，用来观察白盒条件下的区分度。AUC 接近 0.5 表示排序接近随机；低于 0.5 也可能只是排序方向相反。[5]

## 4 实验结果

表 3　单遍训练的留出 ROC-AUC / 训练梯度 SDA ROC-AUC（3 个种子的均值）[6]

| 条件 | `bank` | `credit` | `bank_marketing` |
| --- | ---: | ---: | ---: |
| 无防御 | 0.7721 / 1.0000 | 0.6963 / 1.0000 | 0.5572 / 1.0000 |
| Laplace ε = 0.1 | 0.7256 / 0.5291 | 0.5817 / 0.5288 | 0.6136 / 0.5447 |
| Laplace ε = 1 | 0.7704 / 0.7270 | 0.6918 / 0.7277 | 0.5691 / 0.7426 |
| Laplace ε = 10 | 0.7725 / 0.9999 | 0.6961 / 0.9998 | 0.5582 / 0.9998 |
| Discrete ε = 0.1 | 0.4744 / 0.5234 | 0.4957 / 0.5241 | 0.5222 / 0.5095 |
| Discrete ε = 1 | 0.7501 / 0.7269 | 0.6601 / 0.7271 | 0.5409 / 0.7276 |
| Discrete ε = 10 | 0.7721 / 1.0000 | 0.6963 / 1.0000 | 0.5572 / 1.0000 |
| Gaussian σ = 10 | 0.6967 / 0.5250 | 0.5587 / 0.5281 | 0.5338 / 0.5439 |
| Gaussian σ = 1.25 | 0.7642 / 0.7119 | 0.6845 / 0.7136 | 0.5514 / 0.7244 |
| Gaussian σ = 0.2 | 0.7715 / 0.9998 | 0.6961 / 0.9998 | 0.5567 / 0.9997 |

三套数据在无防御时的 SDA AUC 都为 1.0000。按表中数据集的顺序，Norm 的 AUC 是 0.9750、0.9363、0.9495；Laplace 取 ε = 1 后降到 0.5591、0.5589、0.5668，Spectral 则是 0.5500、0.5604、0.6216。和表里的 SDA 一起看，范数的区分度已经明显下降，但在额外获得候选梯度的条件下，SDA 仍能到 0.73 左右。普通协议中的 Bob 并不会直接收到这两类候选梯度。[5][6]

`bank` 和 `credit` 在 ε = 1 时的留出 AUC 只比无防御低 0.0017 和 0.0045。把预算降到 0.1，两者的 SDA 都到 0.529 左右，留出 AUC 分别降到 0.7256 和 0.5817。这一档预算下，`credit` 损失的预测效用更多。小样本的 `bank_marketing` 反倒测得 0.6136，但 905 条留出样本来自同一次划分，三个种子的样本标准差是 0.0473。我们没有更换划分或做显著性检验，这次上升还不足以说明加噪改善了预测。[6]

同取 ε = 1，前两套数据上 Laplace 和 Discrete 的 SDA AUC 接近，Laplace 的留出 AUC 分别高 0.0203 和 0.0317。在 `bank_marketing` 上 Laplace 的留出 AUC 更高，SDA 也更高。Gaussian 的 σ 不能当作 ε 用；我们比较实测 SDA 接近的配置。在 `bank`、`credit` 上，σ = 10 和 Laplace ε = 0.1 的 SDA 都在 0.53 左右，Gaussian 的留出 AUC 分别低约 0.0289 和 0.0230。[6]

## 5 讨论与复现

在 90 次运行中，实测 SDA 与噪声模型预测的最大绝对差是 0.0369，发生在 `bank_marketing` 的 Laplace ε = 1、种子 43。这项比较用来核对扰动表现；实测 AUC 不构成差分隐私的证明。我们使用公开数据和固定随机种子在单机模拟，评测需要真实标签。结果只覆盖单遍训练，没有验证跨机构部署、多轮训练或发布私有评测统计量所需的预算。在私有场景中公开三次运行的结果，也不能直接沿用单次运行的隐私界。[1][6]

复现对应提交 `ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8`。已记录的环境为 Apple Silicon macOS、Python 3.10.22、SecretFlow 1.12.0b0、Ray 2.42.0 和 PyTorch 2.5.1。按仓库说明准备数据和依赖，先跑单元测试，再启动训练。重跑时把结果写到新目录，校验脚本会重写该目录的 `summary.csv`。逐次记录里的耗时只包括训练和训练梯度评测，不含预处理或留出集预测，不能用作通信性能基准。[6][7]

## 6 小组分工

贾馨雨负责统筹、实验设计和论文梳理，整合报告与 PPT，由她完成课堂汇报。马舒童负责核对数据版本、预处理和实验配置，汇总结果并分析预算变化。陈子谦负责实现 TPSL，接入隐语双端训练，编写评测和复现脚本。

## 参考资料

[1] Yang X, Sun J, Yao Y, Xie J, Wang C. [Differentially Private Label Protection in Split Learning](https://arxiv.org/abs/2203.02073v1). arXiv:2203.02073v1，§3.2、§4.1–4.2。

[2] 复现代码：[扰动](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/mechanism.py)、[双端反传](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/models.py)。

[3] UCI Machine Learning Repository：[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)、[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)。

[4] 复现代码：[数据处理](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/datasets.py)、[训练入口](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/run_experiment.py)。

[5] 复现代码：[评测实现](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/evaluation.py)。

[6] 实验记录：[条件汇总](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/summary.csv)、[逐次结果](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/runs.csv)、[逐次配置](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/runs.json)。

[7] [复现说明](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/README.md)、[校验脚本](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/validate_results.py)。
