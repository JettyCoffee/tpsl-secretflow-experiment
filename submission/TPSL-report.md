# 拆分学习中的差分隐私标签保护

隐私计算课程实验报告（第六题）<br>
贾馨雨（组长、汇报人）、马舒童、陈子谦

## 1 实验目的

假设特征方 Bob 知道客户的消费记录，标签方 Alice 知道客户下个月是否违约。双方共同训练模型时，Bob 能从收到的梯度推测客户是否违约吗？扰动标签后，预测能力会损失多少？

在拆分学习中，Bob 将中间表示发给 Alice，Alice 完成预测并把切分梯度传回。二分类交叉熵对输出分数 $z$ 的导数为 $σ(z) − y$。假设预测概率为 0.8，标签为 0 或 1 时，导数分别为 0.8 和 −0.2。即使双方不直接交换标签，反传信号仍可能暴露标签信息。

我们在 SecretFlow 上复现 Yang 等人提出的 TPSL，用框架自带的 NormAttack 检验防御效果。原论文使用 Avazu、Criteo 和改造的 Wide & Deep。本实验按课程题目换用三份表格数据和双端多层感知机，比较同一设置下有无防御的差异。[1]

## 2 TPSL 如何保护两路更新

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

图 1　Bob 与 Alice 的通信和参数更新

只给当前消息加噪仍有风险。若 Alice 用真实标签更新模型，后续批次的梯度仍会受到这个标签影响。为此，Alice 在两路梯度分开之前，对每个样本只采样一次。设同一条记录在两种标签下的候选梯度为 $g_0$ 和 $g_1$，扰动系数为 $u$。算法 2 的混合梯度与等价标签系数为

$$
g^{*}=g_y+u(g_{1-y}-g_y),\qquad y^{*}=y+u(1-2y).
$$

实现中对 softplus(z) − z y* 反传，发送给 Bob 的梯度与 Alice 的参数梯度使用同一个 y*。Laplace 的 u 服从以 0 为中心、尺度为 1/ε 的拉普拉斯分布，y* 可以超出 [0, 1]，只用于求梯度。Discrete 以 1/(1+exp(ε)) 的概率令 u 为 1，即翻转标签，其余情况取 0。[2]

在论文假设下，固定特征、只替换一个训练标签、每条记录只访问一次。两路独立扰动的上界是 (2ε, 0)。共用一次随机化时，两路更新及后续消息都属于这次随机化的后处理，上界为 (ε, 0)。参数裁剪用于稳定训练，理论保证来自扰动机制。[1]

## 3 数据与实验设置

题目未指定 bank、credit 的下载链接，表 1 列出本组采用的版本。两份银行数据来自同一个 UCI 项目，都预测是否订阅定期存款。信用卡数据预测客户下月是否违约。[3]

表 1　输入数据、全表正例比例及主实验划分

| 实验名 | UCI 源文件或数据集 | 正例占比 | 训练 / 测试 | 批次 |
| --- | --- | ---: | ---: | ---: |
| bank | bank-additional-full.csv | 11.27% | 32,950 / 8,238 | 129 |
| credit | Default of Credit Card Clients | 22.12% | 24,000 / 6,000 | 94 |
| bank_marketing | bank.csv（实验四） | 11.52% | 3,616 / 905 | 15 |

我们逐行核对了转换前后的数据。实验四日志里 bank.csv 的 SHA-256 与隐语内置 bank_marketing 一致，对应这里的 4,521 条记录。主实验用种子 2026 打乱行号，按 80% 和 20% 划分，不按标签分层。小样本测试集有 109 个正例，实验四分层抽样得到 104 个，二者不能直接比较模型优劣。[4]

Bob 持有全部输入特征。我们删除银行数据中通话结束后才知道的 duration 和信用卡数据中的 ID。SEX、EDUCATION、MARRIAGE 按类别处理。标准化和独热编码只在训练行拟合，三份数据编码后的维度分别为 62、33、50。Alice 持有标签。可信入口按公开行号对齐数据，双方通过隐语 PYU 和 SLModel 完成训练。[4]

表 2　每份数据的十种配置

| 方法 | 参数 | 反向传播和本地更新 |
| --- | --- | --- |
| 无防御 | 无 | 原始二分类交叉熵梯度 |
| Laplace TPSL | ε = 0.1、1、10 | 两路梯度共用连续扰动 |
| Discrete TPSL | ε = 0.1、1、10 | 两路梯度共用随机翻转结果 |
| Gaussian | σ = 10、1.25、0.2 | 切分梯度加高斯噪声，本地更新独立加噪 |

两端各用两层宽度为 64 的 ReLU 网络。Alice 再接一个输出层。单遍 SGD，批大小 256，学习率 0.25，双方参数梯度范数上限 0.5。Gaussian 的切分噪声标准差为 σ 乘以两候选梯度距离，本地标量噪声标准差为 σ。不同机制采用相同的划分、批次顺序与初始化种子 42、43、44。主实验共 3 × 10 × 3 = 90 次训练。[4]

**隐语攻击的接入。** 单个下端网络返回一个梯度张量。我们适配其封装格式，在反传回调中调用隐语 NormAttack。按实际批大小恢复逐样本尺度，避免末批样本少造成偏差。打分回传 Alice，与训练标签计算 ROC-AUC。Spectral 用中心化梯度在批内主方向上的投影幅度打分。白盒 SDA 额外获得两个候选梯度。预测效用另用留出集计算。[5]

## 4 主实验结果

**隐语攻击能否区分标签？** 无防御时，三份数据的 Norm AUC 均超过 0.93。采用 Laplace 且 ε = 1 后，九次同种子配对中，Norm AUC 全部向 0.5 靠近。将 ε 降至 0.1 后，三份数据的平均 Norm AUC 都在 0.50 附近。[6][8]

表 3　测试 ROC-AUC / 白盒 SDA ROC-AUC（主实验三个训练种子的均值）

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

表 4　训练梯度上的隐语 NormAttack ROC-AUC（同一主实验）

| 数据集 | 无防御 | Laplace ε = 10 | Laplace ε = 1 | Laplace ε = 0.1 |
| --- | ---: | ---: | ---: | ---: |
| bank | 0.9750 | 0.9372 | 0.5591 | 0.5008 |
| credit | 0.9363 | 0.9028 | 0.5589 | 0.5028 |
| bank_marketing | 0.9495 | 0.8818 | 0.5668 | 0.5004 |

**观察者能看到什么？** ε = 1 时，Spectral AUC 依次为 0.5500、0.5604、0.6216，白盒 SDA 仍达 0.7270 至 0.7426。Norm 只保留梯度长度，SDA 还利用了候选梯度的方向。普通协议中的 Bob 不会直接收到这两类候选梯度。攻击 AUC 衡量排序，低于 0.5 时也要考虑排序方向反转。[5][6]

**预测代价有多大？** 相对无防御，Laplace 在 ε = 1 时使 bank 和 credit 的测试 AUC 分别下降 0.0017 和 0.0045。在 ε = 0.1 时，两者分别下降 0.0465 和 0.1146。credit 的平均精确率（AP）也从 0.4849 降至 0.2983。小样本上的 AUC 却上升了 0.0564，因此我们进一步更换数据划分。[8]

**同一预算下怎么选？** ε = 1 时，bank 和 credit 上两种 TPSL 的 SDA 接近，Laplace 的测试 AUC 分别高出 0.0203 和 0.0317。小样本上 Laplace 的测试 AUC 和 SDA 同时升高。高斯对照采用不同的参数含义，只按实测 SDA 相近的配置比较，不能把 σ 当作 ε。[6]

## 5 小样本上的提升稳定吗？

原划分下，bank_marketing 采用 Laplace ε = 0.1 后，测试 AUC 从 0.5572 升到 0.6136，三个训练种子的样本标准差为 0.0473。按种子配对后，差值的均值为 +0.0564，样本标准差为 0.0320。这三次训练共用 905 条测试记录。换一批样本后，结果会怎样？

**复查方法。** 固定模型结构、预处理流程、批大小和训练种子。划分种子取 2026 至 2031，每种划分都比较无防御、Laplace ε = 1 和 ε = 0.1。保留原划分作为参照，另选五个种子重新划分数据。所有补充结果均单独统计。[8]

表 5　小样本数据上 Laplace ε = 0.1 相对于无防御的表现

| 划分种子 | 无防御 AUC | 加噪 AUC | ΔAUC | ΔBCE | Norm AUC | SDA AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | 0.5572 | 0.6136 | +0.0564 | +0.1438 | 0.5004 | 0.5447 |
| 2027 | 0.5491 | 0.4584 | -0.0907 | +0.1087 | 0.5117 | 0.5396 |
| 2028 | 0.5725 | 0.5424 | -0.0302 | +0.1207 | 0.5118 | 0.5293 |
| 2029 | 0.5772 | 0.5920 | +0.0149 | +0.0935 | 0.4959 | 0.5273 |
| 2030 | 0.5485 | 0.5685 | +0.0200 | +0.0811 | 0.5029 | 0.5354 |
| 2031 | 0.5876 | 0.5929 | +0.0053 | +0.1020 | 0.4942 | 0.5271 |

Δ 表示同一划分、同一训练种子下加噪值减去无防御值，再取三个训练种子的均值。用未舍入的逐次结果作差，末位可能与展示值相减略有差异。最后两列为防御后的攻击 AUC。[8]

**排序与概率损失给出了不同信息。** 测试 AUC 在四种划分中上升，在两种划分中下降。原划分提升 0.0564，换到 2027 划分却下降 0.0907。二元交叉熵（BCE）越小越好，在六种划分中均上升，增幅为 0.0811 至 0.1438。以原划分为例，BCE 从 0.3878 升到 0.5316。AUC 只看排序，BCE 还会惩罚过于自信的错误预测。

**降低标签可区分度的现象更稳定。** ε = 0.1 时，六种划分的 Norm AUC 均值为 0.4942 至 0.5118，白盒 SDA 为 0.5271 至 0.5447。ε = 1 时，白盒 SDA 为 0.7286 至 0.7426，测试 AUC 的配对变化为 −0.0164 至 +0.0124。预算收紧后，白盒打分更接近随机，但没有观察到稳定的预测收益。

六种划分都从同一份数据抽取，留出样本可能重叠。表 5 用于描述对划分的敏感性，不能当作六份独立数据做显著性推断。这个补充结论仅覆盖 bank_marketing。

## 6 局限与复现

**结论的适用范围。** 在本次单遍实验中，Laplace ε = 1 使银行扩展版和信用卡数据的测试 AUC 降幅均小于 0.005，但白盒 SDA 仍在 0.73 左右。对标签泄漏的判断依赖观察者能获得的信息。更严格的预算需要权衡预测任务能承受的损失。

在主实验 90 次运行中，SDA 与噪声模型预测的最大绝对差为 0.0369，出现在 bank_marketing、Laplace ε = 1、种子 43。这项检查用于核对机制实现。实测 AUC 无法证明差分隐私。本实验使用公开数据、固定种子和真实标签评测，未验证跨机构部署。多轮训练或重复发布私有统计量需要另行评估隐私预算。[1][6]

**重复记录。** bank 原始文件有 12 条与先前整行相同的记录，主实验有 5 条测试记录与训练行完全相同。我们保留原划分，以便核对已有结果。后续可按重复记录分组后再划分，检查预测指标是否受影响。两份银行数据同源，结论也受此限制。

**如何复现。** 主实验代码和数据对应提交 `ff135f1`，运行环境为 Apple Silicon macOS、Python 3.10.22。补充实验使用 Linux ARM64 容器、Python 3.10.13。均用 SecretFlow 1.12.0b0、Ray 2.42.0 和 PyTorch 2.5.1。补充实验共 54 次训练，含 45 次新划分实验和 9 次原配置复跑。复跑的六项指标与主实验逐项相差均小于 0.000001。[6][8]

在仓库根目录运行 `python3 analyze_results.py` 即可只读核对数据指纹、实验记录和配对统计。重新训练需另建输出目录。逐次记录中的耗时只涵盖训练和训练梯度评测，未计入特征处理及测试集预测。[7][8]

## 7 小组分工

贾馨雨负责统筹、实验设计和论文梳理，整合报告与 PPT，并完成课堂汇报。马舒童负责核对数据版本、预处理和实验配置，汇总结果并分析预算变化。陈子谦负责实现 TPSL，接入隐语双端训练，编写评测和复现脚本。

## 参考资料

[1] Yang X, Sun J, Yao Y, Xie J, Wang C. [Differentially Private Label Protection in Split Learning](https://arxiv.org/abs/2203.02073v1). §3.2、§4.1–4.2、§5。

[2] 复现代码：[扰动](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/mechanism.py)、[双端反传](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/models.py)。

[3] UCI Machine Learning Repository：[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)、[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)。

[4] 复现代码：[数据处理](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/datasets.py)、[训练入口](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/run_experiment.py)。

[5] [隐语 NormAttack](https://github.com/secretflow/secretflow/blob/v1.12.0b0/secretflow_fl/ml/nn/sl/attacks/norm_torch.py) 和[评测实现](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/evaluation.py)。

[6] 实验记录：[条件汇总](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/summary.csv)、[逐次结果](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/runs.csv)、[逐次配置](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/runs.json)。

[7] [复现说明](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/README.md)、[校验脚本](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/validate_results.py)。

[8] 补充材料见仓库内的 [6 份原始记录](../results/robustness/)、[配对比较表](../results/comparisons.csv) 和 [分析脚本](../analyze_results.py)。
