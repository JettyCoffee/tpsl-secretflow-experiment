# 拆分学习中的差分隐私标签保护

隐私计算课程大作业 · 第六题实验报告  
贾馨雨（组长、课堂汇报）、马舒童、陈子谦

> 无防御时，三套数据的白盒标签区分 AUC 都是 1.0000。加上 Laplace 扰动并取 ε = 1，`bank` 和 `credit` 的留出 AUC 只比无防御低 0.0017 和 0.0045，但白盒参照的 AUC 仍在 0.73 左右。我们用这组对照回答两个问题：梯度里的标签信号减弱了多少，留出集上的预测又付出了多大代价？

## 1. 标签不出端，为什么还要保护回传梯度？

特征方 Bob 持有输入特征和下端模型，把中间表示发给标签方 Alice。Alice 持有标签和上端模型，计算损失，再把切分处的梯度发回 Bob。二分类交叉熵对预测分数（logit）$z$ 的导数为 $\sigma(z)-y$。对同一样本，只改标签就会改变误差信号；Bob 即使按协议训练，也可能从收到的梯度中区分标签。

只给回传梯度加噪，还留着另一条路径：如果 Alice 继续用真实标签更新上端模型，标签的影响就会进入模型状态，改变后续批次发出的梯度。我们复现 [Yang 等人的 TPSL](https://arxiv.org/abs/2203.02073v1)，在两路反传分开前做一次随机化。原论文用 Avazu、Criteo 和改造的 Wide & Deep；我们按课题要求用三套表格数据和双端 MLP，比较各自实验中的趋势，不横比两套设置的 AUC。

## 2. 两路反传共用一次随机化

```mermaid
sequenceDiagram
    participant B as Bob · 特征方
    participant A as Alice · 标签方
    B->>A: 前向：发送中间表示
    Note over A: 计算 logit，对标签系数做一次随机化
    A-->>B: 反向：回传由该系数计算的切分梯度
    Note over A: 用同一系数更新上端模型
    Note over B: 用收到的梯度更新下端模型
```

**图 1　耦合 TPSL 的双端消息与本地更新。** Alice 只回传切分梯度，真实标签和随机化后的系数都留在本地。

同一样本在标签为 0、1 时的候选梯度记为 $g_0,g_1$。GradPerturb 沿两者的差方向扰动，可等价地写成对反传系数的扰动：

$$
\widetilde g=g_y+u(g_{1-y}-g_y),\qquad \widetilde y=y+u(1-2y).
$$

我们的实现用 $\operatorname{softplus}(z)-z\widetilde y$ 提供反向梯度，Alice 的本地参数更新和回传给 Bob 的切分梯度由同一个 $\widetilde y$ 算出。Laplace 方案逐样本抽取均值为 0、尺度为 $1/\varepsilon$ 的随机量 $u$；扰动后的系数可能超出 0 到 1，它不表示概率。Discrete 方案以 $1/(1+e^\varepsilon)$ 的概率令 $u=1$，否则取 0，相当于随机翻转二元系数。预算越小，Laplace 的扰动幅度越大，Discrete 的翻转概率越接近一半。[扰动实现](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/mechanism.py) · [双端反传](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/models.py)

**隐私保证覆盖 Bob 可见的整段训练通信。** 比较的两份数据具有相同特征，只替换一条样本的标签。每条样本只访问一次，且随机化满足论文假设时，[论文 §4.1–4.2](https://arxiv.org/abs/2203.02073v1) 对两路分别扰动给出 $(2\varepsilon,0)$ 上界；在分叉前共用一次随机化后，这条标签对回传梯度和模型状态的影响都经过同一输出，后续由此产生的消息属于后处理，上界收紧为 $(\varepsilon,0)$。本地参数的梯度裁剪用于控制更新幅度，不参与这个隐私界的推导。

## 3. 固定数据和训练条件，只比较扰动方式

**表 1　三套公开数据的预测任务与单遍训练规模。**

| 数据集 | 版本与预测目标 | 训练 / 留出 | 训练批次 |
| --- | --- | ---: | ---: |
| `bank` | UCI `bank-additional-full.csv`；定期存款订阅 | 32,950 / 8,238 | 129 |
| `credit` | UCI Default of Credit Card Clients；下月违约 | 24,000 / 6,000 | 94 |
| `bank_marketing` | 隐语教程使用的 UCI `bank.csv` 小样本；定期存款订阅 | 3,616 / 905 | 15 |

两套银行数据来自同一个 [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) 项目；[信用卡违约数据](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) 来自另一项目。我们用种子 2026 打乱行号，按约 80% / 20% 划分，不按标签分层。银行数据去掉通话结束后才能知道的 `duration`，信用数据去掉 `ID`，并把 `SEX`、`EDUCATION`、`MARRIAGE` 作为类别特征。标准化和独热编码只在训练集拟合。公开数据按行号对齐，这一步没有部署隐私求交。[数据处理](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/datasets.py)

隐语（SecretFlow）负责定义参与方、分配数据和运行拆分训练；TPSL 扰动和耦合反传用 PyTorch 自行实现。两端各使用两层、宽度为 64 的 ReLU MLP，Alice 另接二分类输出层。每次训练只走一遍，批大小 256，SGD 学习率 0.25，两端本地参数梯度的范数上限为 0.5。各条件共享数据划分和批次顺序，以 42、43、44 三个种子配对重复。[实验入口](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/run_experiment.py)

**表 2　每个数据集的 10 种配置，三套数据共 30 个条件、90 次训练。**

| 方法 | 参数 | 用来比较什么 |
| --- | --- | --- |
| 无防御 | 1 组 | 按真实标签反传，检验基线的标签可区分度 |
| Laplace TPSL | ε = 0.1、1、10 | 连续扰动下的隐私与效用取舍 |
| Discrete TPSL | ε = 0.1、1、10 | 同一预算下，随机翻转的表现 |
| Gaussian | σ = 10、1.25、0.2 | 切分梯度加按候选梯度距离缩放的各向同性噪声；Alice 更新另用独立标量噪声。作为经验对照 |

我们把指标分在两处计算。**预测效用**用留出集 ROC-AUC 衡量，同时记录平均精确率（AP）和二元交叉熵（BCE）。**标签可区分度**用训练梯度上的攻击 ROC-AUC 衡量：隐语的 NormAttack 看梯度范数，Spectral 看梯度沿批内主要方向投影的幅度；SDA 额外拿到两类候选梯度，是信息更充分的白盒参照。Norm 与 Spectral 按实际批大小还原梯度尺度，避免最后一个小批次影响比较。AUC 接近 0.5 表示按该评分排序接近随机；低于 0.5 还可能是方向反了，不能直接解释为更安全。[评测口径](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/evaluation.py)

## 4. 标签信号降了多少，预测损失了多少？

**表 3　三套数据单遍拆分训练的 30 个条件。** 每格为留出集 ROC-AUC / 训练梯度 SDA ROC-AUC，取种子 42、43、44 的均值。[完整汇总](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/summary.csv)

| 条件 | `bank` | `credit` | `bank_marketing` |
| --- | ---: | ---: | ---: |
| 无防御 | 0.7721 / 1.0000 | 0.6963 / 1.0000 | 0.5572 / 1.0000 |
| Laplace ε = 0.1 | 0.7256 / 0.5291 | 0.5817 / 0.5288 | 0.6136 / 0.5447 |
| **Laplace ε = 1** | **0.7704 / 0.7270** | **0.6918 / 0.7277** | **0.5691 / 0.7426** |
| Laplace ε = 10 | 0.7725 / 0.9999 | 0.6961 / 0.9998 | 0.5582 / 0.9998 |
| Discrete ε = 0.1 | 0.4744 / 0.5234 | 0.4957 / 0.5241 | 0.5222 / 0.5095 |
| Discrete ε = 1 | 0.7501 / 0.7269 | 0.6601 / 0.7271 | 0.5409 / 0.7276 |
| Discrete ε = 10 | 0.7721 / 1.0000 | 0.6963 / 1.0000 | 0.5572 / 1.0000 |
| Gaussian σ = 10 | 0.6967 / 0.5250 | 0.5587 / 0.5281 | 0.5338 / 0.5439 |
| Gaussian σ = 1.25 | 0.7642 / 0.7119 | 0.6845 / 0.7136 | 0.5514 / 0.7244 |
| Gaussian σ = 0.2 | 0.7715 / 0.9998 | 0.6961 / 0.9998 | 0.5567 / 0.9997 |

### 只看范数，会漏掉什么？

无防御时，按表中的数据集顺序，三套数据的 Norm AUC 分别为 0.9750、0.9363、0.9495，SDA 都为 1.0000。Laplace 取 ε = 1 后，Norm 降到 0.5591、0.5589、0.5668，Spectral 分别为 0.5500、0.5604、0.6216，SDA 却仍有 0.7270、0.7277、0.7426。梯度范数已经不太能区分标签，但在额外给出候选梯度的情况下，标签信号仍然可见。这里的候选梯度是评测额外提供的，标准协议里的 Bob 并不会直接收到它们。

### 预算从 1 降到 0.1，credit 的效用损失更大

Laplace 取 ε = 1 时，`bank` 和 `credit` 的留出 AUC 相对无防御只低 0.0017 和 0.0045。预算收紧到 0.1，两者的 SDA AUC 都降到约 0.529，留出 AUC 分别降到 0.7256 和 0.5817，`credit` 的降幅更大。`bank_marketing` 同一条件下的均值反而升到 0.6136，但留出集只有 905 条，三种子的留出 AUC 样本标准差为 0.0473；我们没有换划分做验证，也没有做显著性检验，因此把这次上升留在当前划分里解释。

同取 ε = 1，Laplace 和 Discrete 在 `bank`、`credit` 上的 SDA AUC 接近，Laplace 的留出 AUC 分别高 0.0203 和 0.0317；到了 `bank_marketing`，Laplace 的留出 AUC 和 SDA AUC 都更高。Gaussian 只在实测区分度相近时作对照：`bank` 和 `credit` 上，σ = 10 与 Laplace ε = 0.1 的 SDA AUC 都约为 0.53，Gaussian 的留出 AUC 分别低约 0.0289 和 0.0230。这里对齐的是实测 SDA，不是隐私预算。

### 单遍、公开数据和白盒评测限定了结论的范围

实测 SDA AUC 与噪声模型预测值的最大绝对差约为 0.0369，出现在 `bank_marketing` 的 Laplace ε = 1、种子 43。这项核对检查扰动行为是否与预期相符；差分隐私上界仍来自第 2 节的理论条件。我们的训练是单机公开数据模拟，使用固定伪随机种子，评测时可见真实标签。多轮训练、真实跨机构部署以及额外发布私有评测统计量的隐私开销不在本次验证范围内；三次公开数据重复实验也不能等同于私有场景下只用一份预算发布三次运行结果。[逐次记录](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/runs.csv)

## 5. 复现入口与组内分工

固定实验提交为 `ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8`。[复现说明](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/README.md) 记录的环境为 Apple Silicon macOS、Python 3.10.22、SecretFlow 1.12.0b0、Ray 2.42.0、PyTorch 2.5.1。按说明安装依赖、准备公开数据并运行单元测试，再启动训练。重新跑实验时，把结果写到新目录，再对新目录运行[校验脚本](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/validate_results.py)；它会重写目标目录下的汇总 CSV。

[逐次结果与配置](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/runs.json) 和[条件汇总](https://github.com/JettyCoffee/tpsl-secretflow-experiment/blob/ff135f1e82f49d1ef9348bb17ffbfb33152d1ac8/results/summary.csv) 随固定版本保存。逐次耗时覆盖训练与训练梯度评测，不含数据预处理和测试预测，也不作为通信性能基准。

| 成员 | 分工 |
| --- | --- |
| 贾馨雨（组长） | 统筹课题与实验设计，梳理论文机制和保证边界，整合报告和 PPT，负责课堂汇报。 |
| 马舒童 | 负责数据版本与预处理、实验配置和结果汇总，分析不同预算下的隐私与效用取舍。 |
| 陈子谦 | 负责 TPSL 实现、隐语双端训练接入、评测和复现脚本。 |
