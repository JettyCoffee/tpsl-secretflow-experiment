# 实验结果说明

本目录保存主实验的 90 次运行，以及 `bank_marketing` 上按 6 种数据划分整理的补充实验。

| 文件 | 内容 |
| --- | --- |
| `runs.json` | 运行环境、公共配置、数据元信息和 90 条逐次记录 |
| `runs.csv` | 与 JSON 中 `runs` 完全对应的表格版本 |
| `summary.csv` | 按数据集和方法参数分组的均值与样本标准差 |
| `robustness/2026.json` 至 `2031.json` | 6 种划分下的 54 条记录，其中 9 条是原配置复跑 |
| `comparisons.csv` | 同数据、同划分、同训练种子的防御组与无防御组配对差值 |

主要字段：

- `test_auc`、`test_ap`、`test_bce`：留出集预测效用。
- `norm_auc`：SecretFlow `NormAttack` 对训练切分梯度的标签排序 AUC。
- `spectral_auc`：训练梯度在批内首个主方向上的投影幅度 AUC。
- `sda_auc`：已知两类候选梯度时的白盒投影分数 AUC。
- `expected_sda_auc`：由当前扰动分布直接计算的理论排序 AUC，用于机制核对。
- `attack_rows`、`attack_batches`：攻击实际覆盖的训练行数和批次数。
- `train_and_attack_seconds`：训练和训练梯度评测耗时，不含预处理和留出集预测。

攻击 AUC 越接近 0.5，说明当前评分方向越接近随机排序。低于 0.5 可能表示方向相反，不应直接解释为“比随机更安全”。Gaussian 的 `sigma` 不是纯差分隐私预算，结果表不会为它填写 `epsilon`。

从仓库根目录执行以下命令可做只读校验：

```bash
python validate_results.py results
python analyze_results.py
```

第一条命令校验主实验的运行矩阵、CSV/JSON、汇总统计、攻击覆盖范围和数据哈希。第二条命令继续核对 54 条补充记录、2026 原配置复跑和配对比较表。只有需要重建文件时才使用 `validate_results.py results --rewrite-summary` 或 `analyze_results.py --write`。
