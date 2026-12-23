# 数据说明

仓库保留三份经过校验的 gzip CSV，方便在离线环境复现实验。训练脚本默认直接读取这些文件，不会联网下载。

| 文件 | 来源 | 行数 | 标签 | 实验中排除的列 | gzip 文件 SHA-256 |
| --- | --- | ---: | --- | --- | --- |
| `bank.csv.gz` | UCI Bank Marketing，`bank-additional-full.csv` | 41,188 | `y` | `duration` | `3a37c91ac32be54ea08c9d193d50604cc5da3aaf8b3d2f67372d997b945b154e` |
| `credit.csv.gz` | UCI Default of Credit Card Clients | 30,000 | `default payment next month` | `ID` | `c1f469f03a9572966414c196501941456b53046e062f27541324a35cc6b6aae5` |
| `bank_marketing.csv.gz` | UCI Bank Marketing，SecretFlow 教程所用 `bank.csv` | 4,521 | `y` | `duration` | `39683b041a5214c00462b3298fd60361740a670f7332f1b6f066000cb249b9a3` |

`bank` 和 `bank_marketing` 来自同一个 UCI 项目的不同版本。前者使用 20 个输入字段的完整版本，后者使用 16 个输入字段的 10% 样本版本。

原始数据：

- [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)，作者 Sérgio Moro、Paulo Rita、Paulo Cortez。
- [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，作者 I-Cheng Yeh。

UCI 页面将两套数据标为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用或再分发时应保留来源和作者信息。

如需从 UCI 原始 ZIP 重建：

```bash
python -m pip install pandas xlrd==2.0.2
python prepare_data.py
python validate_results.py results
```

`prepare_data.py` 会先校验原始 ZIP 的 SHA-256，再检查表格形状，并以固定 gzip 时间戳写出文件。
