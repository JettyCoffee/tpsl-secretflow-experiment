# 提交文件

- `TPSL-report.pdf`：课程实验报告，适合直接提交。
- `TPSL-report.md`：报告的可编辑正文和原始链接。
- `TPSL-presentation.pptx`：14 页汇报 PPT，逐页附讲稿和资料来源。

PPT 的顺序是：问题背景、隐私预算、GradPerturb、两路耦合更新、SecretFlow 实现、实验配置、攻击指标、主实验结果、划分鲁棒性、方法对比、结论与分工。按讲稿正常展开约 10 到 12 分钟；如果课堂限时较短，可压缩第 3–4 页的推导和第 13 页的方法横向对比。

如果修改报告正文，需要同时检查 PDF 中的表格、公式、分页和引用是否仍一致。如果修改实验数值，应先更新 `results/`，依次运行 `python validate_results.py results` 和 `python analyze_results.py`，再同步报告和 PPT，避免三处口径不同。
