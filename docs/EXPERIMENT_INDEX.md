# Experiment Index

## Integrated HTML technical report

目录：[`overthinking-p50c-technical-report/`](overthinking-p50c-technical-report/)

- 主报告：[`overthinking-p50c-technical-report.html`](overthinking-p50c-technical-report/overthinking-p50c-technical-report.html)
- 覆盖原理公式、探针选择与片段示意、final-resid v2 alpha=5 分层结论，以及
  AIME 2025/2026 和 GPQA Diamond 的逐题逐 seed token 图表与完整明细。
- 报告目录包含离线 ECharts、KaTeX、字体、SVG 图和分析工作簿。

## 01 Stage-one alpha=6 regression

目录：`experiments/01-stage1-alpha6-regression/`

这是必须保留的负向结果。固定 2 个专家、每专家 64 列、`alpha=6` 的编辑在探针上
几乎没有缩短输出，并在留出集上造成精度和长度回归。

- 人类可读结论：`VALIDATION_REPORT.md`
- 逐组统计：`validation-stage1-*-report.json`
- 权重写回完整性：`edit_integrity.json`
- 四组运行身份：`manifest-*.json`

## 02 Remote A2 scoring

目录：`experiments/02-remote-a2-scoring/`

复现上游 A2 统计口径：terminal-36 残差方向、生成段全段专家均值、
`paired_diff_loose` 缺失补齐。共评分 13,549 个专家。

- 原始打分：`score.json`
- 多尺度拐点后处理：`score-elbow.json`
- 路由与采集证据：`capture-evidence.json`
- 关键运行日志：`score.log`

注意：旧方向下 Top18 中 Layer 39 占 16 个，后续证明主要是末层方向自相关边界效应，
不能直接作为编辑目标。

## 03 Final-residual and postnorm rescoring

目录：`experiments/03-final-residual-scoring/`

这里保存末层方向定义修正及 post-final-RMSNorm 对照。

- final residual 重打分：`rescored-final-resid.json`
- postnorm 重打分：`rescored-postnorm.json`
- 排名对比：`ranking_pre_vs_post_norm.svg`
- 采集日志：`pipeline.log`
- alpha 1-6 编辑清单：`alpha1-6-edit-manifest.json`
- 神经元曲线和图表演进：`../../figures/neuron-selection/`

final-resid v2 将拐点名单从 18 个收敛到 12 个，并剔除了完整配对为 0/4 的弱证据目标。
后续 postnorm 路线只保留 5 个专家，评测仍在进行。

## 04 AIME 2025 alpha sweep

目录：`experiments/04-aime25-alpha-sweep/`

30 题、三个固定 seed，每组 90 次生成。包含 native、未编辑 W4A8 和
`alpha=3/4/5/6` 六组。

- 汇总：`REPORT.md`
- 完整指标及逐题配对：`report.json`
- 每次生成：`collections/<group>/question-<id>-seed-<seed>.json`
- 可视化：`aime-alpha-sweep-summary.svg`
- 分 seed 逐题 token 图：`aime2025-output-tokens-by-question-and-seed.{png,svg}`
- 分 seed 逐题 token 数据：`aime-token-comparison-by-seed.csv`
- 主运行日志：`sweep.log`

`alpha=5` 在这组数据上为最佳剂量：90/90 正确，平均输出比未编辑 W4A8 少
601.9 tokens。`alpha=6` 重新变长，说明剂量响应并不单调。

## 05 AIME 2024 alpha=5

目录：`experiments/05-aime24-alpha5/`

30 题、三个 seed，未编辑与 `alpha=5` 各 90 条。正确率均为 100%，但编辑后平均输出
增加 589.6 tokens。该结果反驳“alpha=5 可稳定缩短所有 AIME 输出”。

- 分 seed 逐题 token 图：`aime2024-output-tokens-by-question-and-seed.{png,svg}`
- 分 seed 逐题 token 数据：`aime-token-comparison-by-seed.csv`

## 06 AIME 2026 alpha=5

目录：`experiments/06-aime26-alpha5/`

30 题、三个 seed。编辑后 `89/90 -> 90/90`，平均输出减少 1108.0 tokens。

- 分 seed 逐题 token 图：`aime2026-output-tokens-by-question-and-seed.{png,svg}`
- 分 seed 逐题 token 数据：`aime-token-comparison-by-seed.csv`

## 07 GPQA Diamond alpha=5

目录：`experiments/07-gpqa-alpha5-64x3/`

198 题、三个 seed，两组共 1,188 条结果。

- 汇总：`REPORT.md`
- 完整指标：`report.json`
- 逐样本配对表：`paired.csv`
- 原始响应：`collections/`
- 分 seed 逐题 token 图：`gpqa-output-tokens-by-question-and-seed.{png,svg}`

编辑后准确率增加 0.51 个百分点，但平均输出增加 1.74%。这说明 AIME 上的 token
收益没有泛化到 GPQA。

## 08 Postnorm GPQA alpha sweep (pending)

目录：`experiments/08-postnorm-gpqa-sweep-pending/`

计划评测 `alpha=0.25/0.5/0.75/1/2/3/4/5/6`，每组 594 条。当前只完成未编辑 W4A8
基线复用和九组编辑权重生成；NPU 被其他任务占用，九组评测均为 0/594。

- 当前状态：`status.json`
- 计划：`PLAN.md`
- 权重完整性证明：`weights/*/edit_integrity.json`
- 等待原因：`run.log`

该目录没有正式结果，不能与已完成实验合并统计。
