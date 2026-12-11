# Figure Index

## Probe activation analysis

目录：[`figures/probe-activation/`](../figures/probe-activation/)

保存四组 valid/repeat 探针的专家激活和路由对比。每个目录同时保留图、底层 CSV/JSON、
绘图脚本和人工结论。

| Pair | 内容 |
|---|---|
| [`pair0`](../figures/probe-activation/pair0/) | 专家激活散点、valid/repeat 激活、路由差异、层分布规律 |
| [`pair1`](../figures/probe-activation/pair1/) | 末三层专家分布、valid/repeat 折线对比、路由热图 |
| [`pair2`](../figures/probe-activation/pair2/) | 层分布规律和路由差异热图 |
| [`pair3`](../figures/probe-activation/pair3/) | 层分布规律和路由差异热图 |

PNG 适合 GitHub 直接预览，SVG 用于无损放大。

## Neuron selection evolution

目录：[`figures/neuron-selection/`](../figures/neuron-selection/)

| 目录 | 含义 |
|---|---|
| [`proposal-v2`](../figures/neuron-selection/proposal-v2/proposal-v2-gallery.html) | 单尺度原始曲线提案，后来因贡献覆盖率不足被否决 |
| [`v2-columns`](../figures/neuron-selection/v2-columns/neuron-selection-gallery.html) | 早期选列结果 |
| [`full12`](../figures/neuron-selection/full12/neuron-selection-gallery.html) | 保留完整诊断数据的 12 专家版本 |
| [`final12`](../figures/neuron-selection/final12/neuron-selection-gallery.html) | “原始拐点门禁 + 累计贡献 knee”的最终 12 专家版本 |
| [`ranking`](../figures/neuron-selection/ranking/ranking_and_top12_comparison.svg) | 全局排名与 Top-12 对比 |
| [`postnorm-top5`](../figures/neuron-selection/postnorm-top5/gallery.html) | final residual 与 post-final-RMSNorm 下 Top-5 神经元贡献对比 |

这些目录刻意保留了被否决的中间版本，用于解释选列规则为何从固定列数、单尺度拐点演进到
双口径选择；不要把 `proposal-v2` 当作最终编辑配置。

## Evaluation figures

- [AIME25 alpha sweep](../experiments/04-aime25-alpha-sweep/aime-alpha-sweep-summary.svg)
- [AIME24 per-question output tokens, three seeds](../experiments/05-aime24-alpha5/aime2024-output-tokens-by-question-and-seed.svg)
- [AIME25 per-question output tokens, three seeds](../experiments/04-aime25-alpha-sweep/aime2025-output-tokens-by-question-and-seed.svg)
- [AIME26 per-question output tokens, three seeds](../experiments/06-aime26-alpha5/aime2026-output-tokens-by-question-and-seed.svg)
- [GPQA Diamond per-question output tokens, three seeds](../experiments/07-gpqa-alpha5-64x3/gpqa-output-tokens-by-question-and-seed.svg)
- [Pre/postnorm ranking](../experiments/03-final-residual-scoring/ranking_pre_vs_post_norm.svg)
- [Pre/postnorm screenshot](../experiments/03-final-residual-scoring/screenshot-ranking-pre-vs-post-20261210.png)

三张逐题 token 图均将 seed 7001/7002/7003 分面展示，不对 seed 求平均。图中比较未编辑
W4A8 与 `alpha=5` 编辑权重，底层数值保存在对应实验目录的
`aime-token-comparison-by-seed.csv`。绘图脚本为
[`src/local_p50c/plot_aime_token_comparison.py`](../src/local_p50c/plot_aime_token_comparison.py)。
