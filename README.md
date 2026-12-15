# DeepSeek V4.1 Overthinking Experiments

This repository archives the key code, experiment records, logs, and paired
evaluation results used to study and suppress overthinking in a quantized
DeepSeek V4.1 model on Ascend.

模型权重未纳入仓库。`experiments/` 中保留的是可审计的配置、完整性记录、逐样本结果、
汇总报告和关键日志。

## 结论摘要

| 实验 | 规模 | 主要结果 |
|---|---:|---|
| 阶段一 `top=2, cols=64, alpha=6` | 探针 16 条 + 留出 26 条 | 无效且回归；留出平均输出 `+1233 tokens`，正确率 `100% -> 92.3%` |
| AIME 2025 final-resid v2 | 30 题 x 3 seeds | `alpha=5` 为该组最佳：`90/90` 正确，平均 `6411.6 tokens`，比未编辑 W4A8 少 `601.9`（`-8.6%`） |
| AIME 2026 alpha=5 | 30 题 x 3 seeds | `89/90 -> 90/90`，平均输出减少 `1108.0 tokens`（`-11.6%`） |
| GPQA Diamond alpha=5 | 198 题 x 3 seeds | `91.58% -> 92.09%`，总体平均输出 `+119.3 tokens`（`+1.74%`），但基线最长 5% 轨迹平均缩短 `17.5%`（`>=50k` 的 9 条全部缩短） |
| post-final-RMSNorm alpha sweep | 198 题 x 3 seeds x 9 alphas | 权重生成完成，评测未完成；等待 NPU，不作为实验结论 |

当前最稳妥的结论是：p50c 编辑链路已经打通，在 AIME 2025 和 AIME 2026 上均可稳定降低输出长度并保持 `90/90` 正确率；
在 GPQA Diamond 上总体平均输出略有增加，但对基线极长轨迹仍有明显压缩（最长 5% 平均缩短 `17.5%`，最大值从 `114,910` 降到 `72,249 tokens`）。
编辑对既有极长思考有抑制作用，但跨数据集整体收益尚未稳定泛化，现有结果不足以支持直接部署。

## 仓库结构

```text
src/
  local_p50c/       本地严格配对、多窗口、A/B 评测实现
  remote_a2/        上游 A2 口径的 Ascend 适配、拐点选择和最终残差重打分
tests/
  local_p50c/       本地实现的 CPU 合约测试
  remote_a2/        A2 和 final-residual 的 CPU 合约测试
experiments/
  01-...08-...      按时间和方法演进排列的原始结果、报告与日志
docs/
  overthinking-p50c-technical-report/
                    自包含 HTML 技术报告、离线前端资产和分析工作簿
  overthinking-p50c-experiment-summary.md
                    Smart Benchmark v2.0 中的原始分析报告
  experiment-summary-original.md  实验过程长文记录
  EXPERIMENT_INDEX.md              每组实验的证据入口
  DESIGN.md                        工具链设计文档（场景、接口、测试设计、DFX）
  DT_TESTING.md                    DT 设计与测试举证（用例清单、覆盖率、评审记录）
  FIGURES.md                       图表索引与版本说明
  PROVENANCE.md                    源代码来源与抽取说明
figures/
  probe-activation/  4 组探针的路由和专家激活图、数据、脚本与结论
  neuron-selection/ 神经元选列演进、排名和 postnorm 对比图
```

## 已验证 Norm 前实现入口

当前 final-resid v2 主线的必要实现位于：

```text
src/local_p50c/
  build_aime25_probe_candidates.py  AIME25 每题 4 seeds 探针候选
  launch_from_json.py               启动 vLLM 并加载指定权重
  a2_edit_finalresid.py             alpha 扫描与 MXFP4 权重编辑
src/remote_a2/
  ascend_a2_measure.py              terminal-36 与专家 seg 激活采集
  ascend_a2_score.py                专家 q 打分和多尺度拐点
  ascend_probe_worker.py            Ascend 路由及 W2 hook
  ascend_final_resid_worker.py      final RMSNorm 输入 pre-hook
  measure_final_resid.py            Norm 前 final residual 采集(v1)
  rescore_final_resid.py            Norm 前方向专家重打分
  select_final12_neurons.py         12 专家内 v2 列选择
```

历史 Norm 后实现单独保留为 `ascend_postnorm_resid_worker.py`、
`measure_postnorm_resid.py` 和 `rescore_postnorm_resid.py`，不得与上述
Norm 前输入、排名和列清单混用。

完整技术报告入口：
[`docs/overthinking-p50c-technical-report/overthinking-p50c-technical-report.html`](docs/overthinking-p50c-technical-report/overthinking-p50c-technical-report.html)。
报告使用仓库内 KaTeX、ECharts、字体、图表和分析工作簿，不依赖外部 CDN。

`experiments/00-badcase-selection/` 预留给历史 badcase 筛选证据。整理期间原始目录
被外部任务移走，原始 JSON 未被重建；相关已确认结论仍记录在
[`docs/experiment-summary-original.md`](docs/experiment-summary-original.md)。

## 快速核验

CPU 合约测试不需要模型权重或 NPU：

```bash
python -m pip install -r requirements.txt
pytest -q tests/local_p50c
pytest -q tests/remote_a2
```

两组测试必须使用独立 pytest 进程，因为两条历史实现都包含名为
`p50c_apply.py` 的顶层模块。`tests/local_p50c/test_a2_edit.py` 是脚本式自测，
用 `python tests/local_p50c/test_a2_edit.py` 单独运行。

用例清单（功能 / 异常 / 边界）、覆盖率与评审记录见
[`docs/DT_TESTING.md`](docs/DT_TESTING.md)。

NPU 采集和权重编辑需要完整 vLLM Ascend 运行环境、原始 checkpoint 和对应服务配置。
抽取后的代码保留核心算法与运行脚本，但不是可脱离模型环境执行的端到端 demo。

## 关键约束

- valid/repeat 必须来自同一 prompt、同一权重、同一生成参数，仅 seed 不同。
- thinking 响应按 `reasoning + "\n" + content` 计算长度和回放。
- 正式目标至少排除 `complete_pairs=0`；稳妥口径要求 `>=3/4`。
- 末层方向必须使用 final residual，在 final RMSNorm 之前定义；不能使用旧的
  Layer 39 `ffn_out` 自相关方向直接编辑。
- 神经元列选择使用“原始曲线拐点门禁 + 累计贡献 knee”，不使用固定 64 列。
- `paired_diff_loose` 会用全局均值补缺失侧，其分数必须与 coverage 一起解读。
- Norm 前复现使用 `a2_edit_finalresid.py`，Norm 后扫描使用
  `a2_edit_postnorm.py`；两条路径的末层方向、专家排名和列清单不得混用。

## 未纳入内容

- 所有 `*.safetensors` 权重分片和编辑后 checkpoint。
- 可重新生成的大型激活张量、缓存、PID 和锁文件。
- 与 overthinking 无关的 vLLM Ascend 源码。

详细的纳入清单与结果入口见
[`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md)。
全部图表入口见 [`docs/FIGURES.md`](docs/FIGURES.md)。
