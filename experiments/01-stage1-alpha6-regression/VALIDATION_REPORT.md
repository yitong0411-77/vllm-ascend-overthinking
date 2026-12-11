# p50c 编辑后 A/B 验证报告

## 结论

本次编辑 **未通过验证，不应部署**。

训练探针上的平均长度变化接近零，置信区间跨零；留出 AIME 集反而显著
变长，并新增 2 个触顶错误。该结果不支持“编辑有效”，也不支持继续扩大
相同配置的 seed 评测。

## 被验证的编辑

- 原模型：`DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119`
- 编辑模型：`edited-half-w4a8-p50c-alpha6-top2`
- 探针：AIME 题 `1, 9, 11, 27` 的 4 对 valid/repeat
- 目标筛选：要求 `T_u=36` 与 `T_s=24` 均覆盖 4/4 对探针
- 选中目标：
  - `layers.39.ffn.experts.292.w2`，`q=3.8832`
  - `layers.39.ffn.experts.2.w2`，`q=3.6566`
- 编辑参数：`top=2, cols=64, alpha=6, min_pairs=4`

权重完整性检查通过：仅重写 `model-00042-of-00048.safetensors`，变化严格
限于上述两个专家的 `w2.weight` 和 `w2.scale`，其余 58 个条目链接原模型，
没有意外 tensor 变化。

## A/B 协议

两侧服务启动参数完全一致，仅替换模型根目录：

- `temperature=1`
- `top_p=1`
- `max_tokens=32768`
- 相同 prompt、相同 seed、相同 vLLM/Ascend 服务配置
- Probe：4 题 x 4 seeds，共 16 个配对样本
- Heldout：排除 4 道编辑题后的 26 题 x seed 7001，共 26 个配对样本

32k 上限高于 4 对历史 repeat 的最大长度 18,603 tokens；达到上限的输出
明确计为触顶，而不是正常输出。

## 结果

| 指标 | 原权重 | 编辑后 | 变化 |
|---|---:|---:|---:|
| Probe 正确率 | 16/16 | 16/16 | 0 |
| Probe 平均 tokens | 7,477.2 | 7,447.9 | -29.3 (-0.4%) |
| Probe P50 tokens | 7,696 | 6,551 | -1,145 |
| Probe P95 tokens | 11,415 | 13,324 | +1,909 |
| Heldout 正确率 | 26/26 | 24/26 | -7.69 pp |
| Heldout 平均 tokens | 6,166.3 | 7,399.4 | +1,233.2 (+20.0%) |
| Heldout P50 tokens | 2,742 | 2,978.5 | +236.5 |
| Heldout P95 tokens | 22,218.3 | 31,819.5 | +9,601.2 |
| Heldout 触顶数 | 0 | 2 | +2 |
| 周期循环数 | 0 | 0 | 0 |

Probe 平均 token 差的 paired bootstrap 95% CI 为
`[-997.7, +897.6]`，没有稳定改善证据；16 条中 9 条变短、7 条变长。

Heldout 平均 token 差为 `+1233.2`，95% CI 为
`[+211.0, +2593.9]`，区间完全为正，说明编辑后输出显著变长。
26 条中 9 条变短、7 条不变、10 条变长。

## 失败样本

- 题 `14 / seed 7001`：`22,186 -> 32,768` tokens，原权重正确，编辑后
  触顶且答案错误。
- 题 `29 / seed 7001`：`22,229 -> 32,768` tokens，原权重正确，编辑后
  触顶且答案错误。

Heldout 其他较大回归：

- 题 19：`10,834 -> 15,655`，`+4,821`
- 题 28：`4,536 -> 8,418`，`+3,882`
- 题 10：`9,501 -> 11,627`，`+2,126`

## 判断

本次 `alpha=6 / top=2 / cols=64` 编辑：

1. 没有在训练探针上产生可统计确认的平均长度下降；
2. 使 heldout 长尾显著恶化；
3. 把两条原本正确且正常停止的输出变成触顶错误；
4. 未通过准确率和触顶数两个验收门槛。

应继续使用原 half-W4A8 权重。本次编辑目录只保留作失败实验审计，不应用于
服务部署。下一轮需要重新选择更保守的编辑剂量或目标，例如先做
`top=1`、更低 `alpha` 的剂量扫描，并在小规模 paired A/B 通过后再扩展。

## 证据文件

- `validation-stage1-probes-report.json`
- `validation-stage1-heldout-report.json`
- `validation-stage1-a-probes/`
- `validation-stage1-b-probes/`
- `validation-stage1-a-heldout/`
- `validation-stage1-b-heldout/`
- `edited-half-w4a8-p50c-alpha6-top2/edit_integrity.json`
- `/data01/yt/vllm-ascend-yt/tools/overthinking/.teacher-forced-curated-v2-20261208/formal/score.json`
