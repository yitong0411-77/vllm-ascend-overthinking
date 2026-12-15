# DT 设计与测试举证文档（vllm-ascend-overthinking）

| 项目 | 内容 |
|---|---|
| 文档版本 | V1.0 |
| 文档日期 | 2026-12-15 |
| 对应代码 | `vllm-ascend-overthinking` commit `9927bf7`（`main`，已推送） |
| 适用范围 | `src/local_p50c/`、`src/remote_a2/`、`tests/` |
| 被测特性 | DeepSeek V4.1 overthinking 抑制工具链（p50c 闭式权重编辑） |
| 上游文档 | `docs/DESIGN.md`（§2.13、§5）、`README.md`、`docs/PROVENANCE.md` |
| 评审状态 | **尚未评审**（见第 6 章，评审记录表留空待填） |

本文档按"开发者测试"考核口径组织：DT 设计说明 → 用例清单（功能 / 异常 / 边界三维标注）→ DT 代码质量与覆盖率 → 评审记录 → 缺口与改进。所有数字均为 2026-12-15 本机实跑结果，可按第 2.3 节命令复现。

仓库地址：<https://github.com/yitong0411-77/vllm-ascend-overthinking>

---

## 0 举证摘要

**被测对象**：DeepSeek V4.1 overthinking 抑制工具链（`vllm-ascend-overthinking`，commit `97e62e1`）。该工具链通过 4 对同题探针采集 MoE 专家激活，闭式计算 overthinking 方向并对 12 个路由专家的 1,072 个神经元列做 MXFP4 字节保持的秩一编辑，再以严格配对的在线 A/B 评测验证。

**DT 设计（文档举证：本文档、`docs/DESIGN.md` §5）**：按"正确性 > 稳定性 > 性能"原则设计四层测试策略（T1 CPU 合约测试 → T2 单对 smoke 采集 → T3 正式采集 → T4 在线 A/B 验收），下层不通过不上层，T2→T3 与 T4 的门禁均以代码断言形式固化。场景分析覆盖 4 个特性（量化格式编解码与字节保持编辑、专家打分/拐点选择/神经元选列、配对评测与长时监督、多窗口锚点与跨 chunk 聚合）；其中前三个特性的功能、异常、边界三类场景均有用例，第四个特性（多窗口锚点）缺异常类用例，已列入改进项。

**DT 代码（PR 举证：`tests/local_p50c/`、`tests/remote_a2/`）**：共 6 个测试文件、35 个 pytest 用例 + 1 个脚本式自测（5 段断言），全部纯 CPU 运行、不依赖 NPU 与模型权重，合计约 8 秒。按类型划分：功能类 26 个、异常类 7 个、边界类 11 个。三个特性三类齐全。2026-12-15 本机实跑：`tests/local_p50c` 21 passed、`tests/remote_a2` 14 passed、脚本自测 ALL PASSED，通过率 100%。

**DT 代码质量**：核心被测模块行覆盖——`a2_edit.py` 91%、`rescore_final_resid.py` 89%、`elbow_selection.py` 87%、`validate_edit_gpqa.py` 74%，6 个有直接对应测试文件的模块合计 71%；用例命名 `test_<行为>_<预期>`、各自独立建临时目录与假 checkpoint、固定随机种子、异常路径均断言具体错误类型，并含一条用 `inspect` 锁定"末层方向必须用 pre-hook"的契约测试。

**自评与差距**：对照档位规则自评良好。尚未达到"优秀"的原因：`validate_edit_aime.py`（在线验收门禁所在模块）无直接单测；`test_a2_edit.py` 为脚本式、未被 pytest 收集。两项已列入第 7 章高优先级改进项。

**评审状态**：尚未进行 Committer 组内评审，评审记录表已在第 6 章预留（评审人、日期、档位、评语待填）。

---

## 1 DT 设计说明

### 1.1 被测对象与测试目标

工具链要做的事是：在 40 层 DeepSeek V4.1 Flash MoE（每层 384 个路由专家，Top-6 路由）的 W4A8 量化 checkpoint 上，用 4 对探针（同题、同权重、仅 seed 不同的 valid/repeat 轨迹）做一次 teacher-forced 回放，采集残差与专家 W2 输入统计，闭式算出 overthinking 方向 `u`、专家分数 `q = uᵀW2·Δa` 与列贡献 `s_j`，再对选中的 12 个专家、1,072 个神经元列做秩一编辑 `W2 ← W2 − α·u·cᵀ`，最后用严格配对的在线 A/B 评测验证。

DT 要回答三个问题：

1. **数值约定是否锁死**：MXFP4 的 nibble 顺序、E8M0 尺度取整、FP8 块尺度——任何一处漂移都会让"字节保持编辑"失效，而且在线上表现为精度回归而不是报错。
2. **算法选择是否可复现**：拐点选择、神经元选列、末层方向定义——输入不变时输出必须确定，且对尺度变换不敏感。
3. **评测结果是否可信**：服务被替换、请求被篡改、配对不齐时必须拒绝出结果，而不是混入数据。

### 1.2 测试分层与策略

原则是**正确性 > 稳定性 > 性能**；按"越上层越贵、越依赖 NPU"分四层，**下层不通过不上层**。

| 层 | 名称 | 运行环境 | 目的 | 入口 |
|---|---|---|---|---|
| **T1** | CPU 合约测试 | 无 NPU、无权重、无 vLLM，约 10 秒 | 锁定编解码约定、配对数学、拐点算法、编辑字节保持、评测器解析与监督决策 | `pytest -q tests/local_p50c`、`pytest -q tests/remote_a2`、`python tests/local_p50c/test_a2_edit.py` |
| T2 | smoke 采集（单对探针） | NPU | hook 装配正确、路由恢复与真实分派一致、**hook 不改变采样输出** | `ascend_a2_measure.py --run --pair-index N` |
| T3 | 正式采集 | NPU，需 T2 通过 | 8 条序列完整采集，跨 rank 聚合校验 | `ascend_a2_measure.py --run --verified-smoke-work` |
| T4 | 在线 A/B 验收 | NPU，编辑权重起服 | 正确率、长度分布、长尾、触顶、循环 | `validate_edit_aime.py collect/compare`、`run_gpqa_64x3.py` |

T2 → T3 的硬门禁写在 `ascend_a2_measure.main()`：smoke 的 `capture-evidence.json` 恰好 2 条、每条 `greedy_output_token_matches_baseline=True` 且 `w2_hits` 非空、manifest 除 `pair_index/sequences` 外全部相同。T4 的验收门禁是 `validate_edit_aime.compare` 输出的 `gates`（7 项布尔合取，见 `DESIGN.md` §5.5）。

**本文档的 DT 举证范围是 T1**：它是唯一能脱离 NPU 环境、在 CI 与评审人本机复现的层，也是"DT 代码"考核的落点。T2–T4 属于 NPU 侧验证，其内嵌校验在第 4 章列出但不计入 DT 用例数。

### 1.3 测试环境与约束

- **依赖**：`requirements.txt` = `pytest>=8.0, numpy>=1.26, safetensors>=0.4, torch>=2.4`；`pytest.ini` 只设 `python_files = test_*.py`。
- **两套测试必须分进程**：两条历史实现（`local_p50c` / `remote_a2`）都有顶层模块 `p50c_apply.py`，同进程会互相覆盖。README 与本节均要求两条独立 pytest 命令。
- **源码加载方式**：`test_formats.py` / `test_a2_edit.py` 用 `importlib.util.spec_from_file_location`，其余用 `sys.path.insert`，不依赖包安装。
- **假数据**：单层单专家 64×128 的 MXFP4 `w2` + 一个无关张量（验证不被误改）；native 版为 BF16。合成采集 `build_synthetic_stats` 构造 `ascend-a2-expert-seg-v1` 的 8 序列统计，其中一个目标 `complete_pairs=0` 专门用于验证门禁。
- **本机实跑环境**：Linux aarch64，Python 3.12.16，pytest 8.4.2，无 NPU 参与的纯 CPU 路径。

### 1.4 场景分析（功能 / 异常 / 边界）

| 特性 | 功能场景 | 异常场景 | 边界场景 |
|---|---|---|---|
| **F1 量化格式编解码与字节保持编辑** | MXFP4 解码、编码、往返；FP8 块编解码；秩一编辑只改选中列且每列平行于 u；native / w4a4 两种 checkpoint 端到端编辑 | 编辑目标证据不足（`complete_pairs=0`）被 `min_pairs` 门禁剔除（`test_a2_edit.py` ①）；**本特性无其它异常用例，见第 7 章** | amax=6 → 尺度字节 127、amax=12 → 128（取整临界）；全 448 块尺度恰为 127；未命中 32 元素块逐字节保持；二次编码幂等 |
| **F2 专家打分、拐点选择与神经元选列** | `paired_diff_loose` 缺失侧补齐；量化 checkpoint 上 `score_layer`；多尺度拐点选目标；v1/v2 选列；末层 final-residual 重打分与符号翻转追踪 | 无拐点的直线曲线 → 返回空选择 + `no_significant_elbow`；无拐点的神经元曲线 → `ValueError`；owner 数 ≠ 1、count 不匹配 → `ValueError` | 曲线整体 ×37 后 cutoff 不变（尺度不变性）；负值尾部不参与选择；v2 列数落在 [64,128] 且 16 对齐 |
| **F3 配对评测、答案解析与长时监督** | 10 组答案抽取；配对不齐拒绝出报告；两臂调度跑完后恢复原权重；看门狗区分"长任务"与"卡死" | HTTP 503 后重试成功；`request_sha256` 被篡改 → `Conflict`；服务身份变化 → `Conflict` 且响应进 `quarantine/` | `finish_reason=length` 仍计正确并标 `length_finish`；多字母歧义答案 → None；479 s 判 healthy、480 s 判 replace |
| **F4 多窗口锚点与跨 chunk 聚合** | terminal / event / matched_position 三族 span 构造；重叠 span 合并；all-to-all 逆映射双射；跨 chunk 累加与 fanout 校验 | **无异常用例**：`validate_spans` 的越界/非法类型分支未被测试，见第 7 章 | `locate` 取第 n 次与最后一次出现；`char_to_token` 在序列末尾（偏移 = 长度）的映射 |

F1、F2、F3 三个特性的三类场景均有用例覆盖；**F4 缺异常类用例**（见第 7 章）。按考核口径，F4 若作为独立特性送评会被扣一档，因此第 3.3 节的"3 个特性"按 F1/F2/F3 计。

---

## 2 用例清单

### 2.1 `tests/local_p50c`（pytest 收集 21 个 + 独立脚本 1 个）

| 文件 | 用例 | 特性 | 类型 | 验证点 |
|---|---|---|---|---|
| `test_formats.py` | `test_fp4_nibble_order` | F1 | 功能 | `0x21` 低 nibble=1→0.5，高 nibble=2→1.0 |
| | `test_fp4_scale_convention` | F1 | 边界 | amax=6 → 127；amax=12 → 128 |
| | `test_fp4_roundtrip` | F1 | 功能 | 随机码 + 随机 E8M0 尺度解码后再编码逐元素相等；二次编码幂等 |
| | `test_fp8_roundtrip` | F1 | 功能 + 边界 | 编解码误差 < 0.05；全 448 块尺度 = 127 |
| | `test_edit_math` | F1 | 功能 | 改动列 ⊆ 选中列；每列改动向量平行于 u |
| | `test_native_end_to_end` | F1 | 功能 | BF16 假 checkpoint 编辑端到端，无关张量字节不变 |
| | `test_w4a4_end_to_end` | F1 | 功能 + 边界 | MXFP4 端到端；未命中 32 元素块的 packed/scale 逐字节保持 |
| | `test_schema_v2_candidate_edit` | F1 | 功能 | schema v2 候选编辑路径，integrity 记录窗口与 8 列 |
| `test_window_experiment.py` | `test_anchor_lookup_and_token_mapping` | F4 | 功能 + 边界 | `locate` 第 n 次 / 最后一次；`char_to_token` 末尾映射 |
| | `test_window_families_and_matched_position` | F4 | 功能 | 三族 span 的精确 token 区间（4 个断言） |
| | `test_span_validation_union_and_overlap` | F4 | 功能 | `validate_spans` 对合法输入归一化为元组；`merge_spans` 合并重叠区间 |
| | `test_alltoall_inverse_mapping` | F4 | 功能 | `output_to_input_rows` 双射 |
| | `test_offline_closed_form_and_pareto` | F2 | 功能 | `closed_form_q` 与直接计算一致；`pareto_front` 正确 |
| | `test_summary_overlap_cross_chunk_and_fanout` | F4 | 功能 | `summarize` 跨 chunk 累加与 fanout 校验 |
| `test_gpqa_eval.py` | `test_only_last_content_line_counts` | F3 | 功能 + 边界 | 10 组抽取边界（含 `\boxed{D}`、多字母歧义→None、空串） |
| | `test_cap_is_part_of_normal_evaluation` | F3 | 边界 + 异常 | `finish_reason=length` 仍计正确；缺 `finish_reason` / 空 message → `ValueError` |
| | `test_http_retry_checkpoint_and_resume` | F3 | 异常 | 503 后重试成功；记录落地后续跑跳过；哈希篡改 → `Conflict` |
| | `test_service_identity_change_quarantines_output` | F3 | 异常 | 请求前后 pid 不一致 → `Conflict`，响应进 `quarantine/` |
| | `test_watchdog_distinguishes_long_work_from_a_stall` | F3 | 边界 | 479 s → healthy，480 s → replace；conflict / absent 分支 |
| | `test_worker_runs_both_arms_then_restores` | F3 | 功能 | 调度顺序 w4a8 → alpha5 → restore |
| | `test_report_requires_full_pairs_and_writes_three_artifacts` | F3 | 异常 + 功能 | 配对不齐 → `ValueError` 且不落 REPORT；齐全时三件产物 |
| `test_a2_edit.py`（`main()` 脚本，独立运行） | 5 段断言 | F1 + F2 | 功能 + 异常 + 边界 | ① `min_pairs=3` 剔除 `complete_pairs=0` 目标；② sweep 降幅 > 0、随 α 单调不减、`selected_nonpositive_sj==0`；③ edit 的 `columns` 与输入一致、`q_after < q_before`；④ 无关张量逐字节不变、index 为软链、`unchanged_units_verified > 0`；⑤ 未命中块尺度字节保持 |

### 2.2 `tests/remote_a2`（pytest 收集 14 个）

| 文件 | 用例 | 特性 | 类型 | 验证点 |
|---|---|---|---|---|
| `test_ascend_a2.py` | `test_paired_diff_loose_matches_upstream_substitution` | F2 | 功能 | 缺失 valid 侧用全局均值 `[1,2]` 补齐 → `[6,9]` |
| | `test_mxfp4_decode_low_nibble_first_and_e8m0_scale` | F1 | 功能 | `0xB2` → `[1.0, −1.5]` |
| | `test_quantized_checkpoint_score_path` | F2 | 功能 | 临时 MXFP4 checkpoint 上 `score_layer` 得 q=17.5 |
| | `test_elbow_selection_is_multiscale_and_ignores_negative_tail` | F2 | 功能 + 边界 | 18 陡降 + 1100 平台 + 50 负值 → 选 16–20 个，四个窗口全部贡献 |
| | `test_elbow_selection_is_scale_invariant` | F2 | 边界 | 曲线 ×37 后 cutoff 不变 |
| | `test_elbow_selection_rejects_straight_line` | F2 | 异常 | 直线 → 空选择 + `no_significant_elbow` |
| | `test_neuron_columns_use_elbow_and_keep_original_indices` | F2 | 功能 | 打乱后选列 ⊆ topk，`selected_positive_share > 0.8` |
| | `test_neuron_columns_fixed_top_compatibility` | F2 | 功能 | `method="top"` 兼容路径返回 `[1,3]` |
| | `test_neuron_columns_reject_curve_without_elbow` | F2 | 异常 | 无拐点曲线 → `ValueError("no significant positive elbow")` |
| | `test_v2_neuron_columns_align_and_bound_cutoff` | F2 | 边界 | 列数 ∈ [64,128]、16 对齐、`log1p` 变换、`min_segment=8` |
| | `test_final_residual_contract_is_pre_norm_v1` | F2 | 功能 | 源码含 `register_forward_pre_hook`、不含 `register_forward_hook`；schema 常量 |
| | `test_summary_and_a2_schema_conversion` | F4 | 功能 | 合成 worker 报告经 `summarize` → `build_a2_stats` 后数值与形状正确 |
| `test_final_resid.py` | `test_owner_terminal_mean` | F2 | 功能 + 异常 | 单 owner 均值正确；count 不匹配 → `ValueError`；两个 owner → `ValueError` |
| | `test_rescore_uses_final_direction_and_tracks_flip` | F2 | 功能 + 边界 | 层 39 使用 final 方向（cos > 0.99）；受控翻转后 `sign_flipped` 记录正确 |

### 2.3 执行命令与结果（2026-12-15 本机实跑）

```bash
cd vllm-ascend-overthinking
python3 -m pytest -q tests/local_p50c      # 21 passed in 3.22s
python3 -m pytest -q tests/remote_a2       # 14 passed in 4.60s
python3 tests/local_p50c/test_a2_edit.py   # ALL PASSED（门禁剔除 0/4 目标 → 1 个目标 8 列；edit 后 q 0.491 → 0.142）
```

| 统计项 | 数值 |
|---|---|
| pytest 用例总数 | **35**（local_p50c 21 + remote_a2 14） |
| 脚本式自测 | 1 个文件、5 段断言 |
| 通过率 | 35 / 35，脚本 ALL PASSED |
| 功能类 | 26 个用例 |
| 异常类 | 7 个用例（`ValueError` / `Conflict` / 空选择 / 输出隔离） |
| 边界类 | 11 个用例（取整临界、末尾映射、阈值两侧、尺度不变、区间对齐） |
| 场景完整性 | F1/F2/F3 三特性均覆盖功能 / 异常 / 边界；F4 缺异常类 |
| 运行耗时 | 两组合计约 8 秒（纯 CPU） |

> 计数口径：按第 2.1、2.2 节各用例"类型"列统计，一个用例可同时计入多类；`test_a2_edit.py` 的 5 段脚本断言不拆分计入。

---

## 3 DT 代码质量

### 3.1 可读性与可维护性

- **命名**：全部用例 `test_<被测行为>_<预期>` 风格（如 `test_elbow_selection_rejects_straight_line`），读名即知验证点；被测模块以 `importlib` 显式加载，不依赖包安装路径。
- **独立**：需要落盘的用例各自使用 `TemporaryDirectory` 与假 checkpoint，用例间无共享状态；需要随机数据的用例固定 `torch.manual_seed` 保证可重复（纯函数级用例用常量输入，不依赖种子）。
- **断言带信息**：异常路径用 `unittest.assertRaises`（`test_gpqa_eval.py`）或 `try/except/else: raise AssertionError("expected …")`（`test_final_resid.py`、`test_ascend_a2.py`），失败时能直接看出期望的错误类型。
- **自带运行器**：每个文件末尾有 `__main__` 逐个执行并打印 `[PASS]/[FAIL]`，不装 pytest 也能跑。
- **与源码解耦的契约测试**：`test_final_residual_contract_is_pre_norm_v1` 用 `inspect.getsource` 锁定"必须用 pre-hook、不能用 post-hook"，防止有人把 Norm 前方向改回 Norm 后而不改测试。

### 3.2 覆盖率（按代码对象 `co_lines` 统计可执行行）

本机未安装 `coverage` / `pytest-cov`，以下用 `sys.settrace` + `co_lines()` 等价统计，口径为行覆盖。

**有直接对应测试文件的 6 个模块**

| 模块 | 可执行行 | 已执行 | 行覆盖 | 对应测试 |
|---|---:|---:|---:|---|
| `local_p50c/a2_edit.py` | 435 | 396 | **91%** | `test_a2_edit.py` |
| `remote_a2/rescore_final_resid.py` | 187 | 167 | **89%** | `test_final_resid.py` |
| `remote_a2/elbow_selection.py` | 149 | 130 | **87%** | `test_ascend_a2.py` |
| `local_p50c/validate_edit_gpqa.py` | 291 | 214 | **74%** | `test_gpqa_eval.py` |
| `local_p50c/p50c_apply.py` | 682 | 373 | 55% | `test_formats.py` |
| `remote_a2/ascend_a2_score.py` | 260 | 134 | 52% | `test_ascend_a2.py` |
| **合计** | **2004** | **1414** | **71%** | |

**全部被测算法模块（含仅间接覆盖的）**

| 模块 | 可执行行 | 已执行 | 行覆盖 | 说明 |
|---|---:|---:|---:|---|
| `local_p50c/build_window_anchors.py` | 253 | 82 | 32% | `test_window_experiment.py` |
| `remote_a2/select_final12_neurons.py` | 204 | 64 | 31% | 经 `test_final_resid` 间接 |
| `local_p50c/search_hparams_offline.py` | 540 | 77 | 14% | 仅 `closed_form_q` / `pareto_front` 被测 |
| `local_p50c/run_gpqa_eval.py` | 710 | 262 | 37% | `test_gpqa_eval.py`，编排分支未覆盖 |
| `local_p50c/validate_edit_aime.py` | 500 | 44 | 9% | 无直接测试 |
| **纯算法 / 格式 / 统计模块合计** | **3001** | **1637** | **55%** | 剔除 NPU worker 与服务脚本 |

未计入上表的 `ascend_probe_worker.py`、`ascend_measure.py`、`ascend_final_resid_worker.py`、`measure_final_resid.py` 等（覆盖 8%–28%）是 vLLM worker 扩展与采集驱动，依赖 NPU 与 vLLM-Ascend 内部类型，属于 T2/T3 层，不在 CPU DT 范围。

### 3.3 对照考核口径

- **"交付 1 个特性 DT 用例达到吃水线 70%；交付 3 个特性 DT 用例 100%"**：F1、F2、F3 各有独立测试文件且三类场景齐全（F4 亦有），满足 3 个特性。
- **"功能、异常、边界每缺失一类扣 10%"**：送评的 F1/F2/F3 三特性三类均覆盖，无扣分项；F4 缺异常类，不单独送评。
- 建议自评档位：**良好**（理由：3 个特性达标、三类齐全、核心模块 87%–91%；但 `validate_edit_aime.py` 无直接测试、`test_a2_edit.py` 未被 pytest 收集，尚未到"优秀"）。**最终档位以 Committer 组内评审为准。**

---

## 4 NPU 侧内嵌校验（T2–T4，不计入 DT 用例数）

采集脚本本身是一组断言，任一失败即整条序列作废、不产出带病统计：

| 类别 | 校验 | 位置 |
|---|---|---|
| 环境 | vLLM / vLLM-Ascend 版本前缀；launch 环境变量原样注入 | `load_inputs` / `main` |
| 输入 | 4 对、prefix 唯一、字符比 ≥ 1.3、长度 +1 ≤ `max_model_len`、smoke 对 > 4096 token | `load_inputs` |
| 装配 | 层类型为 `DeepseekV41DecoderLayer`；GMM2 输入为 `(rows, intermediate)` 的 E4M3、尺度布局 `(rows, blocks/2, 2)` 的 E8M0 | `Capture.install` / `grouped_rows` |
| 批次 | `num_reqs==1`、请求 id 正则匹配、无 draft token、positions/input_ids 与本地切片逐一相等 | `observe_batch` |
| 路由 | AllGather / AllToAll / MC2 三种分派的标签排列与真实分派元数据相等 | `map_*` |
| 完整性 | 恰 1 个 owner；chunks 连续、无重放、单块 ≤ 4096；每层每窗口观测 fanout == Σ|routes| 且 > 0 | `summarize` |
| 只读性 | smoke：带 hook 与不带 hook 的贪心 token 相同 | `run()` |
| 数值 | 所有累加行有限 | `add_rows` |

在线验收门禁（T4）由 `validate_edit_aime.compare` 输出 `gates`：`all_baseline_correct`、`all_candidate_correct`、`no_new_cycle`、`no_new_length_finish`、`at_least_8_of_12_shorter`、`median_length_signal`、`probe_and_heldout_not_longer`，`passed` 为全部合取。

---

## 5 测试设计到用例的追溯

| 设计风险（来自 `DESIGN.md` §1.2 目标） | 对应 DT 用例 |
|---|---|
| 正确性：编辑只命中冻结清单选中的列，其余字节不动 | `test_edit_math`、`test_w4a4_end_to_end`、`test_native_end_to_end`、`test_a2_edit.py` ④⑤ |
| 正确性：MXFP4/FP8 约定与 1017 原生权重逐位一致 | `test_fp4_nibble_order`、`test_fp4_scale_convention`、`test_fp4_roundtrip`、`test_fp8_roundtrip`、`test_mxfp4_decode_low_nibble_first_and_e8m0_scale` |
| 可复现：选择规则确定且对尺度不敏感 | `test_elbow_selection_is_scale_invariant`、`test_elbow_selection_rejects_straight_line`、`test_v2_neuron_columns_align_and_bound_cutoff` |
| 可复现：末层方向定义不被误改 | `test_final_residual_contract_is_pre_norm_v1`、`test_rescore_uses_final_direction_and_tracks_flip` |
| 评测可信：身份变化 / 篡改 / 配对不齐时拒绝出结果 | `test_service_identity_change_quarantines_output`、`test_http_retry_checkpoint_and_resume`、`test_report_requires_full_pairs_and_writes_three_artifacts` |
| 可中断可恢复：断点续跑不污染数据 | `test_http_retry_checkpoint_and_resume`、`test_worker_runs_both_arms_then_restores` |

---

## 6 组内评审记录（待填）

本文档与 `tests/` 代码**尚未提交 Committer 组内评审**。下表按考核要求预留，评审完成后填写；档位规则为：优秀（20%）100%、良好（40%）85%、合格（30%）60%、待改进（10%）30%；功能、异常、边界每缺失一类下调一档。

| 项 | 内容 |
|---|---|
| 评审对象 | `docs/DT_TESTING.md` V1.0、`docs/DESIGN.md` §5、`tests/local_p50c/`、`tests/remote_a2/` |
| 评审人（Committer） | （待填） |
| 评审日期 | （待填） |
| 评审方式 | （组会 / 异步 / 其它） |
| 场景分析充分性 | 功能 ☐　异常 ☐　边界 ☐　（缺失类别：无 / 待填） |
| 评审档位 | 优秀 ☐　良好 ☐　合格 ☐　待改进 ☐ |
| 评语 | （待填） |
| 遗留行动项 | （待填） |

**评审前建议先处理的两个已知问题**（见第 7 章）：`test_a2_edit.py` 重构为 pytest 可收集的用例；补 `validate_edit_aime.compare` 的门禁单测。

---

## 7 覆盖缺口与改进计划

| 缺口 | 风险 | 建议 | 优先级 |
|---|---|---|---|
| F4（多窗口锚点）无异常用例：`validate_spans` 的越界 / 非法类型分支未被测试 | 该特性三类场景缺一类 | 补一个 `assertRaises(ValueError)` 用例覆盖非法 span |
| `test_a2_edit.py` 是 `main()` 脚本，pytest 不收集 | CI 漏跑，考核清点时少算 1 个文件 | 重构为 5 个 `test_` 函数（门禁 / sweep 单调 / edit 落地 / 字节保持 / 尺度保持） | 高 |
| `validate_edit_aime.py`（615 行，9%）无直接测试，含 T4 的 `gates` 合取逻辑 | 验收门禁被误改不可见 | 用两组合成 collection 驱动 `compare`，逐项验证 7 个门禁 | 高 |
| `mxfp4_encode` 的字节保持分支（命中块尺度取 `max`）只在端到端里间接覆盖 | 尺度漂移回归不可见 | 增加"原尺度更大时保留原尺度字节"的直接断言 | 中 |
| `Capture.map_allgather / map_alltoall / map_mc2` 与 `grouped_rows` 无 CPU 单测 | 路由恢复逻辑改动只能靠 NPU smoke 发现 | 用假 dispatcher/output 对象 + 固定张量做函数级测试 | 中 |
| `ascend_final_resid_worker` 的 `norm_pre` 切片无单测 | 分块边界上 terminal 窗口漏采 | 合成 hidden/batch 张量验证 `lo/stop` 切片 | 中 |
| `search_hparams_offline.py` 仅 14%（网格枚举与稳定性统计未测） | 离线搜索结果回归不可见 | 对 `stability_by_window`（Jaccard）补一个合成输入用例 | 低 |
| `launch_from_json.py` 无测试 | argv 校验回归 | 约 10 行单测（mock `execvpe`） | 低 |
| 无覆盖率工具链 | 覆盖数字每次需手写统计 | `requirements.txt` 增 `pytest-cov`，README 给出 `pytest --cov=src` 命令 | 低 |

---

## 附：其它工作线的 DT 现状（不在本文档举证范围）

| 工作线 | 现状 | 说明 |
|---|---|---|
| `oscar_a4c4_glm53flash`（GLM-5.3-Flash indexer OSCAR / A4C4） | 无 pytest DT 用例；只有 `verify_scores.py`（评测成绩真实性校验）与拟合时的正交校验（`raise ValueError`） | 若需纳入 DT 考核，需为 `oscar_indexer_rotation.py`（协方差拟合、四种组合、正交校验）与 `indexer_kpool.py` 的旋转入口补 CPU 单测 |
| `w4a4_pipeline`（W4A4 量化评测流水线） | 自检脚本非 DT 用例：`13_verify_quant_v4.py`（V0–V8 产物校验）、`native_scoring_selftest.py`（评分环境自检）、`test_wo_a_patch_npu.py`（需 NPU） | 已在 `logs/STATE_*.md` 留有通过记录，但形态是运行时校验而非测试用例 |
