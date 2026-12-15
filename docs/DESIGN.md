# DeepSeek V4.1 Overthinking 抑制工具链（p50c）设计文档

| 项目 | 内容 |
|---|---|
| 文档版本 | V1.0 |
| 文档日期 | 2026-12-15 |
| 对应代码 | `vllm-ascend-overthinking` `main`（文档随提交更新） |
| 适用范围 | `src/local_p50c/`、`src/remote_a2/`、`tests/`、`experiments/` |
| 读者 | 算法/系统工程师、测试工程师、NPU 平台运维、评审人 |
| 上游文档 | `README.md`、`docs/EXPERIMENT_INDEX.md`、`docs/overthinking-p50c-technical-report/`、`src/local_p50c/probe_design.md`、`docs/PROVENANCE.md` |

本文档按"功能场景 → 接口 → 流程图 → 测试设计 → DFX"五部分组织，所有数字与函数名均取自仓库当前代码与冻结产物，可逐项核对。

---

## 0 术语表

| 术语 | 含义 |
|---|---|
| **Overthinking** | 模型在已得到正确答案后仍重新开题、反复验算或重启解释，严重时输出触顶（历史极端样本 393,216 token） |
| **p50c** | 本文所述闭式权重编辑算法的代号（源自上游 `wangrong97/vllm-ascend` `tools/overthinking`） |
| **valid / repeat** | 同一 prompt、同一权重、同一采样参数、仅 seed 不同的两条续写：valid = 最短且正常收尾，repeat = 最长且语义冗余 |
| **严格配对** | valid/repeat 只允许 seed 不同，禁止跨权重、跨平台、跨参数拼接 |
| **teacher-forced 回放** | 把冻结的探针文本整条喂入模型做一次确定性 prefill（`temperature=0, max_tokens=1`），只读激活，不采样 |
| **terminal-36 / seg** | 两种统计窗口：序列最后 36 个 token（残差方向用）；prompt 之后的完整生成段（专家 W2 输入均值用） |
| **final-resid v1** | 层 0–38 的方向取 `normalize(pairedΔ(ffn_in[ℓ+1]))`，层 39 取 `normalize(pairedΔ(PreFinalRMSNorm residual))` 的方向定义（当前已验证主线） |
| **postnorm v2** | 层 39 方向改取 final RMSNorm **之后**输出的对照定义（评测未完成，不作为结论） |
| **q / s_j** | 专家分数 `q = uᵀW2·Δa`；列贡献 `s_j = Δa_j·(uᵀW2)_j`，且 `q = Σ_j s_j` |
| **MXFP4** | 路由专家 `w2` 的部署格式：I8 每字节两个 E2M1（低 nibble 为 K 方向偶数下标），E8M0 尺度每 32 个输入元素一个 |
| **字节保持编辑** | 只重写命中编辑列的量化块；未命中块的 packed/scale 逐字节沿用原值 |
| **A/B 配对评测** | 原权重与编辑权重对完全相同的 `question_id × seed` 请求逐条对比 |
| **arm** | 评测中的一组权重（`w4a8` = 未编辑基线，`alpha5` = 编辑后） |
| **DFX** | Design for X：可靠性、可测试性、可维护性、安全性、性能、可审计性等非功能属性设计 |

---

## 1 概述

### 1.1 背景与问题

目标模型是 40 层 DeepSeek V4.1 Flash MoE（每层 384 个路由专家 + 1 个共享专家，每 token 选 Top-6 路由专家，隐藏维 5,120，专家中间维 2,304），部署形态为 W4A8 量化 checkpoint `DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119`，在 Ascend 上以 vLLM（DP=16、EP、TP=1）起服。

量化后模型出现 overthinking：输出无意义变长、长尾触顶。本项目要在**不训练、不反传、不改模型结构**的前提下，用一次确定性测量 + 闭式线性代数，直接编辑少量路由专家的 `w2` 权重来抑制 overthinking，并用严格配对的在线 A/B 评测验证收益与回归。

### 1.2 设计目标与非目标

**目标**

1. **正确性优先**：编辑只命中被冻结清单选中的专家 `w2` 列，其余字节不动；每一步产物可哈希追溯。
2. **测量真实**：激活来自部署量化权重在真实 vLLM-Ascend 运行时的内部状态，而非稠密 BF16 近似。
3. **可复现**：探针冻结、权重哈希、服务身份、请求哈希全部记录；相同输入重新运行结果确定。
4. **可中断、可恢复**：NPU 资源被抢占、容器重启、服务替换后能从断点续跑且不污染数据。
5. **评测可信**：逐题逐 seed 严格配对，服务身份变化时隔离输出而不是混入结果。

**非目标**

- 不做 W2A8 / VQ2 / v3 等极低比特导出路径（`remote_a2/p50c_apply.py` 仅保留上游参考实现）。
- 不做通用推理加速；不改变服务栈、图模式或投机解码配置。
- 不承诺"所有题统一变短"——实测结论是"压缩既有极长思考"（见 §2.10 实测）。
- 当前结果**不足以支持直接部署**（README 明示）。

### 1.3 系统上下文

```mermaid
flowchart LR
    subgraph Ext["外部依赖"]
        CKPT[("HF checkpoint 目录<br/>MXFP4/FP8 safetensors")]
        VLLM["vLLM + vLLM-Ascend 运行时<br/>(pin: vllm 5df63a7 / vllm-ascend bee8210bf)"]
        NPU["16 × Ascend NPU<br/>DP=16 / EP / TP=1"]
        SVC["vllm serve (端口 9000)<br/>served-model-name=dsv"]
        DATA["数据集<br/>AIME25/26 · GPQA Diamond"]
    end
    subgraph Tool["p50c 工具链（本仓库）"]
        P["探针构造"]
        M["激活采集 (worker 扩展)"]
        S["打分 / 拐点选择 / 选列"]
        E["α 扫描 / 字节保持编辑"]
        V["配对 A/B 评测 / 监督"]
    end
    DATA --> P
    P -->|probes.json| M
    CKPT --> VLLM
    VLLM --> NPU
    M -->|collective_rpc + hook| VLLM
    M -->|probe_stats.pt / final_resid.pt| S
    CKPT --> S
    S -->|score / neurons json| E
    CKPT --> E
    E -->|edit_integrity.json + 新权重目录| SVC
    SVC -->|OpenAI 兼容 API| V
    V -->|collections / report.json| RPT[("实验产物 experiments/")]
```

### 1.4 总体架构

工具链按数据流分为六层，仓库内有两条并存的实现路线：

| 层 | 职责 | `src/local_p50c/`（本地严格配对路线） | `src/remote_a2/`（上游 A2 口径 Ascend 适配路线） |
|---|---|---|---|
| L1 探针构造 | 同 prompt 多次采样 → valid/repeat 配对 | `build_aime25_probe_candidates.py`（4 seeds 候选池，人工审核后冻结） | `build_probes_aime.py`（自动判据：最长 ≥ 最短 × 1.3） |
| L2 采集 | teacher-forced 回放，hook 读残差与专家 W2 输入 | `ascend_measure.py` + `ascend_probe_worker.py`（多窗口 terminal/event/matched_position，schema v2） | `ascend_a2_measure.py` + `ascend_probe_worker.py`（terminal-36 + seg，schema `ascend-a2-expert-seg-v1`）；`measure_final_resid.py` + `ascend_final_resid_worker.py`（末层 pre-norm 残差）；`quant_measure.py`（逐层反量化 BF16 前向，W2A8 参考） |
| L3 打分/选择 | 方向 u、专家 q、拐点选目标、列选择 | `p50c_apply.py::phase_score`（固定 top） | `ascend_a2_score.py`、`rescore_final_resid.py`、`elbow_selection.py`、`select_final12_neurons.py` |
| L4 编辑 | α 离线扫描、字节保持写回 | `p50c_apply.py::phase_edit`、`a2_edit.py`（旧 ffn_out 方向）、`a2_edit_finalresid.py`（**已验证主线**）、`a2_edit_postnorm.py`（对照）、`search_hparams_offline.py`（多窗口离线搜索） | `p50c_apply.py::phase_edit`（上游 VQ2 直写参考） |
| L5 部署 | 用编辑权重重启服务 | `launch_from_json.py` | — |
| L6 验证 | 配对 A/B、监督、报告 | `validate_edit_aime.py`、`validate_edit_gpqa.py`、`run_gpqa_eval.py`、`run_gpqa_64x3.py`、`run_aime26_quick.py`、`summarize_three.py`、`plot_*.py` | — |

两条路线的边界约束（README"关键约束"）：Norm 前复现用 `a2_edit_finalresid.py`，Norm 后扫描用 `a2_edit_postnorm.py`；**两条路径的末层方向、专家排名和列清单不得混用**。`ascend_probe_worker.py`、`build_window_anchors.py`、`probe_design.md` 在两目录下逐字节相同（已 diff 核实）。

---

## 2 功能场景分析与说明

### 2.1 场景总览

| 编号 | 场景 | 主要入口 | 产物 | 需要 NPU |
|---|---|---|---|---|
| SC-01 | 探针候选采样与配对 | `build_aime25_probe_candidates.py` / `build_probes_aime.py` | `probes.json` | 是（采样走服务） |
| SC-02 | 采集用服务启动 | `launch_from_json.py` | 运行中的 vLLM 引擎 | 是 |
| SC-03 | 残差与专家 W2 输入采集 | `ascend_a2_measure.py --run` | `probe_stats.pt`、`manifest.json`、`capture-evidence.json` | 是 |
| SC-04 | 末层 final residual 采集 | `measure_final_resid.py` | `final_resid.pt` | 是 |
| SC-05 | 专家打分与拐点选择 | `ascend_a2_score.py`、`rescore_final_resid.py`、`select_a2_targets.py` | `score.json` / `score-elbow.json` / `rescored-final-resid.json` | 否（CPU） |
| SC-06 | 神经元列选择 | `select_final12_neurons.py` | `neuron-selection-*.json` | 否 |
| SC-07 | 离线 α 扫描 | `a2_edit_finalresid.py sweep`、`search_hparams_offline.py` | `sweep.json` | 否 |
| SC-08 | 字节保持权重编辑 | `a2_edit_finalresid.py edit` | 新权重目录 + `edit_integrity.json` | 否 |
| SC-09 | 部署编辑权重 | `launch_from_json.py --model` | 运行中的编辑服务 | 是 |
| SC-10 | 配对 A/B 评测 | `validate_edit_aime.py`、`validate_edit_gpqa.py`、`run_gpqa_64x3.py`、`run_aime26_quick.py` | `collections/*.json`、`report.json`、`paired.csv` | 是 |
| SC-11 | 长时评测监督与自动恢复 | `run_gpqa_eval.py supervise` | `status.json`、`watchdog.log` | 是 |
| SC-12 | 报告与图表 | `summarize_three.py`、`plot_*_token_comparison.py`、`build_quick_report.py`、`compact_alpha5_stats.py` | `REPORT.md`、SVG/PNG/CSV | 否 |
| SC-13 | CPU 合约测试 | `pytest tests/local_p50c` / `pytest tests/remote_a2` | 测试报告 | 否 |

### 2.2 SC-01 探针候选采样与配对

**目的**：制造"同题、同权重、同采样参数、仅 seed 不同"的 valid/repeat 对照，隔离出"停得下来 vs 停不下来"的残差差异。

**触发**：人工启动，前置条件是基线服务已在 `:9000` 运行且 `served-model-name=dsv`。

**主流程**（`build_aime25_probe_candidates.py`）：

1. 读 `aime25.jsonl`，按 `--question-ids`（默认 `1,9,11,27`）取题。
2. 每题用 `--samples`（默认 4）个 seed 采样（`seed_base + 题序 × samples + 样本序`，`temperature=1.0, top_p=1.0, max_tokens=131072, n=1`）。
3. 文本 = `reasoning + "\n" + content`（thinking 模型的 overthinking 差异主要在 reasoning）。
4. 按字符数排序，最短 → valid，最长 → repeat，给出 `suggested_pair` 与 `character_ratio`。
5. 每题写一次 `*.partial` 再原子替换，支持中断续跑。
6. 输出候选池后打印"manual correctness and semantic-repeat review is required before freezing probes"——**冻结前必须人工审核**。

**另一实现**（`remote_a2/build_probes_aime.py`）：同请求 `n=4`，判据 `LENGTH_RATIO_THRESHOLD = 1.3`（最长 ≥ 最短 × 1.3），不满足则换备选题重采，耗尽仍记录并标注弱对。

**最终冻结结果**：4 对（题 1/9/11/27），字符比 1.81×–3.83×，文件 SHA-256 `9ac33f35…f2e40`。

**异常流**：题号不存在 → `parser.error`；采样服务不可达 → `urllib` 异常直接退出（已完成的题保留在 `.partial`）。

### 2.3 SC-02 采集用服务启动

`launch_from_json.py` 读取冻结的 `launch.json`（含 `argv`、`env`、`cwd`），可用 `--model` 替换模型路径（校验 `argv[1] == "serve"`），`os.chdir(cwd)` 后 `os.execvpe` **替换自身进程**——不留 Python 包装层，信号直接送达 vLLM。

冻结的启动参数（`experiments/06-aime26-alpha5/launch.json`）：

```
vllm serve <model> --host 127.0.0.1 --port 9000 --served-model-name dsv
  --data-parallel-size 16 --data-parallel-size-local 16 --tensor-parallel-size 1
  --enable-expert-parallel --max-model-len 135000 --max-num-batched-tokens 4096
  --max-num-seqs 8 --gpu-memory-utilization 0.90 --block-size 128
  --quantization deepseek_v4_fp8 --engram-config {"cpu_offload":true,"dp_shared_memory":true}
  --tokenizer-mode deepseek_v41 --enable-prefix-caching
  --additional-config {"multistream_overlap_shared_expert":true,"combine_quant_mode":4}
  --speculative-config {"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}
  --compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY", ...}
```

环境要点：`ASCEND_RT_VISIBLE_DEVICES=0..15`、`VLLM_USE_V2_MODEL_RUNNER=1`、`VLLM_ENGINE_READY_TIMEOUT_S=2400`、`NO_PROXY` 覆盖服务 IP。

### 2.4 SC-03 残差与专家 W2 输入采集（teacher-forced 回放）

**目的**：在真实 Ascend 量化运行时上，把 8 条冻结序列各回放一次，得到每层边界残差的 terminal-36 均值和每个路由专家在完整生成段上的 W2 输入均值。

**参与者**：驱动进程 `ascend_a2_measure.py`（asyncio）↔ `AsyncLLM` 引擎 ↔ 16 个 DP worker 进程（各自挂 `AscendProbeWorker` 扩展）。

**主流程**：

1. `load_inputs`：校验 4 对探针且 prefix 唯一；`apply_chat_template` 得 prefix token，回答部分单独 `encode`；定义 `spans = {terminal: [N−36, N), seg: [N_prefix, N)}`；校验长度 ≤ `max_model_len`；**校验 vLLM / vLLM-Ascend 版本前缀**（`5df63a7` / `bee8210bf`）；生成 `manifest.json`（含 checkpoint index/config 哈希、每个 shard 的 size+mtime_ns、launch 哈希、探针哈希）。
2. 门禁：正式采集必须提供 `--verified-smoke-work`（已完成单对 smoke 且 `greedy_output_token_matches_baseline=True`、有 W2 命中），否则 `parser.error`。
3. 对每条序列：`collective_rpc("ascend_probe_begin", (stage_dir, request_id, ids, spans, ffn_only=False, width, intermediate))` → 等所有 rank 写出 `ready-<rank>.pt` 且无 `errors` → `engine.generate(TokensPrompt, max_tokens=1, temperature=0, detokenize=False, data_parallel_rank=0)` → `wait_for_requests_to_drain` → `collective_rpc("ascend_probe_end")` → 等 `done-<rank>.pt`。
4. smoke 模式（`--pair-index N`）额外先做一次**不带 hook 的 baseline 回放**，要求采样出的 1 个 token 与带 hook 时完全一致——证明 hook 是只读的。
5. `summarize`：跨 rank 聚合，逐项校验（见 §5.4），把 `sum/count` 还原为均值。
6. `build_a2_stats` 输出 `probe_stats.pt`（schema `ascend-a2-expert-seg-v1`），`capture-evidence.json` 记录每序列证据与 `expert_candidates_by_minimum_pair_count`。
7. 每条序列完成即写 `sequence-NN.pt` 检查点（含 `identity = json_digest(meta)`），重跑时校验 identity 后跳过。

**Worker 侧细节**（`ascend_probe_worker.py::Capture`）：

- `install()`：patch `model_runner.prepare_inputs`（观察 batch）与 `execute_model`（finally 清状态）；给每个 `DeepseekV41DecoderLayer.mlp` 挂 pre/post hook 记 `ffn_in/ffn_out`；patch 三种 `TokenDispatcher.token_dispatch`（AllGather / All2AllV / MC2）恢复 (position, expert) 路由；patch `AscendW4A8MXFPDynamicFusedMoEMethod.apply_gmm2` 读 W2 输入。
- `observe_batch`：强制 `num_reqs == 1`、请求 id 匹配、无 draft token、positions 与 input_ids 与本地 `ids` 切片逐一相等——任何不一致直接报错而非静默。
- 分块：`enable_chunked_prefill=True, max_num_batched_tokens=4096`，长序列按 4,096 token 分块累加 `(sum, count)`，不存 token 级全量激活。
- `add_rows` 对非有限值直接 `ValueError`。
- 三种 dispatch 的路由恢复都要**与真实量化的排列元数据逐元素相等**（`indices == combine_metadata.expanded_row_idx` 等），否则报错；AllToAll/MC2 还要跨 EP rank `all_reduce` 一致化失败标志，避免部分 rank 挂起。
- `restore()` 逆序卸载 hook 与 patch（`own` 标志区分实例属性与类属性）。

**异常流**：任一 rank `errors` 非空 → 整条序列作废；180 s 内 `ready/done` 报告不齐 → `TimeoutError`；manifest 与已有 `--work` 不一致 → 拒绝复用目录。

### 2.5 SC-04 末层 final residual 采集

**目的**：修正旧口径"层 39 方向取本层 FFN 输出"的自相关问题（旧 Top18 中 16 个来自 Layer 39，改用 L39 FFN 输入后 12/16 的 q 转负）。

**主流程**（`measure_final_resid.py` + `ascend_final_resid_worker.py`）：

1. `build_sequences`：同 SC-03 构造 8 条序列，span 只有 `terminal`；读 `config.json` 的 `hidden_size`/`num_hidden_layers`。
2. 引擎参数与 SC-03 相同，`worker_extension_cls="ascend_final_resid_worker.AscendFinalResidWorker"`。
3. Worker 只在 `model.model.norm`（final RMSNorm）上挂 **`register_forward_pre_hook`**——`args[0]` 即进入 RMSNorm 的残差，而不是归一化后的输出；`capture_position="before_final_rmsnorm"`。不触碰 MoE dispatch 与任何 W2 路径。
4. `owner_terminal_mean`：要求恰有 1 个 rank 拥有 chunks、chunks 连续且覆盖全序列、`count == 36`、形状 `(width,)`、有限。
5. 输出 `final_resid.pt`（schema `ascend-final-resid-v1`，含 `owner_ranks`、`manifest_sha256`）。

**对照实现** `measure_postnorm_resid.py` / `ascend_postnorm_resid_worker.py`：挂 forward hook 取 RMSNorm **之后**输出，schema `ascend-final-resid-v2`，`capture_position="after_final_rmsnorm"`。`a2_edit_postnorm.py` 在 `residual_deltas` 中**同时校验 schema、capture_position、normalization 三个字段**，防止 v1/v2 输入误用。

**契约测试**：`test_final_residual_contract_is_pre_norm_v1` 用 `inspect.getsource` 断言 `install()` 源码含 `register_forward_pre_hook` 且不含 `register_forward_hook`。

### 2.6 SC-05 专家打分与拐点选择

**输入**：`probe_stats.pt`、`final_resid.pt`、checkpoint。

**打分**（`rescore_final_resid.py::main`，纯 CPU）：

- `delta_in = paired_diff(ffn_in)`、`delta_final = paired_diff(final_resid)`，其中 `paired_diff(x) = (x[1::2] − x[0::2]).mean(0)`（奇数位 = repeat，偶数位 = valid）。
- 每层方向 `direction(layer)`：`layer == n_layers−1` 用 `delta_final`，否则 `delta_in[layer+1]`；norm 为 0 或非有限 → `ValueError`。
- 对每层每个有激活的专家：`Δa = paired_diff_loose(seg rows)`；`coverage = {valid_sequences, repeat_sequences, complete_pairs}`。
- `QuantizedW2.score_layer`：按 shard 打开一次，逐专家 `mxfp4_decode` → `q = (u @ W2) @ Δa`，非有限 → 报错；每 32 个专家打印进度。
- 共评分 13,549 个专家。

**拐点选择**（`elbow_selection.py::select_elbow_cutoff`）：

1. 只取 q > 0 且有限的降序前缀；非降序 → `ValueError`。
2. 在窗口 `(128, 256, 512, 1024)` 上各做一次两段线性拟合（`_piecewise_elbow`，`min_segment=5`），要求两段拟合的 SSE 比单直线至少改善 50%（`min_improvement=0.5`）。
3. 取强拟合断点的 `median_low` 作为 cutoff；无强拟合 → 返回 `None` 并给出 `reason`。
4. `select_elbow_targets` 返回 `positive[:cutoff]`，输出 `score-elbow.json`（`selection` + `top_ranked[:64]` + `elbow` 诊断）。

**结果**：旧口径 Top18 → final-resid v2 的 12 个专家（新名单是旧名单的严格子集，`complete_pairs=0` 的弱证据目标自然退出）。8 个覆盖 4/4 对、3 个 3/4、1 个 2/4。

**可选对照**：`--baseline` 传入旧 `score-elbow.json` 时输出 `baseline_comparison`（overlap、层分布、`sign_flipped` 计数、逐目标跟踪）。

### 2.7 SC-06 神经元列选择

**目的**：不再固定取 64 列，而是按贡献曲线形态自适应选 64–128 列（按 16 对齐）。

**主流程**（`select_final12_neurons.py::select_columns`，纯 CPU）：

1. `scores = Δa * (direction @ W2)`（2,304 维）；降序取正值部分做 `log1p` 变换。
2. 稳定拐点：对 `log1p` 值在窗口 `(96,128,160,192,256)` 上做 `select_elbow_cutoff(min_segment=8)`，无稳定拐点 → `RuntimeError`。
3. 稳定性门禁：各窗口断点 `spread > 16` 视为不稳定 → 取上界 128；否则 `cutoff = ceil(2 × stable / 16) × 16`，再夹到 `[64, 128]`。
4. 同时计算原始曲线的 raw elbow 与累计贡献 knee（`select_cumulative_knee`，`min_distance=0.05`）作为诊断字段。
5. 输出 `final-resid-neuron-selection-v2` JSON（每目标 `selected_columns`、`selected_positive_share`、全部诊断）与可选 CSV。

**结果**：12 个专家合计 1,072 列（L37/E290 128、L38/E383 80、L39/E103 96，其余 64 或 128）。

**历史版本**（`remote_a2/p50c_apply.py::select_neuron_columns`）："raw elbow 门禁 + cumulative knee 取 max"，对应 `figures/neuron-selection/final12/`。

### 2.8 SC-07 离线 α 扫描

**目的**：不落地 checkpoint，对 α 网格做量化仿真，给出拐点推荐与诊断量。

**主流程**（`a2_edit_finalresid.py::cmd_sweep`）：

1. `load_inputs`：校验 schema、8 条序列、`min_pairs` 门禁（`complete_pairs < min_pairs` 的目标剔除）、每个目标必须有 neuron 诊断；生成 `identity`（四个输入文件的 SHA-256）。
2. `residual_deltas`：校验 `final_resid` schema 为 v1。
3. 对每个目标：`load_w2` 解码 → `proj = u @ w` → `s_j = da * proj` → `c_vec[cols] = proj[cols]`；记录 `q_before_quantized`、`dense_contribution`、`valid_projection_per_alpha`、`relative_unit_edit_norm`。
4. 对每个 α：`w_edit = w − α·outer(u, c_vec)` → `write_w2`（字节保持）→ `read_w2` 回读 → `q_after_quantized`；统计命中块数、尺度变化块数、量化误差 L2。
5. 汇总：`q_reduction_fraction`、`fraction_of_max_reduction`、`valid_drift_total_abs`、`reduction_over_drift`、`relative_weight_change_rms`、`changed_block_fraction`。
6. 推荐：达到最大量化降幅 90% 的最小 α；备注"线上以 A/B 实测为准"。

**另一工具** `search_hparams_offline.py`：枚举 `WIDTHS × FAMILIES × MIN_PAIRS × TOPS × COLS × ALPHAS`（24,300 组），用闭式 `closed_form_q` 与 `normalize` 投影做仿真，输出 Pareto 前沿（`pareto_front`）与窗口稳定性（`stability_by_window`，Jaccard）。技术报告指出：该离线搜索推荐的 α=0.5/1.0 在线各造成 1 个触顶——**离线预测不能替代真实生成**。

### 2.9 SC-08 字节保持权重编辑

**目的**：产出可直接起服的 HF 布局新权重目录，只重写命中 shard，并给出可审计的完整性清单。

**主流程**（`a2_edit_finalresid.py::cmd_edit`）：

1. 输出门禁：`--output` 已存在 → `SystemExit`（强制全新目录）。
2. 按 shard 分组目标；未受影响的文件全部 `os.symlink` 到原 checkpoint（index、其他 shard、sidecar）。
3. 对每个受影响 shard：`load_file` 整片 → 对每个目标：
   - `read_w2` 解码；保存 `original_weight/scale`；
   - **契约检查**：`s_j[cols]` 任一 ≤ 0 → `SystemExit("冻结列存在非正贡献,与诊断契约冲突")`；
   - `w_edit = w − α·outer(u, c_vec)`，`col_mask[cols] = True`；
   - `write_w2(tensors, base, kind, w_edit, col_mask)`；
   - **字节保持校验**（分 native / `w4a4_fp4` / `w4a4_fp8` 三支）：未命中列（或未命中 32 列块 / 32×32 块）的 weight 与 scale 与原值 `torch.equal`，否则 `SystemExit`；记录 `unchanged_units_verified`；
   - 记录 `q_before/after_quantized`、`columns_sha256`、`quantization_error_l2`。
   - `save_file` 写新 shard。
4. 写 `edit_integrity.json`（`schema_version=2`、`method="final_resid_bounded_log1p_frozen_columns_rank1"`、`identity`、`checkpoint_index_sha256`、`alpha`、`affected_shards`、每目标明细、输出 shard SHA-256）。

**量化写回规则**（`p50c_apply.py::mxfp4_encode / fp8_block_encode`）：

- 尺度：`exp = ceil(log2(amax / 6))`（FP8 为 `/448`），夹到 `[-126, 127]`；**命中块的尺度取 `max(新 amax 所需尺度, 原尺度)`**，避免整块无谓漂移。
- 码字：最近 E2M1 网格点，负零保留为 code 8；低 nibble 先行打包。
- 带 `ref_packed/ref_scale/col_mask` 时，`keep = ~col_mask 按块 any` 的块逐字节沿用原值。

**几何意义**：u 为单位向量，`α=5` 把选中列沿 u 的投影从 `p` 变为 `−4p`（`α=6` → `−5p`）——是"翻转并放大"而非"删除方向"，因此剂量过大会回归（AIME25 α=6 平均 token 反弹到 7,318.6）。

**实验 01 验证**：只重写 `model-00042-of-00048.safetensors`，变化严格限于两个专家的 `w2.weight/scale`，其余 58 个条目链接原模型。

### 2.10 SC-09/SC-10 部署编辑权重与配对 A/B 评测

**部署**：`python launch_from_json.py --launch launch.json --model <编辑目录>`，与基线完全相同的启动参数，只换模型根目录。

**评测协议**（三个脚本共用）：

- 请求：`{"model":"dsv","messages":[user 题目],"temperature":1.0,"top_p":1.0,"max_tokens":131072,"seed":s,"n":1}`，seed ∈ {7001, 7002, 7003}；AIME 加后缀 `"Please reason step by step, and put your final answer within \boxed{}."`。
- 数据冻结：`validate_edit_gpqa.py::freeze_data` 对 CSV 做字节级冻结并记 SHA-256；AIME26 manifest 记录 HF 源、镜像、parquet 哈希、与另一来源的交叉核对（`answers_match_in_order`、`exact_problem_text_matches: 28/30`）。
- 每条响应独立落盘 `question-<id>-seed-<seed>.json`，含 `identity`（题 id、seed、subset、题目 SHA-256、标准答案）、`request`、`response`（含 usage）、`metrics`（tokens、正确、循环、答案后冗余字符）。已存在即跳过——**可在服务重启后断点续跑**。
- 并发：AIME 16 workers，GPQA 64 workers。
- 配对统计：`mean_completion_token_delta` + bootstrap 95% CI（2000 次）、中位百分比差、`shorter/same/longer`、`accuracy_delta` + CI、错→对 / 对→错。
- 分组：`probe`（参与编辑的 4 题）与 `heldout`（其余）分开汇总。

**`run_gpqa_64x3.py`**：两臂（`w4a8`/`alpha5`）× 3 seeds × 198 题 = 1,188 条；`rotate()` 在两臂间切换权重（停服 → 校验空闲 → 换模型起服）；`wait_for_devices()` 等他人任务释放 NPU，**绝不终止外部任务**。

**`run_aime26_quick.py`**：`accelerated_launch()` 在采集用 launch 上叠加投机解码与图模式配置（与正式 GPQA 一致）；`verify_and_pause_gpqa()` / `wait_for_gpqa_boundary()` 与并行 GPQA 任务通过 `watchdog.pause` 协调。

**实测结果（冻结产物）**：

| 数据集 | 规模 | W4A8 正确 | α=5 正确 | 平均 token 差 | 相对 | 备注 |
|---|---|---:|---:|---:|---:|---|
| AIME 2025（含 4 道探针题） | 30×3 | 89/90 | 90/90 | −601.9 | −8.6% | P95 26,581→20,078；α 扫描的甜点 |
| AIME 2026 | 30×3 | 89/90 | 90/90 | −1,108.0 | −11.6% | 独立数学集复现，P95 34,624→24,750 |
| GPQA Diamond | 198×3 | 544/594 | 547/594 | +119.3 | +1.74% | 基线最长 5% 的 30 条 −17.5%；≥50k 的 9 条全部缩短；最大值 114,910→72,249 |
| 阶段一（top=2/64 列/α=6） | 16 探针 + 26 留出 | 26/26 | 24/26 | +1,233（留出） | +20.0% | **失败**：新增 2 条 32k 触顶，不应部署 |

### 2.11 SC-11 长时评测监督与自动恢复

**目的**：GPQA 全量一轮数小时到数十小时，期间服务可能被他人替换、崩溃、卡死；需要一个独立进程持续校验服务身份并自动恢复，而不是盲目重试。

**`run_gpqa_eval.py::supervise` 主循环**（`POLL=30 s`，`OFFLINE=120 s`，`STALL=480 s`，`RETRIES=3`）：

1. `inspect_service`：找 9000 端口上的 `vllm serve` 进程，核对 pid + checkpoint 路径 + `start_ticks`（`/proc` 启动时刻）三元身份；未被跟踪且非继承的进程 → `conflict`；`/v1/models` 与引擎指标可读 → `ready`，否则 `degraded/offline`。
2. `assert_npu_owned`：要求 NPU 上的进程属于本服务（`require_workers`）。
3. `choose_action` 状态机（见 §4.4）。
4. `recover`：`resume`（重启调度器）/ `replace`（`stop_worker` → `stop_service` 对进程组 `SIGTERM` 并等 45 s → `clear_orphans` 只清理 `VLLM::EngineCore/Worker/DPCoordinator/resource_tracker` 命令前缀的孤儿 → 重新拉起服务）。
5. `publish` 写 `status.json`；`watchdog.pause` 文件存在则一切动作暂停（供人工介入或并行任务协调）。
6. 单文件锁 `run.lock`（`fcntl.flock`）防调度器双实例。

**请求级身份保护**（`collect_one`）：发请求**前后**各校验一次 `live_identity`，不一致 → `Conflict`，已收到的响应写入 `quarantine/` 而非结果目录；prompt token 数与 tokenizer 预算不一致 → `Conflict`；网络/5xx 退避重试 3 次；已有结果文件拒绝覆盖。

### 2.12 SC-12 报告与图表

| 脚本 | 功能 |
|---|---|
| `summarize_three.py` | 汇总 AIME25/26 + GPQA 三数据集 α=5 配对结果 |
| `compact_alpha5_stats.py` | 把 `probe_stats.pt` 压缩为编辑器所需的紧凑 schema（原子写） |
| `build_quick_report.py` | 快速验证报告 |
| `plot_aime_token_comparison.py` / `plot_gpqa_token_comparison.py` | 分 seed 逐题 token 对比图（PNG/SVG），数据落 `*-token-comparison-by-seed.csv`；**不对 seed 求平均** |
| `experiments/04-*/build_alpha5_comparison_xlsx.py` | 分析工作簿 |
| `experiments/04-*/run_sweep.py` + `watch_sweep.py` + `update_progress.py` | AIME25 六组剂量扫描编排与看门狗 |

### 2.13 SC-13 CPU 合约测试

详见 §5。两组测试**必须独立 pytest 进程**，因为两条路线都有名为 `p50c_apply.py` 的顶层模块，同进程会互相覆盖。

---

## 3 接口定义说明

### 3.1 接口分层

| 层 | 形式 | 使用方 |
|---|---|---|
| CLI | `python <script>.py <subcommand> --flags` | 人工 / 编排脚本 |
| Python 函数/类 | 模块级函数、`Capture` 等类 | 脚本间复用（如 `run_sweep.py` 直接 `from validate_edit_aime import collect_one, summarize`） |
| Worker RPC | vLLM `collective_rpc(method, args)` → worker 扩展方法 | 采集驱动 ↔ 16 个 worker 进程 |
| Worker 报告文件 | `<stage>/{ready,done}-<rank:03d>.pt`（`torch.save` 原子写） | worker → 驱动进程（绕过 RPC 返回大数据） |
| 数据产物 | JSON / `.pt` / safetensors / CSV，均带 schema 与哈希 | 全链路 |
| 外部服务 | OpenAI 兼容 `POST /v1/chat/completions`、`GET /v1/models`、引擎 `/metrics` | 评测脚本 |
| 运行时钩子 | `register_forward_pre_hook/forward_hook`、`MethodType` patch | worker 扩展 → vLLM-Ascend 内部对象 |

### 3.2 CLI 命令接口

| 命令 | 必选参数 | 关键可选参数 | 输出 |
|---|---|---|---|
| `build_aime25_probe_candidates.py` | `--output` | `--dataset`(默认 `data/aime25/aime25.jsonl`) `--question-ids`(1,9,11,27) `--base-url` `--model`(dsv) `--samples`(4) `--seed-base`(5000) `--max-tokens`(131072) | 候选池 JSON（`aime25-probe-candidates-v1`） |
| `build_probes_aime.py` | `--aime-arrow --out` | `--port`(9000) `--pairs`(4) `--samples`(4) | `probes.json` + `.partial` 断点 |
| `launch_from_json.py` | `--launch` | `--model`（替换 argv[2]） | exec 为 vllm serve |
| `ascend_a2_measure.py` | `--launch --probes` | `--run`（必须带 `--work`）`--pair-index`(smoke) `--verified-smoke-work`（正式必需）`--dp`(16) `--dp-port`(13322) `--max-model-len`(135000) | 不带 `--run` 只打印 manifest |
| `measure_final_resid.py` | `--launch --probes --work` | `--dp`(16) `--dp-port`(13323) `--max-model-len` | `final_resid.pt` |
| `measure_postnorm_resid.py` | 同上 | 同上 | `final_resid.pt`(v2) |
| `ascend_a2_score.py` | `--stats --checkpoint --output` | `--selection`(elbow\|top) `--top`(2) `--layer-limit` | `score.json` + `.partial` 逐层断点 |
| `rescore_final_resid.py` | `--stats --final-resid --checkpoint --output` | `--baseline` `--layer-limit` | `rescored-*.json` |
| `select_a2_targets.py` | `--input --output` | `--selection` `--top` | 不重打分，只重选 |
| `select_final12_neurons.py` | `--score --stats --final-resid --checkpoint --output` | `--csv` | 列清单 JSON |
| `a2_edit_finalresid.py sweep` | `--stats --score --neurons --final-resid --ckpt --output` | `--min-pairs`(3) `--alphas`("2,3,4,5,6,7") | sweep 报告 JSON + 推荐表 |
| `a2_edit_finalresid.py edit` | 同上去 `--alphas`，加 `--alpha --output` | `--min-pairs`(3) | 新权重目录 + `edit_integrity.json` |
| `a2_edit_postnorm.py` | 同上（要求 v2 输入） | 同上 | 同上（method 字段不同） |
| `p50c_apply.py measure/score/edit` | `--src --work` (+`--probes`/`--ckpt --output`) | `--tu/--ts`(36/24) `--top`(2) `--cols`(64) `--alpha`(6) `--min-pairs` `--format`(auto) `--link-mode`(symlink) `--vptq-repo` `--loader-module` | `probe_stats.pt`/`score.json`/新目录 |
| `search_hparams_offline.py` | 见 `--help` | 网格常量 `WIDTHS/FAMILIES/MIN_PAIRS/TOPS/COLS/ALPHAS` | Pareto 前沿 JSON |
| `validate_edit_aime.py collect` | `--dataset --probe-audit --output --label` | `--base-url` `--model` `--seeds`(7001,7002,7003,7004) `--subset` `--temperature/--top-p`(1.0) `--max-tokens` `--workers`(8) `--timeout`(7200) | `manifest.json` + 逐条记录 |
| `validate_edit_aime.py compare` | `--before --after --output` | — | 配对报告（含 `gates`） |
| `validate_edit_aime.py build-split / materialize` | 见 `--help` | — | 探针/留出拆分清单 |
| `run_gpqa_eval.py` | 编排参数见 `--help` | — | `status.json`、`samples/<arm>/`、报告 |
| `run_gpqa_64x3.py` / `run_aime26_quick.py` | 固定常量（RUN 目录、`URL`、`ARMS`、`SEEDS`） | — | `report.json`、`paired.csv`、`collections/` |

### 3.3 核心 Python 函数接口

```python
# ---- p50c_apply.py（local_p50c；remote_a2 版含 VQ2 路径，签名不同）----
def mxfp4_decode(codes: Tensor, scale: Tensor) -> Tensor          # I8(N,K/2)+E8M0(N,K/32) -> fp32(N,K)
def mxfp4_encode(w, ref_packed=None, ref_scale=None, col_mask=None) -> (packed, scale)
def fp8_block_decode(weight: Tensor, scale: Tensor) -> Tensor     # E4M3 + 32×32 E8M0 -> fp32
def fp8_block_encode(w, ref_weight=None, ref_scale=None, col_mask=None) -> (weight, scale)
def read_w2(tensors: dict, base: str) -> (w_fp32, kind)           # kind ∈ {native, w4a4_fp4, w4a4_fp8}
def write_w2(tensors: dict, base: str, kind: str, w, col_mask=None) -> None
def compute_edit(w, u, da_ts, cols: int, alpha: float) -> (w_new, col_idx)   # 原始 top-k 版
def target_base(layer: int, key) -> str                            # "layers.{L}.ffn.experts.{e}.w2"
def detect_format(ckpt, weight_map, targets) -> str                # auto: 按 dtype 判 native/w4a4

# ---- a2_edit_finalresid.py / a2_edit_postnorm.py ----
def paired_diff(x) -> Tensor                                      # (x[1::2] - x[0::2]).mean(0)
def paired_diff_loose(rows) -> Tensor | None                      # 缺失侧用该侧全局均值补齐
def load_inputs(stats_path, score_path, neuron_path, final_path, min_pairs) -> (stats, targets, identity)
def residual_deltas(stats, final_path) -> (n_layers, delta_in, delta_final)
def direction_u(n_layers, delta_in, delta_final, layer) -> Tensor  # 单位方向，退化则 SystemExit
def cmd_sweep(args) / cmd_edit(args)

# ---- elbow_selection.py ----
def select_elbow_cutoff(values, windows=(128,256,512,1024), min_segment=5, min_improvement=0.5) -> (int|None, dict)
def select_cumulative_knee(values, min_distance=0.05) -> (int|None, dict)

# ---- ascend_a2_score.py ----
A2_SCHEMA = "ascend-a2-expert-seg-v1"
def select_elbow_targets(scored: list[dict]) -> (selection, diagnostics)
def select_targets(scored, method: str, top: int) -> (selection, diagnostics)
class QuantizedW2:
    name(layer, expert, field) -> str
    shard_for_layer(layer, experts) -> Path                      # 跨 shard 则 ValueError
    score_layer(layer, u, activations: dict[int, Tensor]) -> list[dict]

# ---- select_final12_neurons.py ----
def select_columns(scores: Tensor) -> (columns: Tensor, diagnostics: dict)

# ---- build_window_anchors.py（两目录相同）----
def validate_spans(spans: dict[str, list[int]], sequence_tokens: int) -> dict[str, (int,int)]
def merge_spans(spans) -> list[tuple[int,int]]
def make_spans(kind, prompt_tokens, suffix_tokens, anchor_tokens, valid_suffix_tokens, widths=WIDTHS) -> dict
def char_to_token(offsets, char_offset, text_length) -> int
def locate(text, needle, occurrence) -> int

# ---- ascend_probe_worker.py ----
def grouped_rows(hidden, scale, rows, width) -> Tensor              # GMM2 E4M3 行 + E8M0 尺度解码
def output_to_input_rows(sorted_indices, size) -> Tensor            # 反转 npu_moe_token_permute 映射
class Capture:  __init__(worker, directory, request, ids, spans, ffn_only, width, intermediate)
               install() / restore() / save(phase)
class AscendProbeWorker:  ascend_probe_begin(directory, request, ids, spans, ffn_only, width, intermediate)
                         ascend_probe_end()

# ---- ascend_final_resid_worker.py ----
class FinalResidualCapture:  install() / restore() / save(phase)
class AscendFinalResidWorker:  final_resid_begin(directory, request, ids, spans, width) / final_resid_end()

# ---- ascend_a2_measure.py ----
def load_inputs(args, launch) -> (seqs, manifest)
def summarize(reports, n, dims, ffn_only, spans) -> dict          # 跨 rank 聚合 + 全部校验
def build_a2_stats(results, seqs, manifest) -> dict               # -> probe_stats.pt 内容
def paired_candidates(results, window="seg") -> dict[str, int]

# ---- measure_final_resid.py ----
def build_sequences(args, launch) -> (sequences, manifest)
def owner_terminal_mean(reports, n_tokens, width) -> (mean, owner_rank)

# ---- validate_edit_aime.py ----
def extract_answer(content) -> int | None
def tail_cycle(text, max_period=400, window=20000, slack=200, min_span=500) -> dict | None
def collect_one(args, row, seed, subset, output) -> (path, status)
def summarize(rows) -> dict ;  def bootstrap_ci(values, iterations=2000) -> [lo, hi]
def compare(args) -> report（含 gates）

# ---- validate_edit_gpqa.py ----
def fingerprint(value) -> str                                     # sort_keys + 紧凑分隔符的 sha256
def extract_answer(content) -> str | None ;  def grade(response, row) -> metrics
def freeze_data(run, aime_dir) ;  def report(run, manifest, rows, results)
```

### 3.4 Worker 扩展 RPC 接口

| 方法 | 方向 | 参数 | 返回/副作用 |
|---|---|---|---|
| `ascend_probe_begin(directory, request, ids, spans, ffn_only, width, intermediate)` | 驱动 → 全部 rank | 目录、请求 id 正则锚、token id 列表、命名 span、是否只采 FFN、隐藏维、专家中间维 | 安装 hook/patch，写 `ready-<rank>.pt`；已有活动探针 → `RuntimeError` |
| `ascend_probe_end()` | 驱动 → 全部 rank | — | 卸载 hook/patch，写 `done-<rank>.pt`（含 `stats`、`routes`、`hits`、`paths`、`schemes`、`mc2_source_ranks`、`errors`、`chunks`） |
| `final_resid_begin(directory, request, ids, spans, width)` | 驱动 → 全部 rank | 同上（无 `ffn_only/intermediate`） | 写 `ready`，`capture_position="before_final_rmsnorm"` |
| `final_resid_end()` | 驱动 → 全部 rank | — | 写 `done`，`stats[("final_resid", n_layers-1)] = (sum, count)` |

报告文件协议：`<phase>-<rank:03d>.pt`，`torch.save` 到 `<pid>.tmp` 再 `replace`（原子）；驱动 180 s 内轮询（0.2 s）等齐 `dp` 个，并校验 `rank`/`request` 一致、`ep_rank` 唯一、`errors` 为空。

### 3.5 数据产物 Schema

| 产物 | 格式 / schema | 关键字段 | 生产者 → 消费者 |
|---|---|---|---|
| `probes.json` | JSON `{pairs:[{prefix, valid, repeat}]×4}` | — | SC-01 → SC-03/04 |
| `launch.json` | JSON `{argv:[...], env:{...}, cwd}` | `argv[1]=="serve"`，`argv[2]` 为模型路径 | 人工冻结 → SC-02/03/04 |
| `manifest.json`（采集） | JSON，`schema=ascend-a2-expert-seg-v1`，`version=2` | `checkpoint_index_sha256`、`checkpoint_shards_size_and_mtime_ns`、`launch_sha256`、`probes_sha256`、`revisions`、`dimensions`、`sequences[].tokens_sha256/spans` | SC-03 → 所有下游 |
| `probe_stats.pt` | torch，`schema=ascend-a2-expert-seg-v1` | `n_i[8]`、`n_prefix`、`ffn_in[seq][layer]`、`ffn_out[seq][layer]`（各 `(5120,)`）、`w2[seq][layer][expert]["seg"]`（`(2304,)`）、`sequence_meta`、`manifest_sha256` | SC-03 → SC-05/06/07/08 |
| `capture-evidence.json` | JSON | `sequence_evidence[].{owner,chunks,dispatch,schemes,w2_hits}`、`expert_candidates_by_minimum_pair_count` | SC-03 → 审计 |
| `final_resid.pt` | torch，`schema=ascend-final-resid-v1` | `final_resid[8]`（`(5120,)`）、`owner_ranks`、`terminal_width=36`、`manifest_sha256`（v2 postnorm 产物另含 `capture_position`） | SC-04 → SC-05/06/07/08 |
| `score.json` / `score-elbow.json` | JSON | `identity`、`selection_diagnostics`、`selection[]`、`top_ranked[:64]`、`targets[]`（每项 `layer/key/name/q/m/coverage`） | SC-05 → SC-06 |
| `rescored-final-resid.json` | JSON | `identity`（4 个哈希）、`direction_rule`、`elbow`、`selection`、可选 `baseline_comparison` | SC-05 → SC-06 |
| `neuron-selection-*.json` | JSON，`schema=final-resid-neuron-selection-v2` | `experts[].{layer,expert,q,q_recomputed,direction,coverage,selection.{cutoff_rank,selected_columns,selected_positive_share,log1p_elbows,breakpoint_spread}}` | SC-06 → SC-07/08 |
| `sweep.json` | JSON | `identity`、`checkpoint_index_sha256`、`summary[].{alpha,q_reduction_fraction,fraction_of_max_reduction,valid_drift_total_abs,relative_weight_change_rms,changed_block_fraction}`、`recommendation`、`targets[]` | SC-07 → 人工选 α |
| `edit_integrity.json` | JSON，`schema_version=2` | `method`、`identity`、`checkpoint_index_sha256`、`alpha`、`min_pairs`、`affected_shards`、`targets[].{columns,columns_sha256,q_before/after_quantized,unchanged_units_verified,quantization_error_l2,kind}`、`output_affected_shard_sha256` | SC-08 → 部署审计 |
| 评测记录 `question-<id>-seed-<s>.json` | JSON | `identity`、`request`、`response`、`metrics`（`completion_tokens/correct/length_finish/cycle/post_answer_chars`） | SC-10 → compare |
| `report.json`（AIME compare） | JSON | `evaluation_identity`、`groups.{all,probe,heldout}.{before,after,paired}`、`gates`、`samples[]` | SC-10 → 结论 |
| `status.json`（监督） | JSON | `phase`、`service`（身份三元组）、`tracked_service_processes`、`error`、`runner` | SC-11 → 人工/其他任务 |

### 3.6 外部服务接口

- `POST /v1/chat/completions`：请求体 `{"model":"dsv","messages":[{"role":"user","content":...}],"temperature":1.0,"top_p":1.0,"max_tokens":131072,"seed":<int>,"n":1}`；响应须满足 `response["model"] == "dsv"` 且恰 1 个 choice；文本 = `reasoning + "\n" + content`。
- `GET /v1/models` + 引擎指标：`run_gpqa_eval.metrics()` 读取 `running/waiting` 请求数与 token 计数，用于区分"长题在跑"与"卡死"。
- 采集模式不走 HTTP，直接 `AsyncLLM.from_engine_args(...)` 在进程内起引擎，`TokensPrompt` + `SamplingParams(max_tokens=1, temperature=0, detokenize=False)`。

### 3.7 运行时钩子契约

| 钩子点 | 对象 | 类型 | 采集量 | 不变量 |
|---|---|---|---|---|
| `model_runner.prepare_inputs` | 实例 | `MethodType` patch | 观察 `num_reqs/req_ids/query_start_loc/num_computed_tokens/positions/input_ids` | 返回原 batch，不改值 |
| `model_runner.execute_model` | 实例 | patch | `finally` 清 `batch/tags/mapping` | 异常路径也清状态 |
| `DeepseekV41DecoderLayer.mlp` | 每层 | pre/post hook | `ffn_in`、`ffn_out` 按 span 切片累加 | 层类型不是 `DeepseekV41DecoderLayer` → `ValueError` |
| `TokenDispatcherWith{AllGather,All2AllV,MC2}.token_dispatch` | 类 | patch | 恢复 `(position, expert)` 映射 | 排列元数据必须与真实量化分派一致 |
| `AscendW4A8MXFPDynamicFusedMoEMethod.apply_gmm2` | 类 | patch | W2 输入行（E4M3 + E8M0） | 先读后调原函数 |
| `model.model.norm` | final RMSNorm | **pre-hook**（v1）/ forward hook（v2） | 进入/离开 RMSNorm 的残差 | 两种不可混用 |

版本 pin：`ascend_a2_measure.load_inputs` 校验 `/vllm-workspace/vllm` 与 `vllm-ascend` 的 `git rev-parse HEAD` 前缀，不匹配直接 `ValueError`。

---

## 4 功能流程图说明

### 4.1 端到端流程图

```mermaid
flowchart TD
    A0["AIME25 题目 + 基线 W4A8 服务"] --> A1["SC-01 每题 4 seeds 采样<br/>最短=valid 最长=repeat"]
    A1 --> A2{"人工审核<br/>正确性 + 语义冗余"}
    A2 -->|不通过| A1
    A2 -->|通过| A3["冻结 probes.json<br/>SHA-256 9ac33f35…"]
    A3 --> B1["SC-03a smoke: pair-index 单对<br/>带/不带 hook 采样 token 一致?"]
    B1 -->|否| BX["拒绝正式采集"]
    B1 -->|是| B2["SC-03b 正式: 8 条序列回放<br/>terminal-36 残差 + seg 专家 W2 输入"]
    B2 --> B3["summarize 校验<br/>chunk 连续 / fanout 多重集 / 有限性"]
    B3 --> B4[("probe_stats.pt<br/>ascend-a2-expert-seg-v1")]
    A3 --> C1["SC-04 final RMSNorm pre-hook<br/>8 条 terminal-36 残差"]
    C1 --> C2[("final_resid.pt<br/>ascend-final-resid-v1")]
    B4 --> D1["SC-05 paired_diff → u(40 层)<br/>q = uᵀW2Δa, 13,549 专家"]
    C2 --> D1
    D1 --> D2["多尺度拐点 (128/256/512/1024)<br/>两段线性拟合, 改善≥50%"]
    D2 --> D3["12 个目标专家"]
    D3 --> E1["SC-06 s_j = Δa_j·(uᵀW2)_j<br/>log1p 稳定拐点 + 2× 缓冲 + 16 对齐"]
    E1 --> E2["1,072 列冻结"]
    E2 --> F1["SC-07 离线 α 扫描<br/>量化仿真 q 降幅 / valid 漂移"]
    F1 --> F2{"SC-08 edit α=3/4/5/6<br/>字节保持校验 + edit_integrity.json"}
    F2 --> G1["SC-09 launch_from_json --model"]
    G1 --> G2["SC-10 配对 A/B: 同题同 seed<br/>AIME25 扫描 → AIME26/GPQA"]
    G2 --> G3{"验收门禁<br/>正确率不降 / 长尾缩短 / 无新触顶"}
    G3 -->|通过| H1["AIME25/26: α=5 达标"]
    G3 -->|回归| H2["GPQA 总体均值 +1.74% / 阶段一失败 → 不直接部署"]
    H1 --> R[("experiments/ 冻结<br/>report.json · collections · 图表")]
    H2 --> R
```

### 4.2 UML 类图

```mermaid
classDiagram
    direction LR

    class ProbeCandidateBuilder {
        +read_jsonl(path) list
        +response_text(message) str
        +sample(opener, base_url, model, prompt, seed, max_tokens) dict
        +main()
    }
    class LaunchFromJson {
        +main()
        -validate argv1 is serve
        -execvpe argv env
    }

    class AscendA2Measure {
        +A2_TU : int = 36
        +A2_SCHEMA : str
        +load_inputs(args, launch) seqs_manifest
        +reports(directory, phase, dp, request) list
        +summarize(reports, n, dims, ffn_only, spans) dict
        +paired_candidates(results, window) dict
        +build_a2_stats(results, seqs, manifest) dict
        +run(args, launch, seqs, manifest) coroutine
    }
    class MeasureFinalResid {
        +TERMINAL_WIDTH : int = 36
        +SCHEMA : str = ascend-final-resid-v1
        +build_sequences(args, launch) seqs_manifest
        +owner_terminal_mean(reports, n_tokens, width) mean_rank
        +run(args, launch, sequences, manifest) coroutine
    }
    class Capture {
        -rank, ep_rank
        -spans, selected_intervals
        -stats : sum_count_per_key
        -routes, hits, errors
        +install()
        +restore()
        +observe_batch(batch)
        +map_allgather(d, inputs, output)
        +map_alltoall(d, inputs, output)
        +map_mc2(d, inputs, output)
        +observe_w2(compute, hidden, scale)
        +save(phase)
    }
    class AscendProbeWorker {
        <<mixin>>
        +ascend_probe_begin(directory, request, ids, spans, ffn_only, width, intermediate)
        +ascend_probe_end()
    }
    class FinalResidualCapture {
        -final_norm
        -stats
        +install()  register_forward_pre_hook
        +restore()
        +norm_pre(module, args)
        +save(phase)
    }
    class AscendFinalResidWorker {
        <<mixin>>
        +final_resid_begin(directory, request, ids, spans, width)
        +final_resid_end()
    }

    class ElbowSelection {
        <<module>>
        +ELBOW_WINDOWS = 128_256_512_1024
        +select_elbow_cutoff(values, windows, min_segment, min_improvement) cutoff_diag
        +select_cumulative_knee(values, min_distance) cutoff_diag
        -_piecewise_elbow(values, min_segment) fit_or_none
    }
    class AscendA2Score {
        +A2_SCHEMA : str
        +paired_diff(x) Tensor
        +paired_diff_loose(rows) Tensor_or_None
        +select_elbow_targets(scored) list_dict
        +select_targets(scored, method, top) list_dict
        +mxfp4_decode(codes, scale) Tensor
    }
    class QuantizedW2 {
        -checkpoint, index_path, weight_map
        +name(layer, expert, field) str
        +shard_for_layer(layer, experts) Path
        +score_layer(layer, u, activations) list~dict~
    }
    class RescoreFinalResid {
        +FINAL_SCHEMA : str
        +load_final_direction(path) (delta, meta)
        +coverage_for(rows) dict
        +baseline_comparison(baseline, scored, selection) dict
        +main()
    }
    class SelectFinal12Neurons {
        +WINDOWS = 96_128_160_192_256
        +select_columns(scores) columns_diag
        +load_inputs(args)
        +write_csv(path, rows)
    }

    class P50cApply {
        +FP4_BLOCK : int = 32
        +FP4_GRID : tuple
        +mxfp4_decode(codes, scale) Tensor
        +mxfp4_encode(w, ref_packed, ref_scale, col_mask) packed_scale
        +fp8_block_decode(weight, scale) Tensor
        +fp8_block_encode(w, ref_weight, ref_scale, col_mask) weight_scale
        +read_w2(tensors, base) w_kind
        +write_w2(tensors, base, kind, w, col_mask)
        +compute_edit(w, u, da_ts, cols, alpha) w_idx
        +target_base(layer, key) str
        +detect_format(ckpt, weight_map, targets) str
    }
    class A2EditFinalResid {
        +A2_SCHEMA : str
        +load_inputs(stats, score, neurons, final, min_pairs) stats_targets_identity
        +residual_deltas(stats, final_path) n_layers_deltas
        +direction_u(n_layers, delta_in, delta_final, layer) Tensor
        +cmd_sweep(args)
        +cmd_edit(args)
    }
    class BuildWindowAnchors {
        +WIDTHS = 16_24_36_48_64_96_128
        +validate_spans(spans, sequence_tokens) dict
        +merge_spans(spans) list
        +make_spans(kind, prompt_tokens, suffix_tokens, anchors, valid_suffix, widths) dict
        +char_to_token(offsets, char_offset, text_length) int
    }

    class ValidateEditAime {
        +collect_one(args, row, seed, subset, output) path_status
        +summarize(rows) dict
        +bootstrap_ci(values, iterations) list
        +compare(args) dict
        +tail_cycle(text, ...) dict_or_None
        +extract_answer(content) int_or_None
    }
    class ValidateEditGpqa {
        +DOMAINS : dict
        +REQUEST : dict
        +fingerprint(value) str
        +freeze_data(run, aime_dir)
        +extract_answer(content) str_or_None
        +grade(response, row) dict
        +report(run, manifest, rows, results)
    }
    class RunGpqaEval {
        +ARMS : w4a8_alpha5
        -STALL = 480
        -OFFLINE = 120
        -RETRIES = 3
        +inspect_service(state) dict
        +choose_action(state, service, worker_locked, unchanged_for, offline_for) action_reason
        +collect_one(arm, row, manifest, identity, epoch, group, stop) Path
        +stop_service(process, state)
        +clear_orphans(state, keep)
        +recover(state, service, action)
        +supervise()
    }
    class RunGpqa64x3 {
        +SEEDS = 7001_7002_7003
        +WORKERS = 64
        +freeze_rows()
        +collect_arm(arm, rows, manifest, identity)
        +rotate(arm, checkpoint, models, tracked)
        +pair_metrics(records, keys) dict
        +report(manifest, rows, records)
    }
    class RunAime26Quick {
        +accelerated_launch(original) dict
        +wait_for_gpqa_boundary()
        +verify_and_pause_gpqa()
        +report(manifest, records)
    }

    AscendA2Measure ..> AscendProbeWorker : collective_rpc
    MeasureFinalResid ..> AscendFinalResidWorker : collective_rpc
    AscendProbeWorker *-- Capture : 创建/持有
    AscendFinalResidWorker *-- FinalResidualCapture : 创建/持有
    Capture ..> BuildWindowAnchors : validate/merge_spans
    AscendA2Measure ..> BuildWindowAnchors : validate_spans

    AscendA2Score ..> ElbowSelection : select_elbow_cutoff
    RescoreFinalResid ..> AscendA2Score : QuantizedW2, paired_diff_loose, select_elbow_targets
    SelectFinal12Neurons ..> AscendA2Score : mxfp4_decode, paired_diff
    SelectFinal12Neurons ..> ElbowSelection : select_elbow_cutoff, select_cumulative_knee

    A2EditFinalResid ..> P50cApply : read_w2/write_w2/target_base/FP4_BLOCK
    A2EditFinalResid ..> AscendA2Score : 配对数学逐字节一致

    RunGpqaEval ..> ValidateEditGpqa : collect/grade/fingerprint
    RunGpqaEval ..> LaunchFromJson : 起服
    RunGpqa64x3 ..> ValidateEditGpqa : 复用常量与请求体
    RunAime26Quick ..> LaunchFromJson : 加速配置起服
```

### 4.3 时序图

#### 4.3.1 单条探针序列的回放采集（SC-03）

```mermaid
sequenceDiagram
    autonumber
    participant D as ascend_a2_measure (驱动)
    participant E as AsyncLLM 引擎
    participant W as Worker ×16 (AscendProbeWorker)
    participant FS as stage 目录

    D->>E: AsyncLLM.from_engine_args(dp=16, EP, eager, chunked_prefill, worker_extension_cls)
    D->>E: collective_rpc("ascend_probe_begin", (stage, req, ids, spans, False, width, inter))
    E->>W: 分发到每个 rank
    W->>W: Capture.install(): patch prepare_inputs/execute_model, mlp pre/post hook, token_dispatch ×3, apply_gmm2
    W->>FS: ready-<rank>.pt (errors=[])
    D->>FS: 轮询 ≤180 s 等 16 个 ready, 校验 rank/request/ep_rank 唯一/errors 为空
    D->>E: generate(TokensPrompt(ids), max_tokens=1, T=0, detokenize=False, dp_rank=0)
    E->>W: execute_model (按 4096 token 分块, 多次)
    loop 每个 chunk
        W->>W: observe_batch: num_reqs==1, positions/input_ids 与 ids 切片逐一相等
        W->>W: mlp pre → ffn_in 累加 (span∩chunk)
        W->>W: token_dispatch → 恢复 (position, expert), 校验排列元数据
        W->>W: apply_gmm2 → observe_w2 按 (layer, expert, span) 累加 E4M3 行
        W->>W: mlp post → ffn_out 累加; 清 layer/tags/mapping
    end
    E-->>D: 1 个采样 token (finished)
    D->>E: wait_for_requests_to_drain()
    D->>E: collective_rpc("ascend_probe_end")
    W->>W: Capture.restore() 逆序卸载
    W->>FS: done-<rank>.pt (stats, routes, hits, errors, chunks)
    D->>FS: 等 16 个 done
    D->>D: summarize(): 恰 1 个 owner, chunks 连续覆盖全序列, 每层 fanout == Σ|routes|, 无未消费 stats
    D->>FS: sequence-NN.pt 检查点 (identity=json_digest(meta))
    Note over D: smoke 模式: 之前先做一次无 hook 回放, 要求采样 token 与带 hook 一致
```

#### 4.3.2 打分 → 选列 → 编辑 → 完整性清单（SC-05 ~ SC-08）

```mermaid
sequenceDiagram
    autonumber
    participant U as 工程师
    participant R as rescore_final_resid
    participant S as select_final12_neurons
    participant W as sweep (a2_edit_finalresid)
    participant X as edit (a2_edit_finalresid)
    participant P as P50cApply 编解码
    participant CK as checkpoint (safetensors)
    participant OUT as 新权重目录

    U->>R: --stats probe_stats.pt --final-resid final_resid.pt --checkpoint ckpt
    R->>R: delta_in = paired_diff(ffn_in); delta_final = paired_diff(final_resid)
    loop 每层 × 每个有激活的专家
        R->>R: u = normalize(delta_in[l+1] 或 delta_final)
        R->>R: Δa = paired_diff_loose(seg rows); coverage
        R->>CK: QuantizedW2.score_layer → mxfp4_decode → q = (u@W2)@Δa
    end
    R->>R: select_elbow_cutoff(q 降序, 128/256/512/1024) → 12 目标
    R-->>U: rescored-final-resid.json
    U->>S: --score ... --stats ... --final-resid ... --checkpoint ...
    S->>S: 每目标 scores = Δa*(u@W2), log1p 多尺度拐点 + 稳定性门禁 + 2× 缓冲 + 16 对齐 ∈ [64,128]
    S-->>U: neuron-selection.json (1,072 列) + CSV
    U->>W: sweep --alphas 2,3,4,5,6,7
    W->>W: load_inputs (schema/8 序列/min_pairs 门禁/identity 哈希)
    loop 每目标 × 每 α
        W->>P: write_w2(w − α·u·cᵀ, col_mask)
        P-->>W: 命中块重量化, 未命中块逐字节沿用
        W->>P: read_w2 回读 → q_after_quantized
    end
    W-->>U: sweep.json (降幅/漂移/改动块比例 + 推荐 α)
    U->>X: edit --alpha 5 --output <新目录>
    X->>X: 输出目录已存在 → SystemExit
    X->>OUT: 未受影响文件 symlink
    loop 每个 affected shard
        X->>CK: load_file
        loop 每目标
            X->>X: s_j[cols] 全部 > 0 否则 SystemExit
            X->>P: read_w2 → write_w2(w_edit, col_mask)
            X->>X: 未命中列/块 weight+scale torch.equal 校验, 否则 SystemExit
        end
        X->>OUT: save_file(shard)
    end
    X->>OUT: edit_integrity.json (identity, alpha, columns_sha256, unchanged_units_verified, 输出 shard sha256)
    X-->>U: "完成 -> <目录>"
```

#### 4.3.3 长时评测监督与请求级身份保护（SC-10/11）

```mermaid
sequenceDiagram
    autonumber
    participant S as supervise 循环 (30 s)
    participant I as inspect_service
    participant SV as vllm serve :9000
    participant K as run_worker (调度器, 持 run.lock)
    participant Q as collect_one
    participant FS as samples/<arm>/
    participant QT as quarantine/

    loop 每 30 s
        S->>I: 找 9000 上的 vllm serve
        I->>SV: /proc pid+cmdline, start_ticks, /v1/models, 引擎指标
        I-->>S: health ∈ {ready, degraded, offline, absent, conflict}
        S->>S: choose_action(state, service, worker_locked, unchanged_for, offline_for)
        alt healthy / draining / observing / transition / waiting
            S->>S: 只更新 status.json, 不干预
        else resume (调度器未跑, 服务空闲)
            S->>K: spawn_worker()
        else replace (offline ≥120 s 或 480 s 无进展)
            S->>K: stop_worker: SIGTERM, 等 run.lock 释放 ≤20 s
            S->>SV: stop_service: 校验 pid+checkpoint+start_ticks, assert_npu_owned, killpg SIGTERM, 等 45 s
            S->>S: clear_orphans: 只清理 VLLM::EngineCore/Worker/DPCoordinator/resource_tracker
            S->>SV: 重新拉起服务并登记 tracked_service_processes
        else conflict
            S->>S: 拒绝操作, 写 detail, 等人工
        end
        S->>FS: publish status.json
    end

    K->>Q: 每题 collect_one(arm, row, manifest, identity, epoch)
    Q->>SV: live_identity(pid, checkpoint)
    alt 身份 ≠ 记录
        Q->>QT: 写隔离记录, raise Conflict
    end
    Q->>SV: POST /v1/chat/completions (重试 ≤3, 退避 5·attempt s)
    Q->>SV: 再次 live_identity
    Q->>Q: prompt_tokens == tokenizer 预算?
    alt 不一致 / 身份变化
        Q->>QT: quarantine/<qid>-<ns>.json (含 response)
    else 一致
        Q->>FS: question-<qid>.json (已存在则拒绝覆盖)
    end
    Note over QT: 隔离记录永不进入 report
```

### 4.4 状态图

#### 4.4.1 监督 watchdog（`choose_action` 输出）

```mermaid
stateDiagram-v2
    [*] --> observing : 服务 offline 低于 120 s
    observing --> healthy : 服务恢复 ready
    observing --> replace : offline 持续 ≥ 120 s

    healthy --> draining : 调度器退出, 在途请求未清
    healthy --> replace : 480 s 无 token/样本进展 (worker 持锁)
    healthy --> conflict : 服务身份与采集开始时不同
    healthy --> paused : watchdog.pause 出现

    draining --> resume : 在途请求清空
    draining --> replace : 480 s 无进展且身份一致

    resume --> healthy : spawn_worker 成功
    replace --> resume : stop_worker → stop_service → clear_orphans → 重拉起
    conflict --> [*] : 等人工介入 (不动进程)
    paused --> healthy : pause 文件删除
    waiting --> wait_clear : 资源释放且服务空闲
    wait_clear --> resume : 复查通过
    blocked --> [*] : 评测验证失败, 不再自动
    complete --> [*] : 两组收齐并恢复未编辑服务
```

#### 4.4.2 采集请求生命周期（worker 侧 `Capture`）

```mermaid
stateDiagram-v2
    [*] --> installing : ascend_probe_begin
    installing --> ready : install() 成功, 写 ready.pt
    installing --> failed : install() 抛错 → restore() + note(err)
    ready --> replaying : 驱动 generate() 开始
    replaying --> replaying : 每个 chunk: observe_batch → ffn_in → dispatch → gmm2 → ffn_out
    replaying --> noted : 任一校验失败 → errors.append(str) (不抛出, 继续跑完)
    replaying --> draining : generate 完成, wait_for_requests_to_drain
    noted --> draining
    draining --> restoring : ascend_probe_end
    restoring --> done : restore() 成功, 写 done.pt (含 stats)
    done --> [*] : 驱动 summarize: errors 非空 → 整条作废
```

### 4.5 数据依赖（ER）

```mermaid
erDiagram
    PROBES_JSON ||--o{ SEQUENCE : "展开为 8 条"
    LAUNCH_JSON ||--o{ MANIFEST : "提供 argv/env, 记 launch_sha256"
    CHECKPOINT ||--o{ MANIFEST : "index/config/shard size+mtime 哈希"
    PROBES_JSON ||--o{ MANIFEST : "probes_sha256"
    SEQUENCE ||--|| SEQUENCE_CKPT : "sequence-NN.pt (identity=json_digest(meta))"
    SEQUENCE_CKPT ||--o{ PROBE_STATS : "聚合为 ffn_in/ffn_out/w2"
    PROBES_JSON ||--o{ FINAL_RESID : "同 8 条, terminal-36 pre-norm 残差"
    PROBE_STATS ||--o{ SCORE : "paired_diff → u, q"
    FINAL_RESID ||--o{ SCORE : "层 39 方向"
    CHECKPOINT ||--o{ SCORE : "QuantizedW2.score_layer"
    SCORE ||--o{ RESCORED : "elbow 选择 12 目标 (+baseline_comparison)"
    RESCORED ||--o{ NEURONS : "每目标 s_j 曲线 → 1,072 列"
    PROBE_STATS ||--o{ NEURONS : "Δa"
    NEURONS ||--o{ SWEEP : "冻结列, α 网格量化仿真"
    NEURONS ||--o{ EDIT_INTEGRITY : "columns_sha256"
    CHECKPOINT ||--o{ EDIT_INTEGRITY : "checkpoint_index_sha256, affected_shards"
    SWEEP ||--o{ EDIT_INTEGRITY : "人工选 α"
    EDIT_INTEGRITY ||--o{ EDITED_CKPT : "新权重目录 (symlink + 重写 shard)"
    EDITED_CKPT ||--o{ COLLECTION : "作为 arm=alpha5 起服"
    CHECKPOINT ||--o{ COLLECTION : "作为 arm=w4a8 起服"
    DATASET_JSONL ||--o{ COLLECTION : "dataset_sha256, 逐题逐 seed"
    COLLECTION ||--o{ REPORT : "配对统计 + gates / paired.csv"
    LAUNCH_JSON ||--o{ EDITED_CKPT : "launch_from_json --model"

    PROBES_JSON {
        str prefix_valid_repeat_4pairs
    }
    MANIFEST {
        str schema
        str checkpoint_index_sha256
        str launch_sha256
        str probes_sha256
        str revisions
    }
    PROBE_STATS {
        str schema "ascend-a2-expert-seg-v1"
        int n_i_8
        tensor ffn_in_8x40
        tensor w2_seg_8x40xE
    }
    FINAL_RESID {
        str schema "ascend-final-resid-v1"
        str capture_position "before_final_rmsnorm"
        tensor final_resid_8
    }
    SCORE {
        float q_per_expert_13549
        json selection_diagnostics
    }
    NEURONS {
        str schema "final-resid-neuron-selection-v2"
        int cutoff_rank_64_128
        list selected_columns_1072
    }
    EDIT_INTEGRITY {
        str method "final_resid_bounded_log1p_frozen_columns_rank1"
        float alpha
        int unchanged_units_verified
        str output_affected_shard_sha256
    }
    COLLECTION {
        json identity_qid_seed_subset
        json request
        json metrics
    }
    REPORT {
        json evaluation_identity
        json groups_all_probe_heldout
        json gates
    }
```

---

## 5 测试设计说明

### 5.1 测试策略与分层

正确性 > 稳定性 > 性能。按"越上层越贵、越依赖 NPU"分为四层，**下层不通过不上层**：

| 层 | 名称 | 运行环境 | 目的 | 入口 |
|---|---|---|---|---|
| T1 | CPU 合约测试 | 无 NPU、无权重、无 vLLM | 锁定编解码约定、配对数学、拐点算法、编辑字节保持、评测器解析、监督决策 | `pytest tests/local_p50c`、`pytest tests/remote_a2`、`python tests/local_p50c/test_a2_edit.py` |
| T2 | smoke 采集（单对） | NPU，`--pair-index N` | 验证 hook 装配正确、路由恢复与真实分派一致、**hook 不改变采样输出**、序列跨多个 prefill chunk | `ascend_a2_measure.py --run --pair-index` |
| T3 | 正式采集 | NPU，`--verified-smoke-work` 门禁 | 8 条序列完整采集，跨 rank 聚合校验 | `ascend_a2_measure.py --run` |
| T4 | 在线 A/B 验收 | NPU，编辑权重起服 | 正确率、长度分布、长尾、触顶、循环、答案后冗余 | `validate_edit_aime.py collect/compare`、`run_gpqa_64x3.py`、`run_aime26_quick.py` |

T2 → T3 的硬门禁在 `ascend_a2_measure.main()` 中实现：`prior["pair_index"] is None`、smoke 的 `capture-evidence.json` 恰 2 条、每条 `greedy_output_token_matches_baseline=True` 且 `w2_hits` 非空、`probe_stats.smoke.pt` 存在、manifest 除 `pair_index/sequences` 外全部相同。

### 5.2 测试环境与约束

- **依赖**：`requirements.txt` = `pytest>=8.0, numpy>=1.26, safetensors>=0.4, torch>=2.4`；`pytest.ini` 只设 `python_files = test_*.py`。
- **两套测试必须分进程**：两条路线都有顶层模块 `p50c_apply.py`，同进程 `sys.path` 冲突。
- 测试通过 `importlib.util.spec_from_file_location`（`test_formats.py`、`test_a2_edit.py`）或 `sys.path.insert`（其余）加载 `src/` 下源码，不依赖包安装。
- 假 checkpoint：单层单专家 64×128 的 MXFP4 `w2` + 一个无关张量；native 版为 BF16。
- 合成采集：`build_synthetic_stats` 构造 `ascend-a2-expert-seg-v1` 的 8 序列统计，其中一个目标 `complete_pairs=0` 用于验证门禁。

### 5.3 用例清单

#### `tests/local_p50c`（pytest 收集 21 个 + 独立脚本 1 个）

| 文件 | 用例 | 验证点 |
|---|---|---|
| `test_formats.py` | `test_fp4_nibble_order` | `0x21` 低 nibble=1→0.5，高 nibble=2→1.0 |
| | `test_fp4_scale_convention` | amax=6 → 尺度字节 127；amax=12 → 128（`ceil(log2(amax/6))`） |
| | `test_fp4_roundtrip` | 随机码 + 随机 E8M0 尺度解码后再编码逐元素相等；二次编码幂等 |
| | `test_fp8_roundtrip` | E4M3+32×32 E8M0 编解码误差 < 0.05；全 448 块尺度 = 127 |
| | `test_edit_math` | 改动列 ⊆ 选中列；每列改动向量平行于 u |
| | `test_native_end_to_end` | BF16 假 checkpoint 编辑端到端，未改动张量字节不变 |
| | `test_w4a4_end_to_end` | MXFP4 假 checkpoint 同上 |
| | `test_schema_v2_candidate_edit` | schema v2 候选编辑路径 |
| `test_window_experiment.py` | `test_anchor_lookup_and_token_mapping` | `locate` 第 n 次出现、`char_to_token` 边界 |
| | `test_window_families_and_matched_position` | terminal/event/matched_position 三族 span 的精确 token 区间 |
| | `test_span_validation_union_and_overlap` | `validate_spans` 对合法输入归一化为元组；`merge_spans` 合并重叠区间（越界/非法类型分支**未测**，见 §5.7） |
| | `test_alltoall_inverse_mapping` | `output_to_input_rows` 双射校验 |
| | `test_offline_closed_form_and_pareto` | `closed_form_q` 与直接计算一致；`pareto_front` 正确 |
| | `test_summary_overlap_cross_chunk_and_fanout` | `ascend_measure.summarize` 跨 chunk 累加与 fanout 校验 |
| `test_gpqa_eval.py` | `test_only_last_content_line_counts` | 10 组答案抽取边界（含 `\boxed{D}`、多字母歧义→None） |
| | `test_cap_is_part_of_normal_evaluation` | `finish_reason=length` 仍计正确并标 `length_finish`；缺 finish_reason 报错 |
| | `test_http_retry_checkpoint_and_resume` | 503 后重试成功；记录落地后续跑跳过；`request_sha256` 被篡改 → `Conflict` |
| | `test_service_identity_change_quarantines_output` | 请求前后身份不一致 → `Conflict`，响应进 `quarantine/`，结果目录无文件 |
| | `test_watchdog_distinguishes_long_work_from_a_stall` | 479 s → `healthy`，480 s → `replace`；`conflict`/`absent` 分支 |
| | `test_worker_runs_both_arms_then_restores` | 调度器跑完两臂并恢复原权重 |
| | `test_report_requires_full_pairs_and_writes_three_artifacts` | 配对不齐拒绝出报告；三件产物齐全 |
| `test_a2_edit.py`（`main()` 风格，独立运行） | 5 段断言 | ① `min_pairs=3` 剔除 0/4 目标；② sweep 降幅 > 0 且随 α 单调不减、`selected_nonpositive_sj==0`、有改动块；③ edit 的 `columns` 与输入一致、`q_after < q_before`；④ 无关张量逐字节不变、index 为软链、`unchanged_units_verified > 0`；⑤ 未命中块尺度字节保持 |

#### `tests/remote_a2`（pytest 收集 14 个）

| 文件 | 用例 | 验证点 |
|---|---|---|
| `test_ascend_a2.py` | `test_paired_diff_loose_matches_upstream_substitution` | 缺失 valid 侧用 `[1,2]` 全局均值补齐 → `[6,9]` |
| | `test_mxfp4_decode_low_nibble_first_and_e8m0_scale` | `0xB2` → `[1.0, −1.5]` |
| | `test_quantized_checkpoint_score_path` | 临时 MXFP4 checkpoint 上 `score_layer` 得 q=17.5 |
| | `test_elbow_selection_is_multiscale_and_ignores_negative_tail` | 18 陡降 + 1100 平台 + 50 负值 → 选 16–20 个，四个窗口全部贡献 |
| | `test_elbow_selection_is_scale_invariant` | 曲线 ×37 后 cutoff 不变 |
| | `test_elbow_selection_rejects_straight_line` | 直线 → `no_significant_elbow` |
| | `test_neuron_columns_use_elbow_and_keep_original_indices` | v1 选列 ⊆ topk、`selected_positive_share > 0.8` |
| | `test_neuron_columns_fixed_top_compatibility` | `method="top"` 返回 `[1,3]` |
| | `test_neuron_columns_reject_curve_without_elbow` | 无拐点曲线 → `ValueError` |
| | `test_v2_neuron_columns_align_and_bound_cutoff` | v2 列数 ∈ [64,128]、16 对齐、`log1p` 变换、`min_segment=8` |
| | `test_final_residual_contract_is_pre_norm_v1` | 源码含 `register_forward_pre_hook`、不含 `register_forward_hook`；schema 常量 |
| | `test_summary_and_a2_schema_conversion` | 合成 worker 报告经 `summarize` → `build_a2_stats` 后数值与形状正确 |
| `test_final_resid.py` | `test_owner_terminal_mean` | 单 owner、chunks 连续、count=36；多 owner/不完整/非有限 → 报错 |
| | `test_rescore_uses_final_direction_and_tracks_flip` | 层 39 使用 final 方向；受控方向翻转后 `sign_flipped` 与 overlap 统计正确 |

### 5.4 NPU 侧验证门禁（T2/T3 内嵌校验）

采集脚本本身就是一组断言，任一失败即整条序列作废，不会产出带病统计：

| 类别 | 校验 | 位置 |
|---|---|---|
| 环境 | vLLM / vLLM-Ascend 版本前缀；launch 环境变量原样注入 | `load_inputs` / `main` |
| 输入 | 4 对、prefix 唯一、字符比 ≥ 1.3、长度 +1 ≤ `max_model_len`、smoke 对 > 4096 token | `load_inputs` |
| 装配 | 层类型为 `DeepseekV41DecoderLayer`；GMM2 输入为 `(rows, intermediate)` 的 E4M3、尺度布局 `(rows, blocks/2, 2)` 的 E8M0 | `Capture.install` / `grouped_rows` |
| 批次 | `num_reqs==1`、请求 id 正则匹配、无 draft token、positions/input_ids 与本地 `ids` 切片逐一相等、不超出固定 prefill | `observe_batch` |
| 路由 | AllGather：标签排列的 `indices/counts` 与真实 `combine_metadata` 相等，且 (position, expert) 多重集 == 源 top-k；AllToAll：`mapping == reversed_local_input_permutation_mapping`，跨 rank 失败标志一致；MC2：`assist/group/recv` 与真实分派元数据相等 | `map_*` |
| 完整性 | 恰 1 个 owner；chunks 连续、无重放、单块 ≤ 4096、覆盖全序列；非 owner 不贡献 FFN 行；每层每窗口观测 fanout == Σ|routes| 且 > 0；无未消费 stats | `summarize` |
| 只读性 | smoke：带 hook 与不带 hook 的贪心 token 相同 | `run()` |
| 数值 | 所有累加行有限 | `add_rows` |

### 5.5 在线验收门禁（T4）

`validate_edit_aime.compare` 输出 `gates`，`passed` 为全部布尔门禁的合取：

| 门禁 | 条件 |
|---|---|
| `all_baseline_correct` | 基线全部正确（否则配对无意义） |
| `all_candidate_correct` | 编辑后全部正确 |
| `no_new_cycle` | 编辑后周期循环数 ≤ 基线 |
| `no_new_length_finish` | 编辑后触顶数 ≤ 基线 |
| `at_least_8_of_12_shorter` | n=12 时至少 8 条变短（小样本快速验证口径） |
| `median_length_signal` | 中位 token 差 ≤ −5% **或** 答案后冗余字符中位差 ≤ −20% |
| `probe_and_heldout_not_longer` | probe 与 heldout 两组的中位 token 差均 ≤ 0 |

A/B 可比性前置校验：两侧 `manifest.json` 的 `served_model/dataset_sha256/probe_audit_sha256/seeds/subset/split_manifest_sha256/request/planned_requests` 全部相等；记录数等于计划数；逐条 `identity` 相等、`request`（去 `model`）相等。

### 5.6 当前测试执行结果（2026-12-15 本机实跑）

| 命令 | 结果 |
|---|---|
| `python3 -m pytest -q tests/local_p50c` | **21 passed** in 3.80 s |
| `python3 -m pytest -q tests/remote_a2` | **14 passed** in 4.67 s |
| `python3 tests/local_p50c/test_a2_edit.py`（在 `src/local_p50c` 下运行） | **ALL PASSED**（门禁剔除 0/4 目标 → 1 个目标 8 列；sweep 推荐 α=7；edit 后 q 0.491→0.142，字节保持校验通过） |

### 5.7 覆盖缺口与建议补充

| 缺口 | 风险 | 建议 |
|---|---|---|
| `Capture.map_allgather/map_alltoall/map_mc2` 与 `grouped_rows` 无 CPU 单测（依赖 vLLM-Ascend 内部类型） | 路由恢复逻辑改动只能靠 NPU smoke 发现 | 用假 `dispatcher/output` 对象 + 固定张量做纯函数级测试，固定 `indices/counts` 的期望值 |
| `ascend_final_resid_worker` 的 `norm_pre` 切片逻辑无单测（只测了 `owner_terminal_mean`） | 分块边界上 terminal 窗口漏采 | 合成 `hidden/batch` 张量验证 `lo/stop` 切片 |
| `mxfp4_encode` 的字节保持分支（`col_mask` 命中块尺度取 max）只在端到端里间接覆盖 | 尺度漂移回归不可见 | 增加"原尺度更大时保留原尺度字节"的直接断言 |
| `build_window_anchors.validate_spans` 的越界 / 非法类型分支无单测 | 非法 span 校验回归不可见 | 补 `assertRaises(ValueError)` 用例 |
| `validate_edit_aime.compare` 的 `gates` 合取逻辑无单测 | 门禁被误改 | 用两组合成 collection 驱动 `compare` |
| `launch_from_json` 无测试 | argv 校验回归 | 10 行级别单测（mock `execvpe`） |
| `test_a2_edit.py` 未被 pytest 收集 | CI 漏跑 | 改为 `test_*` 函数或 `pytest.ini` 加 `python_functions = main` 不合适——建议重构成 5 个 `test_` 函数 |

---

## 6 DFX 分析说明

### 6.1 可靠性（Design for Reliability）

| 失败模式 | 设计对策 | 证据 |
|---|---|---|
| NPU 被他人任务占用 | `wait_for_devices()` 等待；`run_gpqa_eval` 遇 `waiting` 只等待；`watchdog.pause` 协调并行任务；**绝不终止外部任务** | 实验 08 `run.log`："只等待，不终止外部任务" |
| 服务被替换/重启导致结果混入另一权重 | 三元身份（pid + checkpoint + `/proc` start_ticks）；请求前后双校验；不一致 → `Conflict` + 隔离区；记录带 `service_epoch` | `collect_one`、`test_service_identity_change_quarantines_output` |
| 服务崩溃 / 卡死 | watchdog：offline ≥ 120 s 或 480 s 无 token/样本进展 → `replace`；`SIGTERM` 进程组并限时等待；只清理已知命令前缀的孤儿 | `choose_action`、`stop_service`、`clear_orphans` |
| 服务"前端在、引擎半死" | `inspect_service` 区分 `degraded`（进程在但指标不可读）与 `ready`；`assert_npu_owned` 要求 worker 进程存在 | `run_gpqa_eval` |
| 中断丢失进度 | 逐题/逐序列落盘：`question-*.json`、`sequence-NN.pt`、`probes.json.partial`、`score.json.partial`；重跑校验 identity 后跳过 | 各脚本 `load_records` / 检查点逻辑 |
| 写文件半途崩溃 | 全部 `*.tmp` + `replace`（`atomic_save`、`write_json`、`replace`） | 全仓库统一模式 |
| 双实例并发写 | `fcntl` 文件锁 `run.lock`；`stop_worker` 要求锁持有者进程仍存活才 SIGTERM | `run_gpqa_eval` |
| hook 装配失败污染引擎 | `install()` 抛错即 `restore()` 并记录；`ready.pt` 带 `errors`，驱动见错即止；`execute_model` 的 `finally` 保证清状态 | `AscendProbeWorker`、`Capture` |
| 路由恢复错位（拿到别的 token/专家的 W2 输入） | 三种 dispatch 的排列元数据与真实量化分派逐元素比对；跨 rank `all_reduce` 失败标志；fanout 多重集与源 top-k 对账 | `map_*`、`summarize` |
| 编辑漂移到未选中权重 | 字节保持编码 + 写后 `torch.equal` 校验，失败 `SystemExit`；输出目录已存在即拒绝 | `cmd_edit` |
| 冻结列与诊断不一致 | `s_j[cols] ≤ 0` 即 `SystemExit` | `cmd_edit` |
| 方向退化（norm=0/NaN） | `direction_u` / `direction()` 检查并退出 | `a2_edit_finalresid` / `rescore_final_resid` |
| v1/v2 final-resid 输入混用 | schema + `capture_position` + `normalization` 三字段校验 | `a2_edit_postnorm.residual_deltas` |
| 运行时版本漂移导致 hook 锚点失效 | 采集前 `git rev-parse` 前缀 pin | `ascend_a2_measure.load_inputs` |
| 停服强杀残留 | 只 `SIGTERM` 进程组并等待，超时报 `Conflict` 而不是 `kill -9` | `stop_service` |

**残留风险**：`replace` 后若 `clear_orphans` 遇到未识别进程名会抛 `Conflict` 停在原地——这是"宁可停也不误杀"的取舍，需要人工介入。

### 6.2 可测试性（Design for Test）

- **纯函数核心**：编解码、配对数学、拐点选择、选列、`choose_action`、`extract_answer/grade` 均为无副作用函数，可在 CPU 上用小张量/假数据测试。
- **只读 hook 的可验证性**：smoke 模式用"带/不带 hook 贪心 token 相同"给出可机检的只读性证明。
- **合成数据构造器**：`_fake_ckpt`、`build_fake_checkpoint`、`build_synthetic_stats`、`make_w2` 让编辑与打分链路无需真实权重即可端到端测试。
- **依赖注入点**：`run_gpqa_eval` 通过模块常量（`RUN`、`PAUSE`、`live_identity`）与 `gpqa.collect` 可被 `patch.object` 替换。
- **决策函数与副作用分离**：`choose_action` 返回 `(action, reason)`，`recover` 执行——状态机可单独测试。
- **不足**：worker 侧路由恢复（`map_*`）强依赖 vLLM-Ascend 类型，目前无 CPU 测试（见 §5.7）。

### 6.3 可维护性（Design for Maintenance）

- **schema 显式版本化**：`ascend-a2-expert-seg-v1`、`ascend-final-resid-v1/v2`、`final-resid-neuron-selection-v2`、`aime25-probe-candidates-v1`、`postnorm-neuron-selection-editor-v1`；消费方先校验 schema 再读字段。
- **哈希链可追溯**：`identity` 把 stats/score/neurons/final_resid/checkpoint index 的 SHA-256 捆绑进每一级产物，`edit_integrity.json` 再记输出 shard 哈希——任何一级输入变化都能在下游被发现（`partial` 文件 identity 不一致 → 拒绝续跑）。
- **两条路线物理隔离**：`src/local_p50c` 与 `src/remote_a2` 互不 import；共有文件逐字节相同；README 明示不得混用的清单。
- **运行时版本 pin**：避免 vLLM-Ascend 升级后 hook 锚点静默失效。
- **诊断字段内嵌**：`elbow.fits`、`breakpoint_spread`、`selected_positive_share`、`coverage` 等直接写进产物，便于事后解释"为什么选了这么多列/目标"。
- **技术债务**：(1) 三个编辑器 `a2_edit.py` / `a2_edit_finalresid.py` / `a2_edit_postnorm.py` 各 552/559/563 行，两两相同 533–555 行，仅 `residual_deltas` 与 method 字段不同，应抽公共模块 + 策略参数；(2) 评测脚本 `run_gpqa_eval/run_gpqa_64x3/run_aime26_quick` 各自硬编码 `RUN/URL/ARMS/SEEDS` 与重复的 `load_records/collect_one/rotate`，应抽公共 harness；(3) `probe_design.md` 中"43 层/4096/2048"为通用示意，与 DSV4.1 实际（40 层/5120/2304）不一致，代码实际从 `config.json` 读取，建议在文档中标注。

### 6.4 安全性

- **只动自己的进程**：`stop_service` 要求 pid 在 `tracked_service_processes` 中且三元身份一致；`assert_npu_owned` 确认 NPU 进程属于本服务；`clear_orphans` 只清理 `VLLM::EngineCore/Worker/DPCoordinator/resource_tracker` 命令前缀。
- **不终止外部任务**：等卡逻辑只等待；`inspect_service` 对未跟踪的 9000 进程返回 `conflict` 而非接管。
- **输入不可变**：编辑输出强制全新目录，原 checkpoint 只读（symlink）；评测记录拒绝覆盖。
- **无外部 CDN**：HTML 报告的 KaTeX/ECharts/字体全部本地化。
- **敏感信息**：`launch.json` 含内网 IP（`data_parallel_address`、`HCCL_IF_IP`），仓库内可见；不含凭据。

### 6.5 性能与资源（Design for Performance）

| 关注点 | 设计 | 实测/依据 |
|---|---|---|
| 采集内存 | 只留 `(sum, count)`，不存 token 级激活；4,096 token 分块；`probe_design.md`：全量 token 级激活 >100 GB，尾窗均值约几 MB | `add_rows`、`max_num_batched_tokens=4096` |
| 采集确定性 | `enforce_eager=True`、关闭 prefix caching、`speculative_config=None`——去掉图模式与投机解码对激活的扰动 | 引擎参数 |
| 编辑 I/O | 只 `load_file` 受影响 shard（通常 1–2 个），其余 symlink；逐专家 `del` 释放 | 实验 01 只重写 1/48 shard |
| 打分 I/O | 每层只开一次 safetensors 句柄；`.partial` 逐层落盘支持续跑 | `QuantizedW2.score_layer` |
| 离线扫描 | 缓存每目标解码权重与 `proj`，α 只改秩一剂量 | `cmd_sweep` |
| 评测吞吐 | GPQA 64 并发、AIME 16 并发；两臂轮换而非双服务 | `WORKERS` 常量 |
| 采集成本 | 8 条序列 × 一次 prefill；W2A8 参考路线 43 层逐层反量化约 35 min | `quant_measure.py` 注释 |

**已知性能问题**：AIME 上单条最长 106k token，一次 AIME 轮次可达数十分钟；GPQA 三 seed × 198 题一轮数小时——这是任务固有成本，工具链通过断点与监督把"长"变成"可中断"。

### 6.6 可审计性与可复现性（Design for Auditability）

- **探针冻结**：`probes.json` 哈希进入 manifest 与 `final_resid.pt`；采集阶段永不重采样。
- **数据冻结**：GPQA CSV 字节级冻结 + SHA-256；AIME26 记录两个来源的交叉核对（28/30 题面完全一致、答案全部一致）。
- **权重身份**：checkpoint index/config 哈希 + 每个 shard 的 size/mtime_ns；`launch_sha256`；编辑产物 `edit_integrity.json`。
- **请求身份**：每题 `request_sha256`；tokenizer 预算（`prompt_tokens`）与实际响应核对。
- **逐条证据**：`collections/` 保留每条原始响应（含 `reasoning`）；`quarantine/` 保留被隔离的响应。
- **诊断留痕**：`elbow` 拟合 SSE、`breakpoint_spread`、`w2_hits`、`routes`、`paths`、`schemes`。
- **实验结论可追溯**：`EXPERIMENT_INDEX.md` 为每组实验给出证据文件入口；失败实验（01）与未完成实验（08）明确标注"不作结论"。

### 6.7 DFX 风险与改进建议汇总

| 编号 | 维度 | 风险 | 等级 | 建议 |
|---|---|---|---|---|
| R-01 | 可靠性 | `replace` 遇未识别孤儿进程名停机 | 中 | 扩充已知进程名白名单；提供 `--adopt` 人工确认路径 |
| R-02 | 可靠性 | 容器/主机重启后 `launch.json` 的 IP/环境可能失效 | 中 | 起服前校验 `data_parallel_address` 可达 |
| R-03 | 可测试性 | 路由恢复与 `norm_pre` 无 CPU 单测 | 中 | 见 §5.7 |
| R-04 | 可维护性 | 三编辑器与三评测脚本大面积重复 | 中 | 抽公共模块，编辑器用策略参数区分方向定义 |
| R-05 | 可维护性 | `test_a2_edit.py` 不被 pytest 收集 | 低 | 重构为 `test_` 函数 |
| R-06 | 可审计性 | `probe_design.md` 维度示意与实际模型不一致 | 低 | 标注"示意值" |
| R-07 | 性能 | 在线 A/B 单轮耗时长 | — | 已有断点/监督；可考虑按题长度分层抽样做快速筛查 |
| R-08 | 安全 | `launch.json` 含内网 IP | 低 | 对外发布前脱敏 |
| R-09 | 可靠性 | `paired_diff_loose` 用全局均值补缺失侧会混入题目差异（L39/E218 0/4 仍排第 18 的教训） | 中 | 已用 `coverage` 门禁缓解；建议在 `load_inputs` 把 `min_pairs` 默认从 3 提到正式口径并禁止 0/4 |

---

## 7 关键约束与已知局限（摘自 README 与技术报告，设计上必须遵守）

1. valid/repeat 必须来自同一 prompt、同一权重、同一生成参数，仅 seed 不同。
2. thinking 响应按 `reasoning + "\n" + content` 计算长度和回放。
3. 正式目标至少排除 `complete_pairs=0`；稳妥口径要求 ≥ 3/4。
4. 末层方向必须使用 final residual，在 final RMSNorm **之前**定义；不能用旧的 Layer 39 `ffn_out` 自相关方向直接编辑。
5. 神经元列选择使用"原始曲线拐点门禁 + 累计贡献 knee"，不使用固定 64 列。
6. `paired_diff_loose` 会用全局均值补缺失侧，其分数必须与 `coverage` 一起解读。
7. Norm 前复现用 `a2_edit_finalresid.py`，Norm 后扫描用 `a2_edit_postnorm.py`；两条路径不得混用。
8. 模型权重、全量激活张量、缓存、PID/锁文件不入仓库；抽取后的代码不是可脱离模型环境的端到端 demo。
9. 结论边界：α=5 是 AIME25 剂量扫描的甜点而非全局最优；GPQA 总体均值 +1.74%、收益集中在基线极长轨迹；现有结果不足以支持直接部署。

---

## 附录 A 文件索引

| 路径 | 角色 |
|---|---|
| `src/local_p50c/p50c_apply.py` | 编解码、`compute_edit`、`ProbeCollector`、measure/score/edit 三阶段 |
| `src/local_p50c/a2_edit_finalresid.py` | **已验证主线**：sweep + edit（final-resid v1 方向） |
| `src/local_p50c/a2_edit.py` / `a2_edit_postnorm.py` | 旧 ffn_out 方向 / postnorm v2 对照 |
| `src/local_p50c/ascend_measure.py` + `ascend_probe_worker.py` | 多窗口采集（schema v2）与 Ascend hook |
| `src/local_p50c/launch_from_json.py` | 复现冻结启动命令 |
| `src/local_p50c/build_aime25_probe_candidates.py` | 4 seeds 探针候选池 |
| `src/local_p50c/build_window_anchors.py` | 事件锚点与命名窗口 |
| `src/local_p50c/search_hparams_offline.py` | 多窗口离线超参搜索 |
| `src/local_p50c/validate_edit_aime.py` | AIME 配对 A/B（collect/compare/build-split/materialize） |
| `src/local_p50c/validate_edit_gpqa.py` | GPQA 数据冻结、评分、报告 |
| `src/local_p50c/run_gpqa_eval.py` | GPQA 监督式评测（watchdog） |
| `src/local_p50c/run_gpqa_64x3.py` / `run_aime26_quick.py` | 正式留出验证编排 |
| `src/local_p50c/summarize_three.py` / `plot_*.py` / `compact_alpha5_stats.py` / `build_quick_report.py` | 汇总与图表 |
| `src/remote_a2/ascend_a2_measure.py` | A2 口径采集驱动（`ascend-a2-expert-seg-v1`） |
| `src/remote_a2/ascend_a2_score.py` | 专家打分、`QuantizedW2`、拐点选目标 |
| `src/remote_a2/rescore_final_resid.py` | final 方向重打分 + 基线对比 |
| `src/remote_a2/elbow_selection.py` | 多尺度拐点 / 累计 knee |
| `src/remote_a2/select_final12_neurons.py` | v2 选列（1,072 列） |
| `src/remote_a2/measure_final_resid.py` + `ascend_final_resid_worker.py` | 末层 pre-norm 残差采集 |
| `src/remote_a2/measure_postnorm_resid.py` + `ascend_postnorm_resid_worker.py` | 末层 post-norm 对照采集 |
| `src/remote_a2/build_probes_aime.py` | 自动探针配对（长度比 1.3） |
| `src/remote_a2/quant_measure.py` / `p50c_apply.py` | W2A8 量化域参考实现 |
| `tests/local_p50c/` / `tests/remote_a2/` | CPU 合约测试 |
| `experiments/01…08` | 冻结实验产物（报告、manifest、collections、日志） |
| `docs/overthinking-p50c-technical-report/` | 自包含 HTML 技术报告 |
| `figures/probe-activation/` / `figures/neuron-selection/` | 探针路由分析图 / 选列演进图 |
