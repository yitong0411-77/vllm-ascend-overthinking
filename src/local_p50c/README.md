# OverThinking 抑制(p50c)—— DSV4.1 原生 BF16 / W4A4 权重挂载

源自 [wangrong97/vllm-ascend @ 0bd562eb](https://github.com/wangrong97/vllm-ascend/commit/0bd562eb2d1d69d79c8f2cc39673a9ded6192679)
的 `tools/overthinking`。上游实现面向 W2A8(vq2a8 v3)权重;本项目只保留
OverThinking 功能,并把写回后端适配为 DeepSeek-V4.1 的两种部署权重:

* **native**:BF16 稠密 `w2`(用于 BF16 反量化副本);
* **w4a4**:MXFP4 `routed experts.w2`
  (I8 每字节两个 E2M1,低 nibble 为 K 方向偶数下标;E8M0 每 32 个
  输入元素一个尺度),`shared_experts.w2` 为 FP8 E4M3
  (E8M0 32×32 块尺度)。**原生发布权重与 W4A8 量化权重的专家 w2
  都是这一格式**,两者专家字节完全一致。

W2A8 / VQ2 / v3 导出等极低比特量化路径不在本项目范围内。

> 部署目录提示:
> * 原生:`/data01/sa/DeepSeek-V4.1-Flash-1017`
> * 量化:`/data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119`
>   (attention `wq_b`/`wo_a` 的 compact W4A8 与本工具无关)
>
> 两者 `--format auto` 均识别为 `w4a4`。measure 的 `--src` 需要稠密
> BF16(可用 `/data02/sa/DeepSeek-V4.1-Flash-1017-BF16`)。

## 原理(五步)

1. 8 条前缀对齐探针(4 对:偶=有效续写,奇=重复续写)做一次
   teacher-forced 前向;
2. 各残差边界尾窗(`T_u=36`)平均 → 四对(重复−有效)等权平均 → δ;
   层 ℓ 的方向 `u = unit(δ[下一层 ffn 输入])`;
3. 目标打分 `q = u·(W₂·Δa)`,取最大 `top=2` 个 (层,专家);
4. 神经元打分 `s_j = Δa_j(T_s=24 窗)·(uᵀW₂[:,j])`,每目标 TopK 64 列;
5. 写回 `W₂ ← W₂ − α·u·cᵀ`(α=6,选中列沿 u 投影 × −5)。

全部闭式,不训练、不回传;测量阶段只保留尾窗均值,内存占用与模型
参数量无关(见 [probe_design.md](probe_design.md))。

## 坐标系

DSV4.1 原生 / W4A4 权重没有做吸收(absorbed)换基,残差流保持在原始
域(已验证:W4A4 专家 w2 反量化后与原生 BF16 副本逐元素一致,
`cos≈1`、`rel=0`)。因此:

* `--src` 用**同一份原生 BF16 副本**(反量化副本即可);
* 方向 `u` 直接作用于原始域 `w2`,无需旋转/换基;
* 编辑后写回原格式,W4A4 选中专家仍是 MXFP4,不改变服务栈。

## 用法

```bash
# 1) 采集/打分:8 条探针 teacher-forced 回放(需要流式稠密模型 loader)
cp probes.example.json probes.json   # 填入 4 对真实文本
python tools/overthinking/p50c_apply.py measure \
    --src /data02/sa/DeepSeek-V4.1-Flash-1017-BF16 \
    --probes probes.json --work ./ot_work

# 已通过 ascend_measure.py 采集 probe_stats.pt 时,跳过重复前向并单独打分。
# 首次 272B 实验建议要求目标同时覆盖全部 4 对探针。
python tools/overthinking/p50c_apply.py score \
    --src /data02/sa/DeepSeek-V4.1-Flash-1017-BF16 \
    --work ./ot_work --min-pairs 4

# 2) 查看 score.json 的 q 排名,确认后编辑(量化权重)
python tools/overthinking/p50c_apply.py edit \
    --src /data02/sa/DeepSeek-V4.1-Flash-1017-BF16 \
    --ckpt /data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119 \
    --work ./ot_work --output ./dsv41-ot-edited-w4a8 \
    --format auto --link-mode symlink

# 3) 部署:用新目录重启服务(与编辑前相同的启动脚本)
MODEL=./dsv41-ot-edited-w4a8 bash <原启动脚本>
```

原生权重同理,把 `--ckpt` 换成 `/data01/sa/DeepSeek-V4.1-Flash-1017`;
编辑 BF16 反量化副本时用 `--format native`。

`measure` 使用 `vptq.tools.deepseek_v4.loader` 的流式接口:
`prefetch_weights/build_model/streamed_forward`,并要求模型对象具有
`layers[i].ffn.{gate, shared_experts.w2, experts[j].w2}` 结构。
当前机器未挂载该仓库时,用 `--vptq-repo <path>` / `VPTQ_REPO` 指定,
或用 `--loader-module` 换成等价实现;缺失时会给出明确报错。

`edit` 只重写包含选中 `w2` 的 shard(通常 1~2 个),其余 shard 与
sidecar 按 `--link-mode {symlink,hardlink,copy}` 落盘,不会复制整份
权重。`--format auto` 通过选中张量的 dtype 判断
(native: BF16;w4a4: I8 + E8M0 / F8_E4M3 + E8M0)。量化写回按 32
元素(FP4)/ 32×32 块(FP8)进行:未命中编辑列的原块**逐字节保留**,
命中块尺度取 `max(原尺度, 新 amax 所需尺度)`。

## 参数(默认 = 上游在 Qwen3.5-0.8B 上验证的取值)

| 参数 | 默认 | 含义 |
|---|---|---|
| `--tu/--ts` | 36/24 | 方向/层打分 与 神经元打分 的尾窗 |
| `--top` | 2 | 保留编辑目标数 L |
| `--cols` | 64 | 每目标列数 k |
| `--alpha` | 6 | 写回剂量(投影 × −5) |
| `--min-pairs` | 1 | score 时每个目标至少具备多少对完整 `T_u/T_s` 证据 |

272B 上首跑建议:先 measure 看 q 排名分布再决定 edit;编辑后做 A/B
评测(输出长度分布 + 准确率)。

## 编辑后 A/B 验证

`validate_edit_aime.py` 对原量化权重与编辑权重发送完全相同的
`question_id × seed` 请求。每条响应独立落盘,可在模型服务重启后断点续跑。
参与编辑的探针题和未参与编辑的留出题分开汇总。

```bash
python tools/overthinking/validate_edit_aime.py collect \
    --dataset <aime25.jsonl> --probe-audit <probe-audit.json> \
    --base-url http://127.0.0.1:9000/v1 --model dsv \
    --output <before-dir> --label original \
    --seeds 7001,7002,7003,7004 --workers 8

# 用编辑权重重启相同服务后,将 --output 改为 <after-dir> 再运行一次。
python tools/overthinking/validate_edit_aime.py compare \
    --before <before-dir> --after <after-dir> --output <report.json>
```

## 自测

```bash
python tests/test_formats.py
```

覆盖 FP4/FP8 编解码约定、秩一编辑数学,以及 native / w4a4 两种假
checkpoint 的 edit 端到端(未改动张量字节保持不变)。纯 CPU,无需
模型权重。

## 局限(诚实清单)

* 常数沿用 0.8B 模型取值,272B 首跑需核对(可 CLI 调整);
* measure 依赖外部流式稠密模型 loader,当前仓库不含该实现;
* 未含下游验证 —— 编辑后请做生成质量回归(输出长度分布 + 准确率);
* MXFP4 重新编码使用与 1017 原生权重一致的约定
  (`exp=ceil(log2(amax/6))`、E2M1 最近网格、低 nibble 先行);已对
  `/data01/sa/DeepSeek-V4.1-Flash-1017` 与
  `...-half-w4a8-1119` 的真实专家 w2 验证:重新编码后 packed/scale
  **字节级 100% 一致**。
