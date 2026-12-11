# GPQA Diamond：post-final-RMSNorm alpha 扫描

更新时间：2026-12-11T02:28:38+00:00；阶段：waiting_for_npus。

## 固定口径

- 数据集：GPQA Diamond 全量 198 题。
- Seeds：7001、7002、7003。
- 每个编辑权重：594 条，64 并发。
- Alpha：0.25、0.5、0.75、1、2、3、4、5、6。
- 未编辑 W4A8：复用 `20261210-gpqa-diamond-alpha5-64x3` 的 594 条，不重新生成。
- 请求、选项顺序、图模式、投机解码与已有正式 GPQA 完全一致。
- 不开启 profiling。
- 每个 alpha 使用独立 post-final-RMSNorm 编辑权重，不跨权重复用生成结果。

## 权重重建输入

`build_weights.py` 使用仓库内编辑器、重打分结果和冻结列清单。两个可重新生成的
张量由 `.gitignore` 排除，运行前放到 `inputs/probe_stats_compact.pt` 和
`inputs/final_resid.pt`；也可用 `OVERTHINKING_POSTNORM_INPUTS` 指向其所在目录。
基础 checkpoint 可通过 `OVERTHINKING_BASE_CHECKPOINT` 覆盖。

## 当前进度

- [x] 核对 norm 后方向、5 个专家和对应神经元列
- [x] 完成离线量化 alpha sweep
- [x] 生成并校验 9 个编辑权重
- [ ] 启动 NPU 资源等待
- [ ] alpha=0.25：0/594
- [ ] alpha=0.5：0/594
- [ ] alpha=0.75：0/594
- [ ] alpha=1：0/594
- [ ] alpha=2：0/594
- [ ] alpha=3：0/594
- [ ] alpha=4：0/594
- [ ] alpha=5：0/594
- [ ] alpha=6：0/594
- [ ] 生成逐 seed、逐题配对报告

当前 NPU 被 `/data01/lzx/.../seedance...` 占用。只等待，不终止外部任务。
