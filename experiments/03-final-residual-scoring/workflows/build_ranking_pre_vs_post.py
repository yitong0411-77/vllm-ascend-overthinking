#!/usr/bin/env python3
"""重建 postnorm 聊天中内联渲染但未落盘的「Norm 前/后前64名专家排名」图。

数据来源（均为已冻结 JSON，不重新计算）：
- norm 前：20261209-final-resid/rescored-final-resid.json 的 top_ranked（knee 12）
- norm 后：本目录 rescored-postnorm.json 的 top_ranked（knee 5）
输出：plots/ranking_pre_vs_post_norm.svg
"""
import json
from pathlib import Path

ROOT = Path("/data01/yt/overthinking-runs")
PRE = ROOT / "20261209-final-resid/rescored-final-resid.json"
POST = ROOT / "20261210-final-resid-postnorm/rescored-postnorm.json"
OUT = ROOT / "20261210-final-resid-postnorm/plots/ranking_pre_vs_post_norm.svg"

DARK = "#02743B"      # norm 前
LIGHT = "#85FABF"     # norm 后
INK = "#171717"
MUTED = "#52525B"
GRID = "#E4E4E7"
CONNECTOR = "#C7C7CC"

pre = json.load(open(PRE))
post = json.load(open(POST))
pre_q = [float(t["q"]) for t in pre["top_ranked"][:64]]
post_q = [float(t["q"]) for t in post["top_ranked"][:64]]
# pre 文件中 baseline_elbow=18 指更早期远端 A2 口径；本图的 norm 前拐点是其 rescored_elbow=12
old_knee = int(pre["counts"]["rescored_elbow"])
new_knee = int(post["counts"]["rescored_elbow"])

# 底部对比面板：原前12（深/浅点都有）+ 新排名替换项（仅浅点）
old12 = [(t["layer"], t["key"]) for t in pre["selection"]]
tracked = {
    (t["layer"], t["expert"]): (float(t["q_baseline"]), float(t["q_rescored"]))
    for t in post["tracked_baseline_targets"]
}
new_top64 = {(t["layer"], t["key"]): float(t["q"]) for t in post["top_ranked"]}
rows = list(old12)
for (layer, expert) in [(38, 239), (36, 53)]:
    if (layer, expert) not in rows:
        rows.append((layer, expert))

W, H = 1180, 1060
p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">']
p.append(f'<rect width="{W}" height="{H}" fill="#F7F7F8"/>')
p.append(f'<text x="40" y="48" font-size="27" font-weight="700" fill="{INK}">Norm 前后：前 64 名专家排名</text>')
p.append(f'<text x="40" y="82" font-size="15" fill="{MUTED}">q 值排序 · final-residual 方向版本对比（数据源：rescored-final-resid.json / rescored-postnorm.json）</text>')
p.append(f'<rect x="906" y="34" width="16" height="16" rx="3" fill="{DARK}"/><text x="930" y="47" font-size="15" fill="{INK}">norm 前</text>')
p.append(f'<rect x="1016" y="34" width="16" height="16" rx="3" fill="{LIGHT}"/><text x="1040" y="47" font-size="15" fill="{INK}">norm 后</text>')

# ---------- 面板 1：排名曲线 ----------
x0, y0, pw, ph = 110, 140, 1000, 330
qmax = 100.0

def yq(v):
    return y0 + ph - min(v, qmax) / qmax * ph

def xr(rank):  # rank 1..64
    return x0 + (rank - 1) / 63 * pw

for v in (0, 25, 50, 75, 100):
    y = yq(v)
    p.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
    p.append(f'<text x="{x0-12}" y="{y+5:.1f}" font-size="14" fill="{MUTED}" text-anchor="end">{v}</text>')
for rank in (1, 12, 24, 36, 48, 64):
    p.append(f'<text x="{xr(rank):.1f}" y="{y0+ph+26}" font-size="14" fill="{MUTED}" text-anchor="middle">{rank}</text>')
p.append(f'<text x="{x0+pw/2}" y="{y0+ph+56}" font-size="15" fill="{MUTED}" text-anchor="middle">rank</text>')
p.append(f'<text x="56" y="{y0+ph/2}" font-size="15" fill="{MUTED}" text-anchor="middle" transform="rotate(-90 56 {y0+ph/2})">q</text>')

# knee 竖线
p.append(f'<line x1="{xr(old_knee):.1f}" y1="{y0-10}" x2="{xr(old_knee):.1f}" y2="{y0+ph}" stroke="{DARK}" stroke-width="1.4" stroke-dasharray="7 5"/>')
p.append(f'<text x="{xr(old_knee)+8:.1f}" y="{y0+8}" font-size="14" fill="{DARK}">old knee · {old_knee}</text>')
p.append(f'<line x1="{xr(new_knee):.1f}" y1="{y0-10}" x2="{xr(new_knee):.1f}" y2="{y0+ph}" stroke="{LIGHT}" stroke-width="1.6" stroke-dasharray="7 5"/>')
p.append(f'<text x="{xr(new_knee)+8:.1f}" y="{y0+30}" font-size="14" fill="#3FAE72">new knee · {new_knee}</text>')

def polyline(values, color, dash):
    pts = " ".join(f"{xr(i+1):.1f},{yq(v):.1f}" for i, v in enumerate(values))
    p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>')
    for i, v in enumerate(values):
        p.append(f'<circle cx="{xr(i+1):.1f}" cy="{yq(v):.1f}" r="4.5" fill="{color}"/>')

polyline(pre_q, DARK, "none")
polyline(post_q, LIGHT, "5 4")
p.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{INK}" stroke-width="1.2"/>')

# ---------- 面板 2：共同候选及替换项 ----------
panel_top = 560
p.append(f'<text x="40" y="{panel_top}" font-size="21" font-weight="700" fill="{INK}">原前 12 与新排名前 12 的共同候选及替换项</text>')
bx0, bw2 = 300, 760
row_h = 32
rtop = panel_top + 34
for v in (0, 25, 50, 75, 100):
    x = bx0 + v / 100 * bw2
    p.append(f'<line x1="{x:.1f}" y1="{rtop-14}" x2="{x:.1f}" y2="{rtop+len(rows)*row_h-10}" stroke="{GRID}" stroke-width="1"/>')
    p.append(f'<text x="{x:.1f}" y="{rtop-22}" font-size="14" fill="{MUTED}" text-anchor="middle">{v}</text>')
p.append(f'<text x="{bx0+bw2/2}" y="{rtop+len(rows)*row_h+18}" font-size="15" fill="{MUTED}" text-anchor="middle">q</text>')

def xq(v):
    return bx0 + min(v, 100) / 100 * bw2

for i, (layer, expert) in enumerate(rows):
    y = rtop + i * row_h
    label = f"L{layer:02d}/E{expert:03d}"
    p.append(f'<text x="280" y="{y+5}" font-size="15" fill="{INK}" text-anchor="end">{label}</text>')
    if (layer, expert) in tracked:  # 原前12成员：norm 前/后两个点
        qo, qn = tracked[(layer, expert)]
        p.append(f'<line x1="{xq(qo):.1f}" y1="{y}" x2="{xq(qn):.1f}" y2="{y}" stroke="{CONNECTOR}" stroke-width="2.5"/>')
        p.append(f'<circle cx="{xq(qo):.1f}" cy="{y}" r="6" fill="{DARK}"/>')
        p.append(f'<circle cx="{xq(qn):.1f}" cy="{y}" r="6.5" fill="{LIGHT}"/>')
    else:  # 新排名替换项：只有 norm 后点
        qn = new_top64[(layer, expert)]
        p.append(f'<circle cx="{xq(qn):.1f}" cy="{y}" r="6.5" fill="{LIGHT}"/>')

p.append('</svg>')
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(p), encoding="utf-8")
print("written", OUT, OUT.stat().st_size, "bytes;", len(rows), "panel-2 rows")
