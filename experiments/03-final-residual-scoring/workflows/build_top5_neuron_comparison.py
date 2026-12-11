#!/usr/bin/env python3
import csv
import html
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/remote_a2"))

from ascend_a2_score import QuantizedW2, mxfp4_decode, paired_diff, paired_diff_loose
from elbow_selection import select_cumulative_knee, select_elbow_cutoff

ROOT = Path("/data01/yt/overthinking-runs")
POST_ROOT = ROOT / "20261210-final-resid-postnorm"
PRE_ROOT = ROOT / "20261209-final-resid"
REPORT = POST_ROOT / "rescored-postnorm.json"
STATS_PATH = ROOT / "20261209-remote-a2-ascend/formal/probe_stats.pt"
FINAL_PATH = POST_ROOT / "formal/final_resid.pt"
PRE_SELECTION = (
    PRE_ROOT / "neuron-selection-v2-columns/neuron-selection-final12.json"
)
CHECKPOINT = Path(
    "/data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119"
)
OUT = POST_ROOT / "neuron-selection-top5-v2"
WINDOWS = (96, 128, 160, 192, 256)


def label(layer, expert):
    return f"L{layer}/E{expert:03d}"


def select_v2(scores):
    order = torch.argsort(scores, descending=True)
    ordered = scores[order]
    positive = ordered[ordered > 0]
    transformed = [math.log1p(float(value)) for value in positive]
    stable, elbow_diag = select_elbow_cutoff(transformed, windows=WINDOWS)
    if stable is None:
        raise RuntimeError(f"no stable v2 elbow: {elbow_diag}")
    raw, _ = select_elbow_cutoff([float(value) for value in ordered])
    cumulative, _ = select_cumulative_knee([float(value) for value in ordered])
    breakpoints = [fit["cutoff_rank"] for fit in elbow_diag["fits"]]
    spread = max(breakpoints) - min(breakpoints)
    if spread > 16:
        proposed = 128
    else:
        proposed = math.ceil((2 * stable) / 16) * 16
        proposed = min(128, max(64, proposed))
    columns = order[:proposed]
    positive_total = positive.sum()
    share = float(scores[columns].sum() / positive_total)
    return {
        "order": order,
        "ordered": ordered,
        "positive_neurons": int(positive.numel()),
        "raw_elbow": raw,
        "cumulative_knee": cumulative,
        "log1p_elbows": breakpoints,
        "median_log1p_elbow": int(statistics.median_low(sorted(breakpoints))),
        "breakpoint_spread": spread,
        "proposed_columns": proposed,
        "selected_columns": [int(value) for value in columns],
        "positive_share_at_proposal": share,
    }


def make_svg(row, pre_scores, post_scores):
    width, height = 980, 520
    left, right, top, bottom = 74, 930, 76, 420
    shown = 256
    pre = pre_scores[:shown]
    post = post_scores[:shown]
    ymax = max(max(pre), max(post)) * 1.08

    def x(rank):
        return left + (rank - 1) * (right - left) / (shown - 1)

    def y(value):
        return bottom - value * (bottom - top) / ymax

    def points(values):
        return " ".join(
            f"{x(rank):.2f},{y(value):.2f}"
            for rank, value in enumerate(values, 1)
        )

    pre_cut = row["pre"]["proposed_columns"]
    post_cut = row["post"]["proposed_columns"]
    title = html.escape(row["label"])
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
viewBox="0 0 {width} {height}" role="img">
<style>
.bg{{fill:#fff}}.grid{{stroke:#dedee3;stroke-width:1}}.axis{{fill:#52525b;font:12px system-ui}}
.title{{fill:#171717;font:600 17px system-ui}}.sub{{fill:#52525b;font:12px system-ui}}
.pre{{fill:none;stroke:#74747d;stroke-width:2}}.post{{fill:none;stroke:#087443;stroke-width:2.2}}
.precut{{stroke:#74747d;stroke-width:1.5;stroke-dasharray:5 4}}
.postcut{{stroke:#0f9f5b;stroke-width:1.5;stroke-dasharray:5 4}}
</style>
<rect class="bg" width="{width}" height="{height}"/>
<text class="title" x="34" y="32">{title} · norm 前后神经元正贡献降序</text>
<text class="sub" x="34" y="53">前: q={row['pre']['q']:.3f}, cols={pre_cut}, share={row['pre']['positive_share_at_proposal']*100:.1f}% · 后: q={row['post']['q']:.3f}, cols={post_cut}, share={row['post']['positive_share_at_proposal']*100:.1f}%</text>
"""
    for index in range(5):
        value = ymax * index / 4
        yy = y(value)
        svg += (
            f'<line class="grid" x1="{left}" y1="{yy:.2f}" x2="{right}" y2="{yy:.2f}"/>'
            f'<text class="axis" x="{left-10}" y="{yy+4:.2f}" text-anchor="end">{value:.2g}</text>'
        )
    for rank in (1, 64, 128, 192, 256):
        xx = x(rank)
        svg += (
            f'<line class="grid" x1="{xx:.2f}" y1="{top}" x2="{xx:.2f}" y2="{bottom}"/>'
            f'<text class="axis" x="{xx:.2f}" y="{bottom+22}" text-anchor="middle">{rank}</text>'
        )
    svg += f'<polyline class="pre" points="{points(pre)}"/>'
    svg += f'<polyline class="post" points="{points(post)}"/>'
    for rank, css, caption, offset in (
        (pre_cut, "precut", "norm 前", 15),
        (post_cut, "postcut", "norm 后", 31),
    ):
        xx = x(rank)
        svg += (
            f'<line class="{css}" x1="{xx:.2f}" y1="{top}" x2="{xx:.2f}" y2="{bottom}"/>'
            f'<text class="axis" x="{xx+5:.2f}" y="{top+offset}">{caption} {rank}</text>'
        )
    svg += (
        f'<line class="pre" x1="{right-174}" y1="{bottom+50}" x2="{right-144}" y2="{bottom+50}"/>'
        f'<text class="axis" x="{right-138}" y="{bottom+54}">norm 前</text>'
        f'<line class="post" x1="{right-84}" y1="{bottom+50}" x2="{right-54}" y2="{bottom+50}"/>'
        f'<text class="axis" x="{right-48}" y="{bottom+54}">norm 后</text></svg>'
    )
    return svg


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists")
    OUT.mkdir(parents=True)
    report = json.loads(REPORT.read_text())
    targets = report["selection"]
    if len(targets) != 5:
        raise RuntimeError(f"expected postnorm top5, got {len(targets)}")
    pre_doc = json.loads(PRE_SELECTION.read_text())
    pre_map = {
        (row["layer"], row["expert"]): row for row in pre_doc["experts"]
    }
    stats = torch.load(STATS_PATH, weights_only=False, map_location="cpu", mmap=True)
    final = torch.load(FINAL_PATH, weights_only=False, map_location="cpu")
    ffn_in = torch.stack(
        [
            torch.stack([seq[layer] for layer in range(len(stats["ffn_in"][0]))])
            for seq in stats["ffn_in"]
        ]
    ).float()
    delta_in = paired_diff(ffn_in)
    delta_final = paired_diff(torch.stack(final["final_resid"]).float())
    checkpoint = QuantizedW2(CHECKPOINT)
    rows = []

    for target in targets:
        layer, expert = int(target["layer"]), int(target["key"])
        pre_item = pre_map[(layer, expert)]
        direction = delta_final if layer == 39 else delta_in[layer + 1]
        u = direction / direction.norm()
        activations = [
            (seq.get(layer, {}).get(expert) or {}).get("seg")
            for seq in stats["w2"]
        ]
        da_seg = paired_diff_loose(activations)
        shard = checkpoint.shard_for_layer(layer, [expert])
        with safe_open(shard, framework="pt") as handle:
            weight = mxfp4_decode(
                handle.get_tensor(checkpoint.name(layer, expert, "weight")),
                handle.get_tensor(checkpoint.name(layer, expert, "scale")),
            ).float()
        scores = da_seg * (u @ weight)
        selected = select_v2(scores)
        post_columns = set(selected["selected_columns"])
        pre_columns = set(pre_item["selected_columns"])
        intersection = pre_columns & post_columns
        union = pre_columns | post_columns
        pre_scores = pre_item["ordered_scores_full"]
        post_scores = [float(value) for value in selected["ordered"]]
        row = {
            "label": label(layer, expert),
            "layer": layer,
            "expert": expert,
            "coverage": target["coverage"],
            "pre": {
                "q": float(pre_item["q"]),
                "proposed_columns": int(pre_item["selected_rank"]),
                "selected_columns": pre_item["selected_columns"],
                "positive_share_at_proposal": float(
                    pre_item["selection"]["selected_positive_share"]
                ),
            },
            "post": {
                "q": float(target["q"]),
                **{
                    key: value
                    for key, value in selected.items()
                    if key not in {"order", "ordered"}
                },
                "q_recomputed": float((u @ weight) @ da_seg),
            },
            "comparison": {
                "q_delta": float(target["q"] - pre_item["q"]),
                "column_count_delta": (
                    selected["proposed_columns"] - pre_item["selected_rank"]
                ),
                "intersection": len(intersection),
                "union": len(union),
                "jaccard": len(intersection) / len(union),
                "pre_retained_by_post": len(intersection) / len(pre_columns),
                "post_already_in_pre": len(intersection) / len(post_columns),
                "shared_columns": sorted(intersection),
                "pre_only_columns": sorted(pre_columns - post_columns),
                "post_only_columns": sorted(post_columns - pre_columns),
            },
        }
        plot = f"L{layer:02d}_E{expert:03d}_pre_vs_post.svg"
        (OUT / plot).write_text(make_svg(row, pre_scores, post_scores))
        row["plot"] = plot
        row["post"]["ordered_scores_full"] = post_scores
        rows.append(row)
        print(
            f"{row['label']} q {row['pre']['q']:.3f}->{row['post']['q']:.3f}; "
            f"cols {row['pre']['proposed_columns']}->{row['post']['proposed_columns']}; "
            f"intersection={len(intersection)}, jaccard={row['comparison']['jaccard']:.3f}"
        )

    result = {
        "schema": "postnorm-top5-neuron-comparison-v2",
        "source_report": str(REPORT),
        "pre_selection": str(PRE_SELECTION),
        "stats": str(STATS_PATH),
        "postnorm_final_resid": str(FINAL_PATH),
        "checkpoint": str(CHECKPOINT),
        "direction_rule": report["direction_rule"],
        "v2_rule": {
            "transform": "log1p(positive contribution)",
            "windows": list(WINDOWS),
            "stable_elbow": "median_low breakpoint across windows",
            "unstable_if_spread_gt": 16,
            "buffer": "2x stable elbow",
            "rounding": "round up to 16",
            "bounds": [64, 128],
            "unstable_behavior": "use upper bound 128",
        },
        "experts": rows,
    }
    (OUT / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    with (OUT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "layer", "expert", "complete_pairs", "q_pre", "q_post",
                "q_delta", "cols_pre", "cols_post", "intersection", "union",
                "jaccard", "share_pre", "share_post", "post_log1p_elbows",
                "post_breakpoint_spread", "plot",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["layer"], row["expert"], row["coverage"]["complete_pairs"],
                    row["pre"]["q"], row["post"]["q"],
                    row["comparison"]["q_delta"],
                    row["pre"]["proposed_columns"],
                    row["post"]["proposed_columns"],
                    row["comparison"]["intersection"],
                    row["comparison"]["union"],
                    row["comparison"]["jaccard"],
                    row["pre"]["positive_share_at_proposal"],
                    row["post"]["positive_share_at_proposal"],
                    json.dumps(row["post"]["log1p_elbows"]),
                    row["post"]["breakpoint_spread"], row["plot"],
                ]
            )
    cards = "".join(
        f"""<article><h2>{row['label']}</h2>
<p>q {row['pre']['q']:.3f} → {row['post']['q']:.3f} · columns {row['pre']['proposed_columns']} → {row['post']['proposed_columns']} · Jaccard {row['comparison']['jaccard']:.3f}</p>
<img src="{row['plot']}" alt="{row['label']} norm 前后神经元贡献曲线"></article>"""
        for row in rows
    )
    gallery = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Postnorm top5 neuron comparison</title><style>
body{{margin:24px;background:#f7f7f8;color:#171717;font-family:system-ui,sans-serif}}
h1{{font-size:22px}}p{{color:#52525b}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
article{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px}}h2{{font-size:16px;margin:0 0 4px}}
article p{{font-size:13px;margin:0 0 8px}}img{{display:block;width:100%;height:auto}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}</style>
<h1>Norm 后 Top5 专家神经元 v2 重选</h1>
<p>灰色为 norm 前，绿色为 norm 后；曲线显示前 256 个正贡献神经元。</p>
<main class="grid">{cards}</main></html>"""
    (OUT / "gallery.html").write_text(gallery)
    print(f"OUTPUT {OUT}")


if __name__ == "__main__":
    main()
