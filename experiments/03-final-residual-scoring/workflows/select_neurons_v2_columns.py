#!/usr/bin/env python3
import html
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/remote_a2"))
sys.path.insert(0, str(REPO / "src/local_p50c"))

from ascend_a2_score import (  # noqa: E402
    QuantizedW2,
    mxfp4_decode,
    paired_diff,
    paired_diff_loose,
)
from p50c_apply import select_neuron_columns  # noqa: E402

REPORT = Path(
    "/data01/yt/overthinking-runs/20261209-final-resid/"
    "rescored-final-resid.json"
)
STATS_PATH = Path(
    "/data01/yt/overthinking-runs/20261209-remote-a2-ascend/"
    "formal/probe_stats.pt"
)
FINAL_PATH = Path(
    "/data01/yt/overthinking-runs/20261209-final-resid/formal/final_resid.pt"
)
CHECKPOINT = Path(
    "/data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119"
)
OUT = Path(
    "/data01/yt/overthinking-runs/20261209-final-resid/"
    "neuron-selection-v2-columns"
)
PROPOSAL_PATH = Path(
    "/data01/yt/overthinking-runs/20261209-final-resid/"
    "neuron-selection-proposal-v2/proposal-v2.json"
)


def label(layer, expert):
    return f"L{layer}/E{expert:03d}"


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    return str(value)


def make_svg(item, ordered_scores, cutoff, raw_cutoff, cumulative_cutoff):
    width, height = 960, 500
    left, right, top, bottom = 72, 914, 68, 410
    n = len(ordered_scores)
    ymax = max(ordered_scores[0], 1.0) * 1.08
    ymin = min(0.0, min(ordered_scores)) * 1.08

    def x(rank):
        return left + (rank - 1) * (right - left) / max(n - 1, 1)

    def y(value):
        if ymax == ymin:
            return (top + bottom) / 2
        return bottom - (value - ymin) * (bottom - top) / (ymax - ymin)

    points = " ".join(
        f"{x(i + 1):.2f},{y(value):.2f}"
        for i, value in enumerate(ordered_scores)
    )
    ticks = [ymin + (ymax - ymin) * i / 4 for i in range(5)]
    safe_name = html.escape(label(item["layer"], item["expert"]))
    selected_share = item["selection"]["selected_positive_share"] * 100
    svg = [
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}"
        height="{height}" viewBox="0 0 {width} {height}"
        role="img" aria-labelledby="title desc">
        <style>
        :root {{
          --surface:#F7F7F8; --surface-muted:#EFEFF2; --text:#171717;
          --text-muted:#52525B; --border:rgba(23,23,23,.14);
          --brand:#0FDC78; --brand-soft:#E5FFF2;
          --series:#02743B;
        }}
        :root[data-widget-theme="dark"] {{
          --surface:#171717; --surface-muted:#262626; --text:#F5F5F5;
          --text-muted:#A1A1AA; --border:rgba(229,229,229,.18);
          --brand:#32F08C; --brand-soft:#004D26; --series:#32F08C;
        }}
        .bg {{ fill:var(--surface); }} .grid {{ stroke:var(--border); stroke-width:1; }}
        .title {{ fill:var(--text); font:600 16px system-ui,sans-serif; }}
        .label {{ fill:var(--text); font:13px system-ui,sans-serif; }}
        .caption {{ fill:var(--text-muted); font:12px system-ui,sans-serif; }}
        .curve {{ fill:none; stroke:var(--series); stroke-width:2;
                  stroke-linejoin:round; stroke-linecap:round; }}
        .selected {{ fill:var(--brand-soft); opacity:.68; }}
        .cutoff {{ stroke:var(--brand); stroke-width:1.5; stroke-dasharray:6 5; }}
        </style>
        <title id="title">{safe_name} 神经元贡献曲线</title>
        <desc id="desc">按正向贡献降序排列，显示选列拐点和累计贡献拐点。</desc>
        <rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>
        <text class="title" x="36" y="34">{safe_name} · 神经元贡献降序</text>
        <text class="caption" x="36" y="54">
          selected={cutoff} / 2304 · positive share={selected_share:.1f}%
        </text>""",
    ]
    if cutoff > 0:
        x0 = x(1)
        x1 = x(min(cutoff, n))
        svg.append(
            f'<rect class="selected" x="{x0:.2f}" y="{top}" '
            f'width="{max(x1-x0, 1):.2f}" height="{bottom-top}"/>'
        )
    for tick in ticks:
        yy = y(tick)
        svg.append(
            f'<line class="grid" x1="{left}" y1="{yy:.2f}" '
            f'x2="{right}" y2="{yy:.2f}"/>'
            f'<text class="caption" x="{left-10}" y="{yy+4:.2f}" '
            f'text-anchor="end">{tick:.2g}</text>'
        )
    svg.append(f'<polyline class="curve" points="{points}"/>')
    for rank, name, color in (
        (raw_cutoff, "raw elbow", "var(--brand)"),
        (cumulative_cutoff, "cumulative knee", "var(--series)"),
        (cutoff, "selected cutoff", "var(--brand)"),
    ):
        if rank is None or rank < 1 or rank > n:
            continue
        xx = x(rank)
        svg.append(
            f'<line class="cutoff" x1="{xx:.2f}" y1="{top}" '
            f'x2="{xx:.2f}" y2="{bottom}"/>'
            f'<text class="caption" x="{xx+5:.2f}" y="{top+16}">'
            f'{html.escape(name)} {rank}</text>'
        )
    for rank in sorted({1, cutoff, n}):
        if rank < 1 or rank > n:
            continue
        xx = x(rank)
        svg.append(
            f'<line class="grid" x1="{xx:.2f}" y1="{bottom}" '
            f'x2="{xx:.2f}" y2="{bottom+5}"/>'
            f'<text class="caption" x="{xx:.2f}" y="{bottom+22}" '
            f'text-anchor="middle">{rank}</text>'
        )
    svg.append(
        f'<text class="caption" x="{right}" y="{bottom+44}" '
        f'text-anchor="end">shown top {n} of 2304 neurons</text></svg>'
    )
    return "".join(svg)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    report = json.loads(REPORT.read_text())
    proposal = json.loads(PROPOSAL_PATH.read_text())
    proposal_map = {
        (row["layer"], row["expert"]): row
        for row in proposal["experts"]
    }
    stats = torch.load(
        STATS_PATH, weights_only=False, map_location="cpu", mmap=True
    )
    final = torch.load(FINAL_PATH, weights_only=False, map_location="cpu")

    ffn_in = torch.stack(
        [
            torch.stack([seq[layer] for layer in range(len(stats["ffn_in"][0]))])
            for seq in stats["ffn_in"]
        ]
    ).float()
    delta_in = paired_diff(ffn_in)
    final_resid = torch.stack(final["final_resid"]).float()
    delta_final = paired_diff(final_resid)

    checkpoint = QuantizedW2(CHECKPOINT)
    results = []
    for target in report["selection"]:
        layer = int(target["layer"])
        expert = int(target["key"])
        direction = delta_final if layer == 39 else delta_in[layer + 1]
        u = direction / direction.norm()
        rows = [
            (seq.get(layer, {}).get(expert) or {}).get("seg")
            for seq in stats["w2"]
        ]
        da_seg = paired_diff_loose(rows)
        shard = checkpoint.shard_for_layer(layer, [expert])
        with safe_open(shard, framework="pt") as handle:
            weight = mxfp4_decode(
                handle.get_tensor(
                    checkpoint.name(layer, expert, "weight")
                ),
                handle.get_tensor(
                    checkpoint.name(layer, expert, "scale")
                ),
            ).float()
        proj = u @ weight
        scores = da_seg * proj
        ordered_indices = torch.argsort(scores, descending=True)
        ordered_scores = scores[ordered_indices].tolist()
        proposal_row = proposal_map[(layer, expert)]
        raw_cutoff = proposal_row["raw_elbow"]
        cumulative_cutoff = proposal_row["cumulative_knee"]
        cutoff = proposal_row["proposed_columns"]
        columns = ordered_indices[:cutoff]
        positive_total = scores[scores > 0].sum()
        diagnostics = {
            "method": proposal["rule"],
            "status": "selected",
            "cutoff_rank": cutoff,
            "raw_elbow": raw_cutoff,
            "cumulative_knee": cumulative_cutoff,
            "log1p_elbows": proposal_row["log1p_elbows"],
            "median_log1p_elbow": proposal_row["median_log1p_elbow"],
            "breakpoint_spread": proposal_row["breakpoint_spread"],
            "selected_positive_share": float(
                scores[columns].sum() / positive_total
            ),
            "selected_columns": [int(column) for column in columns],
        }
        show_n = min(scores.numel(), max(cutoff + 64, 160))
        item = {
            "layer": layer,
            "expert": expert,
            "name": target["name"],
            "q": target["q"],
            "q_recomputed": float((u @ weight) @ da_seg),
            "direction": (
                "normalize(paired_diff(pre_final_norm_residual))"
                if layer == 39
                else "normalize(paired_diff(ffn_in)[layer+1])"
            ),
            "coverage": target["coverage"],
            "total_neurons": int(scores.numel()),
            "selection": jsonable(diagnostics),
            "raw_elbow_rank": raw_cutoff,
            "cumulative_knee_rank": cumulative_cutoff,
            "selected_rank": cutoff,
            "shown_rank": show_n,
            "selected_columns": [int(x) for x in columns.tolist()],
        }
        svg = make_svg(
            item,
            ordered_scores[:show_n],
            cutoff,
            raw_cutoff,
            cumulative_cutoff,
        )
        filename = f"L{layer:02d}_E{expert:03d}_neuron_curve.svg"
        (OUT / filename).write_text(svg)
        item["plot"] = filename
        item["ordered_scores_shown"] = [
            float(x) for x in ordered_scores[:show_n]
        ]
        item["ordered_scores_full"] = [
            float(x) for x in ordered_scores
        ]
        results.append(item)
        print(
            f'{label(layer, expert)} q={target["q"]:.3f} '
            f'raw={raw_cutoff} cumulative={cumulative_cutoff} '
            f'selected={cutoff} shown={show_n}'
        )

    summary = {
        "schema": "final-resid-neuron-selection-v2",
        "source_report": str(REPORT),
        "stats": str(STATS_PATH),
        "final_resid": str(FINAL_PATH),
        "checkpoint": str(CHECKPOINT),
        "direction_rule": {
            "layers_0_to_38": "normalize(paired_diff(ffn_in)[l+1])",
            "layer_39": "normalize(paired_diff(pre_final_norm_residual))",
        },
        "selection_method": (
            "positive contribution descending + raw elbow gate + "
            "cumulative contribution knee"
        ),
        "experts": results,
    }
    (OUT / "neuron-selection-final12.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    with (OUT / "neuron-selection-final12.csv").open("w") as handle:
        handle.write(
            "layer,expert,q,q_recomputed,raw_elbow_rank,"
            "cumulative_knee_rank,selected_rank,shown_rank,"
            "selected_positive_share,plot\n"
        )
        for item in results:
            share = item["selection"]["selected_positive_share"]
            handle.write(
                f'{item["layer"]},{item["expert"]},{item["q"]:.8f},'
                f'{item["q_recomputed"]:.8f},{item["raw_elbow_rank"]},'
                f'{item["cumulative_knee_rank"]},{item["selected_rank"]},'
                f'{item["shown_rank"]},{share:.8f},{item["plot"]}\n'
            )

    cards = []
    for item in results:
        cards.append(
            f"""<article><h2>{label(item["layer"], item["expert"])}</h2>
            <p>q={item["q"]:.3f} · selected={item["selected_rank"]} /
            {item["total_neurons"]} · positive share=
            {item["selection"]["selected_positive_share"]*100:.1f}%</p>
            <img src="{item["plot"]}" alt="{label(item["layer"], item["expert"])} 神经元贡献曲线"></article>"""
        )
    gallery = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <title>Final residual neuron selection</title>
    <style>
    body{{margin:24px;background:#f7f7f8;color:#171717;font-family:system-ui,sans-serif}}
    h1{{font-size:20px}} .grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
    article{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px}}
    h2{{font-size:16px;margin:0 0 4px}} p{{font-size:13px;color:#52525b;margin:0 0 8px}}
    img{{display:block;width:100%;height:auto}}
    @media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
    </style><h1>Final-residual neuron selection · 12 experts</h1>
    <p>Contribution scores are sorted descending. The plotted window stops after the selected knee plus 64 neurons.</p>
    <main class="grid">{''.join(cards)}</main></html>"""
    (OUT / "neuron-selection-gallery.html").write_text(gallery)
    print("OUTPUT", OUT)


if __name__ == "__main__":
    main()
