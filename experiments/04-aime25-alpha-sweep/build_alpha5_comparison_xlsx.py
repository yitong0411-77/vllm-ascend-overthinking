#!/usr/bin/env python3
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo

RUN = Path("/data01/yt/overthinking-runs/20261209-final-resid-aime-sweep")
PRIOR = Path("/data01/yt/overthinking-runs/20261209-a2-edit-aime/collections")
OUT = RUN / "alpha5-aime90-token-comparison.xlsx"
SOURCES = {
    "native": [RUN / "collections/native", PRIOR / "native-bf16-seed7001"],
    "w4a8": [
        RUN / "collections/w4a8",
        PRIOR / "quant-before-seed7001",
        PRIOR / "quant-before-seed7002-7003",
    ],
    "alpha5": [RUN / "collections/alpha5"],
}

HEADER_FILL = PatternFill("solid", fgColor="263238")
HEADER_FONT = Font(name="Arial", bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Arial", bold=True, size=16, color="FFFFFF")
TITLE_FILL = PatternFill("solid", fgColor="174A5B")
ZEBRA = PatternFill("solid", fgColor="F7F9FC")
GREEN = PatternFill("solid", fgColor="E7F5EC")
RED = PatternFill("solid", fgColor="FDECEC")
AMBER = PatternFill("solid", fgColor="FFF5D6")
LIGHT_BLUE = PatternFill("solid", fgColor="EAF2FF")
SIDE = Side(style="thin", color="D9DEE7")
BORDER = Border(bottom=SIDE)


def record(model, question, seed):
    name = f"question-{question}-seed-{seed}.json"
    found = [directory / name for directory in SOURCES[model] if (directory / name).exists()]
    if len(found) != 1:
        raise RuntimeError(f"{model} Q{question} seed{seed}: found {found}")
    return json.loads(found[0].read_text()), str(found[0])


def style_header(ws, row, start, end):
    for col in range(start, end + 1):
        cell = ws.cell(row, col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def style_rows(ws, first, last, max_col):
    for row in range(first, last + 1):
        for col in range(1, max_col + 1):
            cell = ws.cell(row, col)
            cell.font = Font(name="Arial", size=10)
            cell.border = BORDER
            if row % 2 == 0:
                cell.fill = ZEBRA
            cell.alignment = Alignment(vertical="center")


def build():
    wb = Workbook()
    detail = wb.active
    detail.title = "90次配对"
    detail.merge_cells("A1:Q1")
    detail["A1"] = "AIME25 alpha=5：原生 / 未编辑 W4A8 / 编辑后 90 次配对"
    detail["A1"].font = TITLE_FONT
    detail["A1"].fill = TITLE_FILL
    detail["A1"].alignment = Alignment(horizontal="left", vertical="center")
    detail.row_dimensions[1].height = 28
    detail.merge_cells("A2:Q2")
    detail["A2"] = (
        "30题 × seeds 7001/7002/7003；Δtoken < 0 表示 alpha5 更短。"
        "方向列将绝对差 ≤100 token 标记为波动。"
    )
    detail["A2"].font = Font(name="Arial", italic=True, color="52525B")
    headers = [
        "question_id", "AIME序号", "seed", "subset", "标准答案",
        "原生token", "原生正确", "W4A8 token", "W4A8正确",
        "alpha5 token", "alpha5正确", "alpha5-原生 Δtoken",
        "alpha5-原生 Δ%", "对原生方向", "alpha5-W4A8 Δtoken",
        "alpha5-W4A8 Δ%", "对W4A8方向",
    ]
    for col, value in enumerate(headers, 1):
        detail.cell(4, col, value)
    style_header(detail, 4, 1, len(headers))
    detail.row_dimensions[4].height = 36

    row = 5
    source_rows = []
    for question in range(30):
        for seed in (7001, 7002, 7003):
            native, native_path = record("native", question, seed)
            w4a8, w4a8_path = record("w4a8", question, seed)
            alpha5, alpha5_path = record("alpha5", question, seed)
            identity = alpha5["identity"]
            nm, wm, am = native["metrics"], w4a8["metrics"], alpha5["metrics"]
            detail.cell(row, 1, question)
            detail.cell(row, 2, f"=A{row}+1")
            detail.cell(row, 3, seed)
            detail.cell(row, 4, identity.get("subset", ""))
            detail.cell(row, 5, identity["expected_answer"])
            detail.cell(row, 6, nm["completion_tokens"])
            detail.cell(row, 7, "正确" if nm["correct"] else "错误")
            detail.cell(row, 8, wm["completion_tokens"])
            detail.cell(row, 9, "正确" if wm["correct"] else "错误")
            detail.cell(row, 10, am["completion_tokens"])
            detail.cell(row, 11, "正确" if am["correct"] else "错误")
            detail.cell(row, 12, f"=J{row}-F{row}")
            detail.cell(row, 13, f'=IFERROR(L{row}/F{row},"")')
            detail.cell(
                row, 14,
                f'=IF(ABS(L{row})<=100,"±100波动",IF(L{row}<0,"减少","增加"))',
            )
            detail.cell(row, 15, f"=J{row}-H{row}")
            detail.cell(row, 16, f'=IFERROR(O{row}/H{row},"")')
            detail.cell(
                row, 17,
                f'=IF(ABS(O{row})<=100,"±100波动",IF(O{row}<0,"减少","增加"))',
            )
            source_rows.append((question, seed, native_path, w4a8_path, alpha5_path))
            row += 1
    last = row - 1
    style_rows(detail, 5, last, len(headers))
    detail.freeze_panes = "F5"
    detail.auto_filter.ref = f"A4:Q{last}"
    table = Table(displayName="AIME90Comparison", ref=f"A4:Q{last}")
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showFirstColumn=False,
        showLastColumn=False, showRowStripes=True, showColumnStripes=False,
    )
    detail.add_table(table)
    for col in ("M", "P"):
        for cell in detail[col][4:last]:
            cell.number_format = "0.0%;(0.0%);-"
    for col in ("F", "H", "J", "L", "O"):
        for cell in detail[col][4:last]:
            cell.number_format = "#,##0;[Red]-#,##0;-"
    for col in ("L", "O"):
        detail.conditional_formatting.add(
            f"{col}5:{col}{last}", CellIsRule(operator="lessThan", formula=["-100"], fill=GREEN)
        )
        detail.conditional_formatting.add(
            f"{col}5:{col}{last}", CellIsRule(operator="greaterThan", formula=["100"], fill=RED)
        )
        detail.conditional_formatting.add(
            f"{col}5:{col}{last}",
            FormulaRule(formula=[f"ABS({col}5)<=100"], fill=AMBER),
        )
    for col in ("G", "I", "K"):
        detail.conditional_formatting.add(
            f"{col}5:{col}{last}", CellIsRule(operator="equal", formula=['"错误"'], fill=RED)
        )
    widths = {
        "A": 12, "B": 11, "C": 10, "D": 12, "E": 12, "F": 13, "G": 11,
        "H": 14, "I": 12, "J": 14, "K": 12, "L": 19, "M": 17, "N": 14,
        "O": 20, "P": 18, "Q": 14,
    }
    for col, width in widths.items():
        detail.column_dimensions[col].width = width

    summary = wb.create_sheet("逐题均值")
    summary.merge_cells("A1:K1")
    summary["A1"] = "按题汇总三个 seed"
    summary["A1"].font = TITLE_FONT
    summary["A1"].fill = TITLE_FILL
    summary["A1"].alignment = Alignment(horizontal="left")
    summary_headers = [
        "question_id", "AIME序号", "原生平均token", "W4A8平均token",
        "alpha5平均token", "alpha5-原生", "alpha5-W4A8",
        "对原生减少seed数", "对原生增加seed数",
        "对W4A8减少seed数", "对W4A8增加seed数",
    ]
    for col, value in enumerate(summary_headers, 1):
        summary.cell(3, col, value)
    style_header(summary, 3, 1, len(summary_headers))
    for index in range(30):
        r = index + 4
        summary.cell(r, 1, index)
        summary.cell(r, 2, f"=A{r}+1")
        summary.cell(r, 3, f'=AVERAGEIF(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$F$5:$F$94)')
        summary.cell(r, 4, f'=AVERAGEIF(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$H$5:$H$94)')
        summary.cell(r, 5, f'=AVERAGEIF(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$J$5:$J$94)')
        summary.cell(r, 6, f"=E{r}-C{r}")
        summary.cell(r, 7, f"=E{r}-D{r}")
        summary.cell(r, 8, f'=COUNTIFS(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$L$5:$L$94,"<-100")')
        summary.cell(r, 9, f'=COUNTIFS(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$L$5:$L$94,">100")')
        summary.cell(r, 10, f'=COUNTIFS(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$O$5:$O$94,"<-100")')
        summary.cell(r, 11, f'=COUNTIFS(\'90次配对\'!$A$5:$A$94,A{r},\'90次配对\'!$O$5:$O$94,">100")')
    style_rows(summary, 4, 33, len(summary_headers))
    summary.freeze_panes = "C4"
    summary.auto_filter.ref = "A3:K33"
    for col in ("C", "D", "E", "F", "G"):
        for cell in summary[col][3:33]:
            cell.number_format = "#,##0;[Red]-#,##0;-"
    for col in ("F", "G"):
        summary.conditional_formatting.add(
            f"{col}4:{col}33", CellIsRule(operator="lessThan", formula=["-100"], fill=GREEN)
        )
        summary.conditional_formatting.add(
            f"{col}4:{col}33", CellIsRule(operator="greaterThan", formula=["100"], fill=RED)
        )
    for col, width in zip("ABCDEFGHIJK", (12, 11, 16, 17, 17, 16, 17, 18, 18, 19, 19)):
        summary.column_dimensions[col].width = width

    notes = wb.create_sheet("说明")
    notes.column_dimensions["A"].width = 25
    notes.column_dimensions["B"].width = 105
    notes.append(["项目", "内容"])
    style_header(notes, 1, 1, 2)
    items = [
        ("数据集", "AIME25，30题 × 3 seeds = 90次生成/权重"),
        ("Seeds", "7001, 7002, 7003"),
        ("生成参数", "temperature=1, top_p=1, max_tokens=131072, n=1"),
        ("原生权重", "/data01/sa/DeepSeek-V4.1-Flash-1017"),
        ("未编辑权重", "/data01/sa/DeepSeek-V4.1-Flash-1017-woa-wqb-half-w4a8-1119"),
        ("编辑后权重", "/data01/yt/overthinking-runs/20261209-final-resid/edited-v2-alpha05"),
        ("token口径", "completion_tokens，包含 reasoning 与最终答案"),
        ("方向口径", "Δtoken = alpha5 - baseline；负数表示编辑后更短"),
        ("波动口径", "表中仅将绝对差 ≤100 token 标记为波动；可直接按原始差值重新筛选"),
        ("重要限制", "全量30题包含参与编辑的4道探针题，不能单独作为纯留出泛化结论"),
        ("主报告", str(RUN / "report.json")),
    ]
    for item in items:
        notes.append(item)
    style_rows(notes, 2, notes.max_row, 2)
    notes["B11"].comment = Comment("逐题 JSON 的实际来源可能位于本轮目录或已校验的上一轮复用目录。", "TRAE")
    for row in notes.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    notes.freeze_panes = "A2"

    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.outlinePr.summaryBelow = True
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = "auto"
    wb.save(OUT)
    return source_rows


if __name__ == "__main__":
    rows = build()
    check = load_workbook(OUT, data_only=False)
    assert check["90次配对"].max_row == 94
    assert check["逐题均值"].max_row == 33
    assert len(rows) == 90
    print(OUT)
