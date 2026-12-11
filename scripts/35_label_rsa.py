"""Compare group-wide and per-label RSA from the named, residual distance matrices."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

MODELS = ["llama", "mpnet", "roberta", "clip"]


def correlations(x, y):
    return float(spearmanr(x, y).statistic), float(pearsonr(x, y).statistic)


def style(sheet, widths, first_metric):
    sheet.auto_filter.ref = sheet.dimensions
    sheet.freeze_panes = get_column_letter(first_metric) + "2"
    for col, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(col)].width = width
    for row in sheet.iter_rows(min_row=2, min_col=first_metric):
        for cell in row:
            cell.number_format = "0.0000"
    if first_metric == 6:
        sheet.conditional_formatting.add("F2:M49", ColorScaleRule(
            start_type="num", start_value=-1, start_color="F4AAAA",
            mid_type="num", mid_value=0, mid_color="FFFFFF",
            end_type="num", end_value=1, end_color="82C9A7"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features", type=Path, default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    cli.add_argument("--rdms", type=Path, default=Path("outputs/mvtec_rsa/rsa30"))
    cli.add_argument("--out", type=Path, default=Path("outputs/rsa35"))
    args = cli.parse_args()
    with np.load(args.features, allow_pickle=False) as data:
        labels = data["classes"]
        objects = [sorted(set(data["objects"][data["defects"] == d])) for d in labels]
    multi = np.array([len(group) > 1 for group in objects])
    if len(labels) != 48 or multi.sum() != 14 or not all(objects):
        raise ValueError("Expected 34 single-object and 14 multi-object labels.")
    book = Workbook()
    guide = book.active
    guide.title = "阅读说明"
    for line in [
        "MVTec AD · 按缺陷标签分析图文结构",
        "输入为同一批 48 类的 visual_res 与 named_res 距离矩阵（带物体名称，双残差）。",
        "逐标签_组内：每个标签只与本组其余标签比较，分别有 33 或 13 个距离。",
        "逐标签_全部：每个标签都与剩余 47 个标签比较。",
        "整体与分组：取对应子矩阵上三角，不含对角线；组间取 34×14 个不重复距离。",
        "ρ 为 Spearman 排名相关；r 为 Pearson 线性相关。逐行结果共享缺陷对，用于描述。",
        "示例：筛选 hole，可比较它与组内标签以及与全部其他标签的关系。"
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 112
    summary = book.create_sheet("整体与分组")
    summary.append(["模型", "范围", "缺陷对数", "Spearman ρ", "Pearson r"])
    i, j = np.triu_indices(len(labels), 1)
    partitions = [
        ("全部", np.ones_like(i, dtype=bool)),
        ("单物体组", ~multi[i] & ~multi[j]),
        ("多物体组", multi[i] & multi[j]),
        ("单组与多组之间", multi[i] != multi[j])
    ]
    visual = None
    texts = {}
    for model in MODELS:
        with np.load(args.rdms / model / "rdms.npz", allow_pickle=False) as archive:
            if not np.array_equal(labels, archive["labels"]):
                raise ValueError(f"Label order mismatch for {model}")
            if visual is None:
                visual = archive["visual_res"]
            if not np.allclose(visual, archive["visual_res"]):
                raise ValueError(f"Different visual matrices for {model}")
            texts[model] = archive["named_res"]
        for name, keep in partitions:
            idx = i[keep], j[keep]
            summary.append([model, name, int(keep.sum()), *correlations(visual[idx], texts[model][idx])])
    style(summary, [16, 24, 16, 19, 19], 4)
    for title, within in [("逐标签_组内", True), ("逐标签_全部", False)]:
        sheet = book.create_sheet(title)
        header = ["缺陷标签", "组别", "涉及物体数", "涉及物体", "比较距离数"]
        sheet.append(header + [f"{model} {stat}" for model in MODELS for stat in ("ρ", "r")])
        for k, label in enumerate(labels):
            keep = np.arange(len(labels)) != k
            if within:
                keep &= multi == multi[k]
            group = "多物体组" if multi[k] else "单物体组"
            row = [str(label), group, len(objects[k]), ", ".join(objects[k]), int(keep.sum())]
            for model in MODELS:
                row.extend(correlations(visual[k, keep], texts[model][k, keep]))
            sheet.append(row)
        style(sheet, [26, 16, 16, 75, 17] + [15] * 8, 6)
    for sheet in book:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1D4066")
        sheet.row_dimensions[1].height = 24
    args.out.mkdir(parents=True, exist_ok=True)
    book.save(args.out / "mvtec48_label_rsa.xlsx")


if __name__ == "__main__":
    main()
