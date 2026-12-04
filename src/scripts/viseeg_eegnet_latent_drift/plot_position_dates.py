"""Overlay three dates within each true stimulus position on the common source PCA."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import pandas as pd

from .common import C, CN, OUT
from .plot_daily_correctness import read_trials


METHODS = {
    "Frozen": ("Frozen EEGNet", "未校正"),
    "Moments": ("Moments", "逐通道归一化"),
    f"S1_seed{C['main_adapter_seed']}": ("输入 AER", f"S1 · seed {C['main_adapter_seed']}"),
}
DATE_COLORS = ("#3658a7", "#cf791b", "#008575")


def draw(trials, counts, bounds, variance_percent, zoom):
    reference = trials.loc[trials.model.eq("Frozen")]
    by_position = counts.loc["Frozen", "n"].unstack("date").fillna(0).astype(int)
    dates = list(by_position.columns)
    if len(dates) != len(DATE_COLORS):
        raise ValueError(f"Expected three recording dates, found {dates}")
    colors = dict(zip(dates, DATE_COLORS))

    # Identical drawing order across methods. Interleave the later dates, then show the sparse source day.
    shuffled = reference.sort_values("trial_uid").sample(frac=1, random_state=42)
    source_day = shuffled.date.eq(dates[0])
    draw_order = pd.concat([shuffled.loc[~source_day, "trial_uid"], shuffled.loc[source_day, "trial_uid"]])

    fig, axes = plt.subplots(len(METHODS), len(CN), sharex=True, sharey=True, figsize=(12.4, 8.25))
    fig.subplots_adjust(left=0.146, right=0.983, bottom=0.147, top=0.762, wspace=0.12, hspace=0.16)
    ink, secondary = "#23313b", "#52616a"
    for row, model in enumerate(METHODS):
        method = trials.loc[trials.model.eq(model)].set_index("trial_uid").loc[draw_order]
        for col, ax in enumerate(axes[row]):
            points = method.loc[method.label.eq(col)]
            ax.scatter(points.PC1, points.PC2, c=points.date.map(colors), marker="o",
                       s=12.5, alpha=0.70, linewidths=0, edgecolors="none")
            ax.set(xlim=bounds[0], ylim=bounds[1], aspect="equal")
            ax.set_axisbelow(True)
            ax.grid(color="#e5eaec", linewidth=0.55)
            for spine in ax.spines.values():
                spine.set_color("#cbd3d8")
                spine.set_linewidth(0.65)
            ax.tick_params(length=2.3, width=0.55, labelsize=8, colors=secondary, pad=2)
    axes[-1, 0].set_xticks([-10, 0, 10] if zoom else [-60, 0, 60])
    axes[-1, 0].set_yticks([-10, 0, 10] if zoom else [-40, 0, 40, 80])
    fig.canvas.draw()

    fig.text(0.032, 0.961, "同一刺激位置在三个日期的特征分布", ha="left", va="center",
             fontsize=20, weight="bold", color=ink)
    fig.text(0.033, 0.914,
             f"sub-87737672  ·  EEGNet 分类头前的 64 维表征  ·  共同 PCA 覆盖 {variance_percent.sum():.2f}% 源方差",
             ha="left", va="center", fontsize=10.8, color=secondary)
    handles = []
    for date in dates:
        day = pd.Timestamp(date)
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=7.5,
                              markerfacecolor=colors[date], markeredgecolor="none",
                              label=f"{day.month} 月 {day.day} 日（{by_position[date].sum():,} 次）"))
    fig.legend(handles=handles, ncol=len(handles), loc="center left", bbox_to_anchor=(0.033, 0.866),
               frameon=False, borderaxespad=0, fontsize=10.5, handlelength=0.9, columnspacing=1.8)
    for col, position in enumerate(CN):
        box = axes[0, col].get_position()
        center_x = (box.x0 + box.x1) / 2
        fig.text(center_x, 0.814, position, ha="center", va="center", fontsize=14.5, color=ink, weight="bold")
        ns = " / ".join(str(by_position.at[col, date]) for date in dates)
        fig.text(center_x, 0.783, f"n = {ns}", ha="center", va="center", fontsize=8.9, color=secondary)
    for row, (name, detail) in enumerate(METHODS.values()):
        box = axes[row, 0].get_position()
        center_y = (box.y0 + box.y1) / 2
        fig.text(0.114, center_y + 0.013, name, ha="right", va="center", fontsize=12, color=ink, weight="bold")
        fig.text(0.114, center_y - 0.014, detail, ha="right", va="center", fontsize=8.7, color=secondary)

    fig.text(0.017, 0.457, f"PC2（源方差 {variance_percent[1]:.1f}%）", rotation="vertical",
             ha="center", va="center", fontsize=10.2, color=ink)
    fig.text(0.564, 0.095, f"PC1（源方差 {variance_percent[0]:.1f}%）", ha="center", va="center",
             fontsize=10.2, color=ink)
    roles = reference.primary_role.value_counts()
    fig.text(0.033, 0.052,
             f"列标题下的 n 按日期先后排列。11 月 8 日使用同日留出试次，11 月 11 日含 {roles['added_train']} 个 AER 训练试次和 "
             f"{roles['validation']} 个选模验证试次，11 月 17 日合并两场。",
             ha="left", va="center", color=secondary, fontsize=8.6)
    if zoom:
        outside = counts.outside_zoom.groupby(level="model").sum()
        note = "源日放大视野外的点数为 " + "、".join(
            f"{name} {outside[model]}" for model, (name, _) in METHODS.items()) + "。PDF 第 2 页显示全部点。"
    else:
        note = f"全部子图使用统一的全范围坐标，每种方法显示同一批 {len(reference):,} 个试次。"
    fig.text(0.033, 0.025, note, ha="left", va="center", color=secondary, fontsize=8.6)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    trials, zoom_bounds, full_bounds, variance = read_trials(args.input_dir, tuple(METHODS))
    counts = trials.groupby(["model", "label", "date"]).agg(n=("trial_uid", "size"), outside_zoom=("outside_zoom", "sum"))
    counts["position"] = counts.index.get_level_values("label").map(dict(enumerate(CN)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "three_dates_by_position"
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "pdf.fonttype": 42})
    with PdfPages(args.output_dir / f"{stem}.pdf") as pdf:
        for zoom, bounds, suffix in [(True, zoom_bounds, ""), (False, full_bounds, "_full")]:
            fig = draw(trials, counts, bounds, variance, zoom)
            fig.savefig(args.output_dir / f"{stem}{suffix}.png", dpi=180, facecolor="white")
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)
    counts[["position", "n", "outside_zoom"]].to_csv(args.output_dir / f"{stem}_counts.csv")


if __name__ == "__main__":
    main()
