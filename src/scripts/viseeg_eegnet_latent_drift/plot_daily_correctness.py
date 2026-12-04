"""Plot EEGNet trials by true position, date, and model correctness on the Frozen PCA axes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .common import CN, OUT
from .plots import COLORS, bounds_for


MODEL_CAPTIONS = {
    "Frozen": ("五个刺激位置的逐日解码表现", "Frozen EEGNet"),
    "Moments": ("Moments 校正后的逐日特征投影", "EEGNet  ·  以本场前缀统计量归一化"),
    **{f"S1_seed{seed}": ("输入 AER 校正后的逐日特征投影", f"EEGNet  ·  S1_train12_1221（seed {seed}）")
       for seed in range(3)},
}


def read_trials(input_dir, models=("Frozen",)):
    columns = ["trial_uid", "date", "primary_role", "model", "source_train", "display", "label",
               "predicted", "correct", "PC1", "PC2"]
    table = pd.read_csv(input_dir / "trial_coordinates_and_margins.csv", usecols=columns)
    frozen = table.loc[table.model.eq("Frozen")]
    source = frozen.loc[frozen.source_train]
    trials = table.loc[table.display & table.model.isin(models)].copy()
    if not frozen.trial_uid.is_unique or trials.duplicated(["model", "trial_uid"]).any():
        raise ValueError("Duplicate trial UIDs within a model")
    if source.trial_uid.isin(trials.trial_uid).any():
        raise ValueError("Expected distinct trial UIDs for the source and display sets")
    identity = ["date", "label", "primary_role"]
    reference = frozen.loc[frozen.display].set_index("trial_uid")[identity].sort_index()
    for model in models:
        current = trials.loc[trials.model.eq(model)].set_index("trial_uid")[identity].sort_index()
        pd.testing.assert_frame_equal(reference, current)
    np.testing.assert_array_equal(trials.correct, trials.label.eq(trials.predicted))
    common = table.loc[table.model.isin({"Frozen", *models})]
    coordinates = common[["PC1", "PC2"]].to_numpy()
    if not np.isfinite(coordinates).all():
        raise ValueError("Found non-finite PCA coordinates")
    full_bounds = bounds_for(coordinates, common.display.to_numpy())
    limit = source[["PC1", "PC2"]].abs().max() * 1.4
    zoom_bounds = [(-value, value) for value in limit]
    trials["outside_zoom"] = trials[["PC1", "PC2"]].abs().gt(limit).any(axis=1)
    with np.load(input_dir / "pca_Frozen.npz") as pca:
        variance_percent = 100 * pca["explained_variance_ratio"][:2]
    return trials, zoom_bounds, full_bounds, variance_percent


def summarize(trials, input_dir, model="Frozen"):
    cells = trials.groupby(["date", "label"], sort=True).agg(
        n=("trial_uid", "size"), n_correct=("correct", "sum"), outside_zoom=("outside_zoom", "sum")
    )
    daily = trials.groupby("date", sort=True).correct.agg(["sum", "size", "mean"])
    index = pd.MultiIndex.from_product([daily.index, range(len(CN))], names=["date", "label"])
    cells = cells.reindex(index, fill_value=0)
    cells["n_incorrect"] = cells.n - cells.n_correct
    cells["recall"] = cells.n_correct / cells.n.where(cells.n.gt(0))
    cells["position"] = [CN[label] for label in cells.index.get_level_values("label")]
    archived = pd.read_csv(input_dir / "per_date_metrics.csv")
    archived = archived.loc[archived.model.eq(model)].set_index("date").sort_index()
    pd.testing.assert_index_equal(daily.index, archived.index)
    np.testing.assert_array_equal(daily["size"], archived.n)
    np.testing.assert_allclose(daily["mean"], archived.accuracy)
    recall_columns = [f"recall_{label}" for label in range(len(CN))]
    np.testing.assert_allclose(cells.recall.unstack(), archived[recall_columns], equal_nan=True)
    return cells, daily


def plot_figure(trials, cells, daily, bounds, variance_percent, zoom, model="Frozen"):
    dates = list(daily.index)
    fig, axes = plt.subplots(len(CN), len(dates), sharex=True, sharey=True, squeeze=False,
                             figsize=(2.5 * len(dates) + 0.72, 12.55))
    fig.subplots_adjust(left=0.134, right=0.978, top=0.841, bottom=0.077,
                        wspace=0.105, hspace=0.21)
    gray = "#869199"
    ink = "#23313b"
    grouped = trials.groupby(["date", "label"])
    for label in range(len(CN)):
        for column, date in enumerate(dates):
            ax = axes[label, column]
            record = cells.loc[(date, label)]
            if record.n:
                points = grouped.get_group((date, label))
                errors, hits = points.loc[~points.correct], points.loc[points.correct]
                ax.scatter(errors.PC1, errors.PC2, s=16, facecolors="none", edgecolors=gray,
                           linewidths=0.65, alpha=0.8, zorder=2)
                ax.scatter(hits.PC1, hits.PC2, s=14, facecolors=COLORS[label], edgecolors="white",
                           linewidths=0.22, alpha=0.9, zorder=3)
            ax.set(xlim=bounds[0], ylim=bounds[1], aspect="equal")
            ax.set_axisbelow(True)
            ax.grid(color="#e6eaec", linewidth=0.55)
            for spine in ax.spines.values():
                spine.set_color("#ced5d9")
                spine.set_linewidth(0.6)
            ax.tick_params(axis="both", length=2, width=0.5, colors="#67727a", labelsize=7.6, pad=2)
            recall = f"{record.recall:.1%}" if record.n else "—"
            ax.text(0, 1.022, f"{record.n_correct}/{record.n}  ·  {recall}", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=9.2, color=ink, weight="medium")
            if zoom and record.outside_zoom:
                ax.text(1, 1.022, f"窗外 {record.outside_zoom}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=7.5, color="#68737a")
    if zoom:
        axes[-1, 0].set_xticks([-10, 0, 10])
        axes[-1, 0].set_yticks([-10, 0, 10])
    else:
        axes[-1, 0].set_xticks([-60, 0, 60])
        axes[-1, 0].set_yticks([-40, 0, 40, 80])

    title, method = MODEL_CAPTIONS[model]
    fig.text(0.050, 0.975, title, fontsize=20, weight="bold",
             ha="left", va="top", color=ink)
    fig.text(0.051, 0.94,
             f"sub-87737672  ·  {method}  ·  共同 PCA 覆盖 {variance_percent.sum():.2f}% 源方差",
             fontsize=10, color="#4d5b64", ha="left", va="top")
    filled = tuple(Line2D([], [], linestyle="none", marker="o", markersize=4.8,
                          markerfacecolor=color, markeredgewidth=0) for color in COLORS)
    hollow = Line2D([], [], linestyle="none", marker="o", markersize=5.1,
                    markerfacecolor="none", markeredgecolor=gray, markeredgewidth=0.9)
    fig.legend([filled, hollow], ["判对（按真实位置着色）", "判错"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)},
               loc="upper left", bbox_to_anchor=(0.050, 0.921), borderaxespad=0, frameon=False,
               ncol=2, fontsize=9.2, handlelength=2.9, columnspacing=0.5)
    fig.canvas.draw()
    training_dates = trials.loc[trials.primary_role.eq("added_train"), "date"].unique() if model.startswith("S1_") else ()
    for column, date in enumerate(dates):
        box = axes[0, column].get_position()
        middle = (box.x0 + box.x1) / 2
        day = pd.Timestamp(date)
        fig.text(middle, 0.887, f"{day.month} 月 {day.day} 日", ha="center", va="center",
                 fontsize=14, weight="bold", color=ink)
        scope = "同日留出" if date == dates[0] else "跨日"
        if date in training_dates:
            scope = "训练及验证"
        fig.text(middle, 0.869, f"{scope} {daily.at[date, 'size']:,} 次  ·  准确率 {daily.at[date, 'mean']:.1%}",
                 ha="center", va="center", fontsize=8.3, color="#52616a")
    for label, name in enumerate(CN):
        box = axes[label, 0].get_position()
        fig.text(0.083, (box.y0 + box.y1) / 2, name, va="center", ha="center",
                 fontsize=13.2, weight="bold", color=COLORS[label])
    fig.text(0.023, 0.456, f"PC2（源方差 {variance_percent[1]:.1f}%）", ha="center",
             va="center", rotation="vertical", fontsize=9.7, color=ink)
    fig.text(0.558, 0.048, f"PC1（源方差 {variance_percent[0]:.1f}%）",
             ha="center", va="center", fontsize=9.7, color=ink)
    if zoom:
        view_note = f"源训练范围放大，{int(trials.outside_zoom.sum())} 个窗外试次计入统计。"
    else:
        view_note = f"全坐标范围，显示全部 {len(trials):,} 个试次。"
    fig.text(0.051, 0.018, f"各格标注判对数 / 总数与该位置召回率。{view_note}",
             fontsize=8.5, ha="left", va="center", color="#4d5b64")
    if len(training_dates):
        n_train = trials.primary_role.eq("added_train").sum()
        n_val = trials.primary_role.eq("validation").sum()
        fig.text(0.051, 0.035, f"训练及验证列含 {n_train} 个适配器训练试次和 {n_val} 个选模验证试次。",
                 fontsize=8.5, ha="left", va="center", color="#4d5b64")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_CAPTIONS, default=["Frozen"],
                        help="Models to render with shared bounds, in PDF page order")
    args = parser.parse_args()
    models = list(dict.fromkeys(args.models))
    all_trials, zoom_bounds, full_bounds, variance = read_trials(args.input_dir, models)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "pdf.fonttype": 42})
    prefix = "_".join(models).lower()
    tables = {}
    with PdfPages(args.output_dir / f"{prefix}_daily_by_position.pdf") as pdf:
        for model in models:
            trials = all_trials.loc[all_trials.model.eq(model)]
            cells, daily = summarize(trials, args.input_dir, model)
            tables[model] = cells[["position", "n_correct", "n_incorrect", "n", "recall", "outside_zoom"]]
            for zoom, bounds, suffix in [(True, zoom_bounds, ""), (False, full_bounds, "_full")]:
                fig = plot_figure(trials, cells, daily, bounds, variance, zoom, model)
                fig.savefig(args.output_dir / f"{model.lower()}_daily_by_position{suffix}.png",
                            dpi=170, facecolor="white")
                pdf.savefig(fig, facecolor="white")
                plt.close(fig)
            print(model, daily.to_string(), sep="\n")
    if models == ["Frozen"]:
        tables["Frozen"].to_csv(args.output_dir / "daily_position_recall.csv")
    else:
        pd.concat(tables, names=["model"]).to_csv(args.output_dir / f"{prefix}_daily_position_recall.csv")


if __name__ == "__main__":
    main()
