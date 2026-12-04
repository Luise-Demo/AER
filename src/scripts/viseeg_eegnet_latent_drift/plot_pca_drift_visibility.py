"""Compare source-relative class centroid shifts in the plotted plane and full EEGNet space."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CN, OUT, groups


GROUP_LABELS = {
    "source_holdout": "11 月 8 日　同日留出",
    "date_1111": "11 月 11 日　整日",
    "date_1117": "11 月 17 日　整日",
    "ses-26111701": "11 月 17 日　第一场",
    "ses-26111702": "11 月 17 日　第二场",
}


def measure(input_dir):
    metadata = pd.read_csv(input_dir / "trials.csv")
    with np.load(input_dir / "features" / "Frozen.npz") as features:
        z = features["z"].astype(np.float64)
        weights, bias, logits = features["W"], features["b"], features["logits"]
        np.testing.assert_array_equal(metadata.trial_uid, features["trial_uid"])
    with np.load(input_dir / "pca_Frozen.npz") as pca:
        mean, basis = pca["mean"], pca["components"][:2]
        reference, source_scatter = pca["reference_centers"], pca["reference_r"]
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(z @ weights.T + bias, logits, atol=2e-5, rtol=2e-5)
    coordinates = (z - mean) @ basis.T
    saved = np.load(input_dir / "coordinates_Frozen.npy", mmap_mode="r")
    np.testing.assert_allclose(coordinates, saved[:, :2], atol=1e-10)

    labels = metadata.label.to_numpy()
    trial_groups = groups(metadata)
    records = []
    for group, description in GROUP_LABELS.items():
        ids = trial_groups[group]
        centroids = np.stack([z[ids[labels[ids] == c]].mean(axis=0) for c in range(len(CN))])
        delta = centroids - reference
        full_length = np.linalg.norm(delta, axis=1)
        visible_length = np.linalg.norm(delta @ basis.T, axis=1)
        records.append({
            "group": group, "description": description, "n": len(ids),
            "mean_normalized_drift_2d": np.mean(visible_length / source_scatter),
            "mean_normalized_drift_64d": np.mean(full_length / source_scatter),
            "fraction_squared_displacement_in_2d": np.sum(visible_length**2) / np.sum(full_length**2),
        })
    results = pd.DataFrame(records).set_index("group")
    archive = pd.read_csv(input_dir / "group_metrics.csv")
    archive = archive.loc[archive.model.eq("Frozen")].set_index("group").loc[results.index]
    np.testing.assert_allclose(results.mean_normalized_drift_64d, archive.mean_standardized_drift)
    np.testing.assert_array_equal(results.n, archive.n)

    # The unplotted components are set to their source mean before applying the original head.
    logits_2d = (coordinates @ basis + mean) @ weights.T + bias
    comparisons = []
    for first, second in combinations(range(len(CN)), 2):
        use = metadata.display.to_numpy() & np.isin(labels, [first, second])
        full_prefers_first = logits[use, first] > logits[use, second]
        plane_prefers_first = logits_2d[use, first] > logits_2d[use, second]
        matches = int(np.sum(full_prefers_first == plane_prefers_first))
        n = int(use.sum())
        comparisons.append({
            "class_a": CN[first], "class_b": CN[second], "n_true_a_or_b": n,
            "matching_score_order": matches, "agreement": matches / n,
        })
    return results, pd.DataFrame(comparisons)


def draw(results, output_dir):
    fig, (dist, share) = plt.subplots(1, 2, sharey=True, figsize=(9.4, 4.4),
                                      gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.235, right=0.956, top=0.735, bottom=0.215, wspace=0.20)
    dark, teal = "#193e59", "#00877e"
    y = np.array([0, 1, 2, 3.35, 4.35])
    full = results.mean_normalized_drift_64d.to_numpy()
    visible = results.mean_normalized_drift_2d.to_numpy()
    pct = results.fraction_squared_displacement_in_2d.to_numpy() * 100
    for ax in (dist, share):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a6b2b8")
        ax.tick_params(axis="both", length=0, labelsize=8.7, colors="#334955")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e9eb", linewidth=0.75)
        ax.axhline(2.7, lw=0.8, color="#cbd5d8", linestyle="--")
    dist.hlines(y, visible, full, color="#b6c6cb", linewidth=2.4)
    dist.scatter(visible, y, s=42, facecolors="white", edgecolors=teal,
                 linewidths=1.8, label="图上两维", zorder=3)
    dist.scatter(full, y, s=36, c=dark, label="完整 64 维", zorder=3)
    for ypos, value in zip(y, full):
        dist.annotate(f"{value:.2f}", (value, ypos), xytext=(6, 0),
                      textcoords="offset points", va="center", fontsize=8.6, color=dark)
    dist.set(yticks=y, yticklabels=[f"{row.description}（{row.n:,}）" for row in results.itertuples()],
             xlim=(0, max(full) * 1.17), ylim=(4.85, -0.50), xticks=[0, 0.5, 1, 1.5])
    dist.set_title("同一位置的类中心移了多远", loc="left", fontsize=11.7, weight="bold", pad=10)
    dist.set_xlabel("五类平均位移 / 各自的源类内散布", fontsize=8.7)
    dist.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.193), ncol=2, frameon=False,
                fontsize=8.5, borderaxespad=0, handlelength=1.2, columnspacing=1.4)
    share.barh(y, [100] * len(y), height=0.39, color="#e3e9eb")
    share.barh(y, pct, height=0.39, color=teal)
    for ypos, value in zip(y, pct):
        share.text(value + 2, ypos, f"{value:.1f}%", va="center", color="#1f4140", fontsize=9.5)
    share.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
    share.set_title("PC1 和 PC2 能看见多少", loc="left", fontsize=11.7, weight="bold", pad=10)
    share.set_xlabel("二维位移平方和 / 完整位移平方和（%）", fontsize=8.7)
    fig.text(0.038, 0.944, "二维散点图能看见多少类中心漂移", fontsize=17,
             weight="bold", va="center", color="#20353e")
    fig.text(0.039, 0.877, "sub-87737672  ·  冻结 EEGNet  ·  用每个位置的全部正确和错误试次与源日训练中心比较",
             fontsize=9.7, va="center", color="#52626a")
    fig.text(0.039, 0.046, "括号内为试次数。虚线下两行将 11 月 17 日的 516 个试次按场次拆开。",
             fontsize=8.6, color="#52626a")
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"pca_drift_visibility.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    results, comparisons = measure(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "pca_drift_visibility.csv")
    comparisons.to_csv(args.output_dir / "pairwise_score_order.csv", index=False)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "pdf.fonttype": 42})
    draw(results, args.output_dir)


if __name__ == "__main__":
    main()
