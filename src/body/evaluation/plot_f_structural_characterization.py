"""Create compact static summary figures for the Pre-Phase-C F report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "outputs/reaching/f_structural"
FIGURES = DATA / "figures"


DISPLAY = {
    "T1_direct64": "Direct F64",
    "M2_second_order": "Second-order",
    "S2_state_diag": "State-diag Gaussian",
    "D1_global_linear": "Global linear",
    "D3_stable_rotation_dissipation": "Stable rot./diss.",
    "D4_linear_small_residual": "Linear + small residual",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _paired_panel(ax, path: Path, *, cross: bool) -> None:
    frame = pd.read_csv(path)
    fraction = (
        "fraction_targets_candidate_better" if cross else "fraction_sessions_candidate_better"
    )
    frame = frame[
        frame["model_name"].isin(DISPLAY)
        & frame["horizon_ms"].isin([128, 256])
        & (frame["metric"] == "behavior_mean_r2")
    ].copy()
    names = list(DISPLAY)
    y = np.arange(len(names))
    offsets = {128: -0.14, 256: 0.14}
    colors = {128: "tab:blue", 256: "tab:orange"}
    for horizon in (128, 256):
        selected = frame[frame["horizon_ms"] == horizon].set_index("model_name").loc[names]
        mean = selected["mean_paired_difference"].to_numpy()
        low = selected["mean_ci_low"].to_numpy()
        high = selected["mean_ci_high"].to_numpy()
        ax.errorbar(
            mean,
            y + offsets[horizon],
            xerr=np.vstack((mean - low, high - mean)),
            fmt="o",
            ms=4,
            capsize=2,
            lw=1,
            color=colors[horizon],
            label=f"{horizon} ms",
        )
        for value, yy, frac in zip(mean, y + offsets[horizon], selected[fraction]):
            ax.annotate(f"{frac:.0%}", (value, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.axvline(0.0, color="0.35", lw=0.8)
    ax.set_yticks(y, [DISPLAY[name] for name in names])
    ax.invert_yaxis()
    ax.set_xlabel("Paired behavior $\Delta R^2$ vs deterministic F4")
    ax.set_title("B. Frozen-source zero-shot" if cross else "A. Within-session adequacy")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.text(0.99, 0.02, "labels: fraction better", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.35")


def comparison_figure() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    _paired_panel(axes[0], DATA / "session_level_comparisons.csv", cross=False)
    _paired_panel(axes[1], DATA / "cross_session_comparisons.csv", cross=True)
    figure.suptitle("Behavioral model comparison across sessions", fontsize=13)
    figure.savefig(FIGURES / "f_model_behavior_comparison.png", bbox_inches="tight")
    figure.savefig(FIGURES / "f_model_behavior_comparison.pdf", bbox_inches="tight")
    plt.close(figure)


def structure_figure() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.7, 7.4), constrained_layout=True)

    residual = pd.read_csv(DATA / "residual_statistics.csv")
    residual = residual[residual["horizon_ms"] == 4].groupby("session_id").mean(numeric_only=True)
    labels = ["|ACF(1)|", "|cross-dim corr.|", "state high/low var.", "effective rank"]
    values = [
        residual["lag1_temporal_acf_mean_abs"].median(),
        residual["mean_abs_cross_dimension_correlation"].median(),
        residual["state_norm_top_bottom_residual_variance_ratio"].median(),
        residual["covariance_effective_rank"].median(),
    ]
    axes[0, 0].barh(np.arange(4), values, color="tab:blue", alpha=0.8)
    axes[0, 0].set_yticks(np.arange(4), labels)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Median across sessions")
    axes[0, 0].set_title("A. One-step residual structure")
    for index, value in enumerate(values):
        axes[0, 0].text(value, index, f" {value:.2f}", va="center", fontsize=8)

    calibration = pd.read_csv(DATA / "stochastic_calibration_comparisons.csv")
    selected = calibration[
        (calibration["model_name"] == "S2_state_diag")
        & calibration["horizon_ms"].isin([4, 128])
    ]
    rows = []
    row_labels = []
    for horizon in (4, 128):
        for metric, short in (("gaussian_nll", "NLL"), ("mean_absolute_coverage_error", "coverage error")):
            row = selected[(selected["horizon_ms"] == horizon) & (selected["metric"] == metric)].iloc[0]
            rows.append((row["mean_paired_difference"], row["mean_ci_low"], row["mean_ci_high"]))
            row_labels.append(f"{horizon} ms {short}")
    mean = np.asarray([row[0] for row in rows])
    low = np.asarray([row[1] for row in rows])
    high = np.asarray([row[2] for row in rows])
    yy = np.arange(len(rows))
    axes[0, 1].errorbar(mean, yy, xerr=np.vstack((mean - low, high - mean)), fmt="o", color="tab:purple", capsize=2)
    axes[0, 1].axvline(0.0, color="0.35", lw=0.8)
    axes[0, 1].set_yticks(yy, row_labels)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("S2 minus matched residual baseline (lower is better)")
    axes[0, 1].set_title("B. Stochastic calibration")
    axes[0, 1].grid(axis="x", color="0.9", lw=0.6)

    svd = pd.read_csv(DATA / "F_function_space_svd.csv")
    for anchor, group in svd.groupby("anchor_session"):
        group = group[group["component"] <= 8]
        axes[1, 0].plot(group["component"], group["cumulative_centered_variance"], marker="o", ms=3, label=anchor)
    axes[1, 0].axhline(0.9, color="0.35", lw=0.8, ls="--")
    axes[1, 0].set_xticks(range(1, 9))
    axes[1, 0].set_ylim(0, 1.03)
    axes[1, 0].set_xlabel("Function-space components")
    axes[1, 0].set_ylabel("Cumulative centered variance")
    axes[1, 0].set_title("C. Session-specific F corrections")
    axes[1, 0].legend(frameon=False, fontsize=7)
    axes[1, 0].grid(color="0.9", lw=0.6)

    noise = pd.read_csv(DATA / "noise_robustness.csv")
    noise = noise[noise["horizon_ms"] == 384]
    selected_names = [
        "F0_deterministic_F4",
        "T1_direct64",
        "S2_state_diag",
        "D3_stable_rotation_dissipation",
        "D4_linear_small_residual",
    ]
    for name in selected_names:
        group = noise[noise["model_name"] == name].groupby("sigma_standardized")["sensitivity_standardized_rms"].median()
        axes[1, 1].plot(group.index, group.values, marker="o", ms=3, label=DISPLAY.get(name, "F0 deterministic"))
    axes[1, 1].set_xlabel("Initial latent noise $\sigma$ (train-SD units)")
    axes[1, 1].set_ylabel("384-ms standardized sensitivity")
    axes[1, 1].set_title("D. Perturbation amplification")
    axes[1, 1].legend(frameon=False, fontsize=7)
    axes[1, 1].grid(color="0.9", lw=0.6)

    figure.suptitle("Residual, uncertainty, function-space, and stability diagnostics", fontsize=13)
    figure.savefig(FIGURES / "f_structural_diagnostic_summary.png", bbox_inches="tight")
    figure.savefig(FIGURES / "f_structural_diagnostic_summary.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    _style()
    comparison_figure()
    structure_figure()


if __name__ == "__main__":
    main()
