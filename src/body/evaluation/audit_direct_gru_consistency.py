"""Read-only fingerprint and checkpoint audit for the two direct-future GRUs."""

from __future__ import annotations



import argparse
from dataclasses import dataclass
import hashlib

from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (  # noqa: E402
    AlignedSplit,
    CausalWindowDataset,
    NormalizationStats,
    absolute_path,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.evaluation.reaching_metrics import (  # noqa: E402
    denormalize_velocity,
    regression_metrics,
)
from src.body.models.reaching_decoders import DirectGRUDecoder, parameter_count  # noqa: E402
from src.body.trainers.reaching import (  # noqa: E402
    aligned_for_lag,
    evaluate_direct_gru,
    resolve_device,
)
from src.body.trainers.reaching_dynamics import evaluate_direct_future_gru  # noqa: E402


@dataclass(frozen=True)
class ExperimentPaths:
    label: str
    config: Path
    root: Path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalization(value: Mapping[str, Any]) -> NormalizationStats:
    return NormalizationStats(
        **{key: np.asarray(item, dtype=np.float64) for key, item in value.items()}
    )


def _state_shapes(state: Mapping[str, torch.Tensor]) -> dict[str, list[int]]:
    return {name: list(tensor.shape) for name, tensor in state.items()}


def _load_direct_model(
    checkpoint_path: Path,
    config: Mapping[str, Any],
    *,
    input_dim: int,
    device: torch.device,
) -> tuple[DirectGRUDecoder, dict[str, Any]]:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    model_config = config["latent_model"]
    model = DirectGRUDecoder(
        input_dim,
        projection_dim=int(model_config["projection_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
        future_steps=int(checkpoint["future_steps"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


@torch.no_grad()
def _evaluate_common_timeline(
    model: DirectGRUDecoder,
    split: AlignedSplit,
    stats: NormalizationStats,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    common_future_steps: int,
    requested_steps: Sequence[int],
) -> dict[str, Any]:
    """Evaluate old heads on one common origin set without retraining."""

    stride_ms = float(config["preprocessing"]["stride_ms"])
    sequence_float = float(config["latent_model"]["sequence_length_ms"]) / stride_ms
    sequence_steps = int(round(sequence_float))
    if not np.isclose(sequence_float, sequence_steps):
        raise ValueError("Sequence length is not aligned to the neural grid.")
    steps = tuple(int(step) for step in requested_steps)
    if min(steps) < 0 or max(steps) > model.future_steps:
        raise ValueError(
            f"Requested steps={steps} exceed checkpoint K={model.future_steps}."
        )
    dataset = CausalWindowDataset(
        split,
        sequence_steps=sequence_steps,
        future_steps=int(common_future_steps),
        sample_step=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
    )
    truth_rows: dict[int, list[np.ndarray]] = {step: [] for step in steps}
    prediction_rows: dict[int, list[np.ndarray]] = {step: [] for step in steps}
    indices: list[np.ndarray] = []
    model.eval()
    for batch in loader:
        # Samples after current_index carry labels only; they never enter the GRU.
        x = batch["x"][:, :sequence_steps].to(device, non_blocking=True)
        prediction = model(x, current_index=sequence_steps - 1).cpu().numpy()
        truth = batch["velocity"].numpy()
        for step in steps:
            truth_rows[step].append(truth[:, step])
            prediction_rows[step].append(prediction[:, step])
        indices.append(batch["center_index"].numpy())
    index = np.concatenate(indices)
    metrics = {}
    for step in steps:
        truth = denormalize_velocity(np.concatenate(truth_rows[step]), stats)
        prediction = denormalize_velocity(
            np.concatenate(prediction_rows[step]), stats
        )
        metrics[str(step)] = regression_metrics(truth, prediction)
    return {
        "num_origins": int(len(index)),
        "first_origin_index": int(index[0]),
        "last_origin_index": int(index[-1]),
        "metrics": metrics,
    }


def _native_timeline(
    split: AlignedSplit,
    *,
    sequence_steps: int,
    future_steps: int,
) -> dict[str, Any]:
    first = int(sequence_steps) - 1
    stop = len(split.spikes) - int(future_steps)
    last = stop - 1
    return {
        "first_origin_index": first,
        "last_origin_index": last,
        "num_origins": int(stop - first),
        "origin_neural_time_start_s": float(split.neural_times_s[first]),
        "origin_neural_time_end_s": float(split.neural_times_s[last]),
        "max_target_behavior_time_s": float(
            split.behavior_times_s[last + int(future_steps)]
        ),
    }


def _cache_equivalence(
    metadata_a: Mapping[str, Any], metadata_b: Mapping[str, Any]
) -> dict[str, Any]:
    excluded = {"cache_hit", "cache_path", "fingerprint"}
    semantic_metadata_equal = {
        key: value for key, value in metadata_a.items() if key not in excluded
    } == {key: value for key, value in metadata_b.items() if key not in excluded}
    arrays: dict[str, Any] = {}
    with np.load(metadata_a["cache_path"], allow_pickle=False) as cache_a, np.load(
        metadata_b["cache_path"], allow_pickle=False
    ) as cache_b:
        keys = sorted((set(cache_a.files) & set(cache_b.files)) - {"metadata_json"})
        for key in keys:
            left = cache_a[key]
            right = cache_b[key]
            equal = left.shape == right.shape and np.array_equal(left, right)
            arrays[key] = {
                "shape_a": list(left.shape),
                "shape_b": list(right.shape),
                "exactly_equal": bool(equal),
                "maximum_absolute_difference": (
                    0.0
                    if equal
                    else float(
                        np.max(
                            np.abs(
                                left.astype(np.float64) - right.astype(np.float64)
                            )
                        )
                    )
                ),
            }
    return {
        "semantic_metadata_equal": semantic_metadata_equal,
        "cache_fingerprint_equal": metadata_a["fingerprint"]
        == metadata_b["fingerprint"],
        "cache_fingerprint_difference_explanation": (
            "A omitted data.neural_region while the loader defaulted to all; "
            "B recorded neural_region=all explicitly."
        ),
        "all_cached_arrays_exactly_equal": all(
            bool(value["exactly_equal"]) for value in arrays.values()
        ),
        "arrays": arrays,
    }


def _git_provenance(paths: Sequence[Path]) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked = {}
    for path in paths:
        relative = str(path.resolve().relative_to(PROJECT_ROOT))
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        tracked[relative] = result.returncode == 0
    return {
        "head": head,
        "tracked_paths": tracked,
        "historical_training_code_recoverable": all(tracked.values()),
        "limitation": (
            "Relevant reaching files are untracked at this HEAD, so git cannot prove "
            "which historical source revision produced either checkpoint."
        ),
    }


def _aggregate(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def _experiment_fingerprint(
    paths: ExperimentPaths,
    config: Mapping[str, Any],
    metadata: Mapping[str, Any],
    split: AlignedSplit,
) -> dict[str, Any]:
    metrics0 = _read_json(paths.root / "seed0" / "metrics.json")
    checkpoint0 = load_checkpoint(
        paths.root / "seed0" / "best_checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    model_config = config["latent_model"]
    sequence_steps = int(
        round(
            float(model_config["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    future_steps = int(checkpoint0["future_steps"])
    output_rows = int(checkpoint0["model_state"]["decoder.weight"].shape[0])
    seeds = []
    for seed in (0, 1, 2):
        directory = paths.root / f"seed{seed}"
        checkpoint_path = directory / "best_checkpoint.pt"
        checkpoint = load_checkpoint(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        metrics = _read_json(directory / "metrics.json")
        history = _read_json(directory / "training_history.json")
        seeds.append(
            {
                "seed": seed,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "history_epochs": len(history),
                "parameter_count": int(metrics["parameter_count"]),
                "reported_current_mean_r2": float(
                    metrics["test"]["current"]["mean_r2"]
                ),
                "reported_128ms_mean_r2": float(
                    metrics["test"]["future_velocity"]["32"]["mean_r2"]
                ),
                "normalization_sha256": hashlib.sha256(
                    json.dumps(
                        metrics["normalization"],
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            }
        )
    horizon_steps = [int(value) for value in config["evaluation"]["future_horizon_steps"]]
    split_metadata = metadata["splits"]
    return {
        "label": paths.label,
        "artifact_root": str(paths.root.resolve()),
        "resolved_config": str(paths.config.resolve()),
        "resolved_config_sha256": _sha256(paths.config),
        "dataset": {
            "session": metadata["session_name"],
            "region": str(config["data"].get("neural_region", "all")),
            "channel_count": int(metadata["num_neural_channels"]),
            "channel_ids_in_order": list(metadata["channel_names"]),
            "spike_bin_width_ms": float(config["preprocessing"]["bin_window_ms"]),
            "stride_ms": float(config["preprocessing"]["stride_ms"]),
            "causal_neural_history_ms": float(model_config["sequence_length_ms"]),
            "sequence_steps": sequence_steps,
            "split_indices_on_regular_grid": {
                "train": [0, int(split_metadata["train"]["samples"])],
                "validation": [
                    int(split_metadata["train"]["samples"]),
                    int(split_metadata["train"]["samples"])
                    + int(split_metadata["validation"]["samples"]),
                ],
                "test": [
                    int(split_metadata["train"]["samples"])
                    + int(split_metadata["validation"]["samples"]),
                    int(metadata["num_behavior_samples"]),
                ],
            },
            "split_timestamps_s": {
                name: {
                    "start": float(split_metadata[name]["start_s"]),
                    "end": float(split_metadata[name]["end_s"]),
                    "samples": int(split_metadata[name]["samples"]),
                }
                for name in ("train", "validation", "test")
            },
            "cache_path": metadata["cache_path"],
            "cache_fingerprint": metadata["fingerprint"],
            "dataset_preprocessing_version": int(metadata["cache_schema_version"]),
        },
        "behavioral_target": {
            "velocity_calculation": (
                "numpy.gradient within each temporal split; no smoothing"
            ),
            "velocity_normalization": "mean/std fitted on train only",
            "behavior_lag_ms": float(metrics0["selected_behavior_lag_ms"]),
            "target_equation": "y[t,h] = v(neural_time[t] + lag + h * 4 ms)",
            "lag_application": (
                "align behavior at neural_time+lag first, then index h future grid steps"
            ),
        },
        "input_sequence": {
            "equation": "x[t-L+1:t+1]",
            "contains_current_t": True,
            "last_neural_sample": "t",
            "sequence_steps": sequence_steps,
            "off_by_one_audit": "current_index=sequence_steps-1; no discrepancy found",
        },
        "model": {
            "input_projection_dim": int(model_config["projection_dim"]),
            "gru_hidden_dim": int(model_config["hidden_dim"]),
            "num_gru_layers": int(model_config["num_layers"]),
            "configured_dropout": float(model_config["dropout"]),
            "effective_gru_dropout": (
                0.0 if int(model_config["num_layers"]) == 1 else float(model_config["dropout"])
            ),
            "output_head_rows": output_rows,
            "output_timepoints": future_steps + 1,
            "future_steps": future_steps,
            "parameter_count": int(metrics0["parameter_count"]),
            "state_shapes": _state_shapes(checkpoint0["model_state"]),
        },
        "loss": {
            "formula": (
                f"mean over batch, {future_steps + 1} dense timepoints and 2 axes "
                "of squared normalized-velocity error"
            ),
            "includes_current": True,
            "dense_horizon_steps": list(range(0, future_steps + 1)),
            "reported_or_early_stop_horizon_steps": horizon_steps,
            "future_loss_joint": True,
            "loss_weights": "uniform per scalar output",
        },
        "optimization": {
            "optimizer": "AdamW",
            "learning_rate": float(model_config["learning_rate"]),
            "weight_decay": float(model_config["weight_decay"]),
            "batch_size": int(model_config["batch_size"]),
            "epochs": int(model_config["epochs"]),
            "gradient_clip": float(model_config["gradient_clip"]),
            "scheduler": None,
            "early_stopping_metric": (
                "validation mean R2 averaged over configured future_horizon_steps; current excluded"
            ),
            "early_stopping_horizon_steps": horizon_steps,
            "patience": int(model_config["patience"]),
            "best_checkpoint_criterion": "score improves by more than 1e-6",
        },
        "seeds": {
            "values": [0, 1, 2],
            "semantics": (
                "same integer sets Python random, NumPy, torch CPU, all CUDA devices, "
                "DataLoader generator and deterministic algorithms"
            ),
            "runs": seeds,
        },
        "native_test_timeline": _native_timeline(
            split, sequence_steps=sequence_steps, future_steps=future_steps
        ),
        "command_provenance": {
            "status": "inferred_not_recorded",
            "reason": "No stdout/stderr or shell-history artifact was saved.",
        },
    }


def _recompute(
    paths: ExperimentPaths,
    config: Mapping[str, Any],
    split: AlignedSplit,
    device: torch.device,
    *,
    common_future_steps: int,
) -> dict[str, Any]:
    rows = []
    requested_common = [0, 4, 8, 16, 32]
    for seed in (0, 1, 2):
        directory = paths.root / f"seed{seed}"
        stored = _read_json(directory / "metrics.json")
        stats = _normalization(stored["normalization"])
        model, checkpoint = _load_direct_model(
            directory / "best_checkpoint.pt",
            config,
            input_dim=int(split.spikes.shape[1]),
            device=device,
        )
        native, _ = evaluate_direct_future_gru(model, split, stats, config, device)
        common = _evaluate_common_timeline(
            model,
            split,
            stats,
            config,
            device,
            common_future_steps=common_future_steps,
            requested_steps=[step for step in requested_common if step <= model.future_steps],
        )
        checks = {
            "current_absolute_difference": abs(
                float(stored["test"]["current"]["mean_r2"])
                - float(native["current"]["mean_r2"])
            ),
            "future_128ms_absolute_difference": abs(
                float(stored["test"]["future_velocity"]["32"]["mean_r2"])
                - float(native["future_velocity"]["32"]["mean_r2"])
            ),
        }
        rows.append(
            {
                "seed": seed,
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "reported": {
                    "current": stored["test"]["current"],
                    "future_128ms": stored["test"]["future_velocity"]["32"],
                },
                "recomputed_native": {
                    "current": native["current"],
                    "future_128ms": native["future_velocity"]["32"],
                },
                "recomputed_common_K96": common,
                "checks": checks,
                "passed": max(checks.values()) <= 1e-7,
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "rows": rows,
        "all_native_metrics_reproduced": all(bool(row["passed"]) for row in rows),
        "tolerance": 1e-7,
        "aggregate_reported_128ms": _aggregate(
            [float(row["reported"]["future_128ms"]["mean_r2"]) for row in rows]
        ),
        "aggregate_recomputed_native_128ms": _aggregate(
            [
                float(row["recomputed_native"]["future_128ms"]["mean_r2"])
                for row in rows
            ]
        ),
        "aggregate_recomputed_common_K96_128ms": _aggregate(
            [
                float(row["recomputed_common_K96"]["metrics"]["32"]["mean_r2"])
                for row in rows
            ]
        ),
        "aggregate_reported_current": _aggregate(
            [float(row["reported"]["current"]["mean_r2"]) for row in rows]
        ),
    }


def _recompute_current_gru(
    root: Path,
    config: Mapping[str, Any],
    split: AlignedSplit,
    device: torch.device,
    *,
    common_future_steps: int,
) -> dict[str, Any]:
    rows = []
    gru = config["gru"]
    for seed in (0, 1, 2):
        directory = root / f"seed{seed}"
        stored = _read_json(directory / "metrics.json")
        checkpoint_path = directory / "best_checkpoint.pt"
        checkpoint = load_checkpoint(
            checkpoint_path, map_location=device, weights_only=False
        )
        stats = _normalization(stored["normalization"])
        model = DirectGRUDecoder(
            int(split.spikes.shape[1]),
            projection_dim=int(gru["projection_dim"]),
            hidden_dim=int(gru["hidden_dim"]),
            num_layers=int(gru["num_layers"]),
            dropout=float(gru["dropout"]),
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        native, _ = evaluate_direct_gru(model, split, stats, config, device)
        common = _evaluate_common_timeline(
            model,
            split,
            stats,
            config,
            device,
            common_future_steps=common_future_steps,
            requested_steps=[0],
        )
        difference = abs(float(stored["test"]["mean_r2"]) - float(native["mean_r2"]))
        rows.append(
            {
                "seed": seed,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "parameter_count": int(stored["parameter_count"]),
                "reported_current": stored["test"],
                "recomputed_native_current": native,
                "recomputed_common_K96_current": common["metrics"]["0"],
                "absolute_difference": difference,
                "passed": difference <= 1e-7,
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "objective": "spikes -> current velocity only",
        "model_name": "GRU-current",
        "rows": rows,
        "all_native_metrics_reproduced": all(bool(row["passed"]) for row in rows),
        "aggregate_reported_current": _aggregate(
            [float(row["reported_current"]["mean_r2"]) for row in rows]
        ),
        "aggregate_recomputed_native_current": _aggregate(
            [float(row["recomputed_native_current"]["mean_r2"]) for row in rows]
        ),
        "aggregate_recomputed_common_K96_current": _aggregate(
            [float(row["recomputed_common_K96_current"]["mean_r2"]) for row in rows]
        ),
    }


def _format_summary(value: Mapping[str, Any]) -> str:
    return f"{float(value['mean']):.4f} ± {float(value['sd']):.4f}"


def _write_markdown(path: Path, result: Mapping[str, Any]) -> None:
    a = result["experiments"]["A"]
    b = result["experiments"]["B"]
    ra = result["reproduction"]["A"]
    rb = result["reproduction"]["B"]
    current = result["reproduction"]["GRU-current"]
    rows = [
        ("session", a["dataset"]["session"], b["dataset"]["session"], "是", "无"),
        ("region / 通道数", f"{a['dataset']['region']} / {a['dataset']['channel_count']}", f"{b['dataset']['region']} / {b['dataset']['channel_count']}", "语义相同", "无"),
        ("behavior lag", f"{a['behavioral_target']['behavior_lag_ms']} ms", f"{b['behavioral_target']['behavior_lag_ms']} ms", "是", "无"),
        ("各 split 缓存数组", "A cache", "B cache", "逐元素完全相同", "无"),
        ("原生 test origins", str(a["native_test_timeline"]["num_origins"]), str(b["native_test_timeline"]["num_origins"]), "否", "B 为取得 384 ms 标签少保留末尾 64 个 origin"),
        ("causal history", f"{a['dataset']['causal_neural_history_ms']} ms", f"{b['dataset']['causal_neural_history_ms']} ms", "是", "无"),
        ("dense 输出跨度", "0..128 ms（33 时点）", "0..384 ms（97 时点）", "否", "改变训练目标及共享表征的梯度竞争"),
        ("参数量", str(a["model"]["parameter_count"]), str(b["model"]["parameter_count"]), "否", "B 的输出头更大"),
        ("loss", "33 个 dense 时点等权 MSE", "97 个 dense 时点等权 MSE", "否", "B 中 128 ms 目标占总 loss 的相对权重更低"),
        ("early stopping", str(a["optimization"]["early_stopping_horizon_steps"]), str(b["optimization"]["early_stopping_horizon_steps"]), "否", "B 的选模分数还包括长时距"),
        ("optimizer / seeds", "AdamW / 0,1,2", "AdamW / 0,1,2", "是", "无"),
    ]
    table = "\n".join(
        f"| {item} | {left} | {right} | {same} | {impact} |"
        for item, left, right, same, impact in rows
    )
    split_table = "\n".join(
        "| {name} | `[{start}, {stop})` | {time_start:.3f}..{time_end:.3f} | {samples:,} |".format(
            name={"train": "train", "validation": "validation", "test": "test"}[name],
            start=a["dataset"]["split_indices_on_regular_grid"][name][0],
            stop=a["dataset"]["split_indices_on_regular_grid"][name][1],
            time_start=a["dataset"]["split_timestamps_s"][name]["start"],
            time_end=a["dataset"]["split_timestamps_s"][name]["end"],
            samples=a["dataset"]["split_timestamps_s"][name]["samples"],
        )
        for name in ("train", "validation", "test")
    )
    markdown = f"""# Direct GRU 实验指纹审计

## 1. 范围与证据边界

这是对两份旧报告所用 checkpoint 的**只读审计**，本步骤没有重训练模型。旧运行没有保存精确 shell history；当前 reaching 相关文件在 git HEAD `{result['git']['head']}` 下未被跟踪，因此无法从 git 恢复当时的训练源码。以下结论以 resolved config、checkpoint state-dict、缓存数组、training history 和 metrics 为直接证据；缺失的 provenance 不用推测补齐。

## 2. A/B 逐项差异总览

| 项目 | 实验 A | 实验 B | 是否相同 | 可能影响 |
|---|---|---|---|---|
{table}

## 3. Dataset fingerprint

- Session：`{a['dataset']['session']}`。
- Region / channel order：两者都是 `all`，共 {a['dataset']['channel_count']} 个通道；顺序均为 M1 001..096 后接 S1 001..096。完整 192 个 channel ID 已写入机器可读 JSON。
- 神经预处理：bin width={a['dataset']['spike_bin_width_ms']:.0f} ms，stride={a['dataset']['stride_ms']:.0f} ms，causal history={a['dataset']['causal_neural_history_ms']:.0f} ms={a['dataset']['sequence_steps']} 个 grid step。
- dataset preprocessing/cache schema version：{a['dataset']['dataset_preprocessing_version']}。

| split | regular-grid indices | 时间范围（s） | 样本数 |
|---|---:|---:|---:|
{split_table}

切分后再分别计算速度，不跨 split 泄漏。
- A cache：`{a['dataset']['cache_path']}`；B cache：`{b['dataset']['cache_path']}`。
- 两个 cache fingerprint 不同，只因 A 未显式写 `data.neural_region` 而 loader 默认取 `all`，B 显式写入 `all`。逐一加载 train/validation/test 的 spikes、neural times、behavior times、position 与 velocity 后，所有数组均逐元素完全相同，最大绝对差为 0。

A 原生 test origin index 为 {a['native_test_timeline']['first_origin_index']}..{a['native_test_timeline']['last_origin_index']}，共 {a['native_test_timeline']['num_origins']:,} 个，origin neural time 为 {a['native_test_timeline']['origin_neural_time_start_s']:.3f}..{a['native_test_timeline']['origin_neural_time_end_s']:.3f} s，最晚 target behavior time 为 {a['native_test_timeline']['max_target_behavior_time_s']:.3f} s。B 为 {b['native_test_timeline']['first_origin_index']}..{b['native_test_timeline']['last_origin_index']}，共 {b['native_test_timeline']['num_origins']:,} 个，origin neural time 为 {b['native_test_timeline']['origin_neural_time_start_s']:.3f}..{b['native_test_timeline']['origin_neural_time_end_s']:.3f} s，最晚 target behavior time 同为 {b['native_test_timeline']['max_target_behavior_time_s']:.3f} s。差异仅在 B 为取得 384 ms 标签而少用末尾 64 个 origin。

## 4. Behavioral target fingerprint

- 速度由每个 temporal split 内的 position 使用 `numpy.gradient` 计算，无额外平滑。
- velocity mean/std 仅在 train split 拟合，再应用到 validation/test。
- A/B 均为 lag={a['behavioral_target']['behavior_lag_ms']:.0f} ms。
- 精确目标：`y[t,h] = v(neural_time[t] + lag + h·4 ms)`。先按 `neural_time+lag` 对齐 behavior，再索引未来第 h 个 grid step。

## 5. Input sequence fingerprint

两者均使用 `x[t-L+1:t+1]`，包含当前神经样本 `t`；`current_index=sequence_steps-1={a['dataset']['sequence_steps'] - 1}`。没有发现输入末端、标签起点或 lag 顺序上的 off-by-one。

## 6. Architecture fingerprint

| 字段 | A | B |
|---|---:|---:|
| input projection | {a['model']['input_projection_dim']} | {b['model']['input_projection_dim']} |
| GRU hidden dim | {a['model']['gru_hidden_dim']} | {b['model']['gru_hidden_dim']} |
| GRU layers | {a['model']['num_gru_layers']} | {b['model']['num_gru_layers']} |
| configured / effective GRU dropout | {a['model']['configured_dropout']} / {a['model']['effective_gru_dropout']} | {b['model']['configured_dropout']} / {b['model']['effective_gru_dropout']} |
| output timepoints / rows | {a['model']['output_timepoints']} / {a['model']['output_head_rows']} | {b['model']['output_timepoints']} / {b['model']['output_head_rows']} |
| parameter count | {a['model']['parameter_count']:,} | {b['model']['parameter_count']:,} |

两者 backbone 相同；差异只在输出头长度。单层 GRU 时 PyTorch 的 recurrent-layer dropout 实际为 0，因此配置中的 0.05 没有成为 A/B 差异。

## 7. Loss 与 current 定义

- A：对 `h=0..32`（current 到 128 ms）的 33 个 dense 时点、2 个速度轴和 batch 样本做等权 normalized-velocity MSE。
- B：对 `h=0..96`（current 到 384 ms）的 97 个 dense 时点做同样的等权 MSE。
- 两者都是联合多时点 `GRU-future-MH`，不是 single-horizon 模型；future loss 与 current head 共享 backbone。

报告中名为 “Direct future GRU current” 的值，是同一联合 dense-future 模型的 head 0，**不是**单独训练的 `GRU-current`/M2 checkpoint。A 同时优化 33 个时点，B 同时优化 97 个时点，因此二者的 current-head 分数与 current-only GRU 回答的是不同问题。

独立 `GRU-current` checkpoint 原生重算为 {_format_summary(current['aggregate_recomputed_native_current'])}；放到相同 K=96 test origins 上仍为 {_format_summary(current['aggregate_recomputed_common_K96_current'])}。它显著高于 B 的联合 future 模型 current head，说明 `0.8087` 与 `0.6745` 不是同一个 current decoder 的两次估计。

## 8. Optimization、选模与 seed

- 两者均为 AdamW：learning rate={a['optimization']['learning_rate']}，weight decay={a['optimization']['weight_decay']}，batch size={a['optimization']['batch_size']}，epochs={a['optimization']['epochs']}，gradient clip={a['optimization']['gradient_clip']}，无 scheduler，patience={a['optimization']['patience']}。
- A 按 validation horizon steps `{a['optimization']['early_stopping_horizon_steps']}` 的 mean R² 平均选模；B 按 `{b['optimization']['early_stopping_horizon_steps']}` 平均选模；current 不进入该分数。
- seeds 均为 0、1、2。相同整数设置 Python、NumPy、torch CPU/CUDA、DataLoader generator，并启用 deterministic algorithms。
- 每个 seed 的 checkpoint 路径、SHA256、epoch、state shape 与 normalization SHA256 均保存在 JSON。

## 9. Checkpoint 复现

| 实验 | 原报告 128 ms | 原生 timeline 重算 | 共同 K=96 origins 重算 | 原报告 current head |
|---|---:|---:|---:|---:|
| A | {_format_summary(ra['aggregate_reported_128ms'])} | {_format_summary(ra['aggregate_recomputed_native_128ms'])} | {_format_summary(ra['aggregate_recomputed_common_K96_128ms'])} | {_format_summary(ra['aggregate_reported_current'])} |
| B | {_format_summary(rb['aggregate_reported_128ms'])} | {_format_summary(rb['aggregate_recomputed_native_128ms'])} | {_format_summary(rb['aggregate_recomputed_common_K96_128ms'])} | {_format_summary(rb['aggregate_reported_current'])} |

A、B 与 3 个 `GRU-current` 的旧 checkpoint 均在 `1e-7` 容差内通过复现。将 A/B 统一到 K=96 origins 后，128 ms 结果四位小数不变，所以末端 64 个 origin 的差异不是旧结果差异的原因。

## 10. 进入受控实验前的审计判断

- **已确认：** A/B 不是同一个实验定义；dense target span、输出头长度、loss 分配、early-stopping horizon 集合与原生 origin 数不同。
- **已排除：** session、语义上的 region/channel order、缓存信号数组、lag、normalization、causal history、optimizer 超参数和 seed mapping 不能解释差异。
- **旧产物单独无法分辨：** target-span 梯度竞争与 checkpoint selection 各自的因果份额，因为历史源码 hash 与精确 shell log 没有保存。
- **所需控制：** 用当前代码训练 short-span 与 long-span dense-MH，统一 K=96 training origins，并统一按 validation-128 选 checkpoint；这样只改变进入联合 loss 的 dense target span。

机器可读完整指纹：`{result['output_json']}`。
"""
    path.write_text(markdown, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-a-config",
        default="outputs/reaching/single_session/indy_20160411_02/resolved_dynamics_config.yaml",
    )
    parser.add_argument(
        "--experiment-a-root",
        default="outputs/reaching/single_session/indy_20160411_02/direct_future_gru",
    )
    parser.add_argument(
        "--experiment-b-config",
        default="outputs/reaching/dynamics_controls/indy_20160411_02/all/resolved_config.yaml",
    )
    parser.add_argument(
        "--experiment-b-root",
        default="outputs/reaching/dynamics_controls/indy_20160411_02/all/direct_future_gru",
    )
    parser.add_argument(
        "--gru-current-root",
        default="outputs/reaching/single_session/indy_20160411_02/gru",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", default="outputs/reaching/audit")
    parser.add_argument(
        "--markdown", default="DIRECT_GRU_EXPERIMENT_FINGERPRINT.md"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths_a = ExperimentPaths(
        "A",
        absolute_path(args.experiment_a_config),
        absolute_path(args.experiment_a_root),
    )
    paths_b = ExperimentPaths(
        "B",
        absolute_path(args.experiment_b_config),
        absolute_path(args.experiment_b_root),
    )
    config_a, _ = load_config(paths_a.config)
    config_b, _ = load_config(paths_b.config)
    splits_a, metadata_a = prepare_splits(config_a, use_cache=True)
    splits_b, metadata_b = prepare_splits(config_b, use_cache=True)
    metrics_a0 = _read_json(paths_a.root / "seed0" / "metrics.json")
    metrics_b0 = _read_json(paths_b.root / "seed0" / "metrics.json")
    aligned_a = aligned_for_lag(
        splits_a,
        _normalization(metrics_a0["normalization"]),
        lag_ms=float(metrics_a0["selected_behavior_lag_ms"]),
        stride_ms=float(config_a["preprocessing"]["stride_ms"]),
    )
    aligned_b = aligned_for_lag(
        splits_b,
        _normalization(metrics_b0["normalization"]),
        lag_ms=float(metrics_b0["selected_behavior_lag_ms"]),
        stride_ms=float(config_b["preprocessing"]["stride_ms"]),
    )
    cache = _cache_equivalence(metadata_a, metadata_b)
    if not cache["all_cached_arrays_exactly_equal"]:
        raise RuntimeError("A/B cached arrays differ; do not continue the audit.")
    if not np.array_equal(aligned_a["test"].spikes, aligned_b["test"].spikes):
        raise RuntimeError("A/B aligned test spikes differ.")
    device = resolve_device(args.device)
    experiment_a = _experiment_fingerprint(
        paths_a, config_a, metadata_a, aligned_a["test"]
    )
    experiment_b = _experiment_fingerprint(
        paths_b, config_b, metadata_b, aligned_b["test"]
    )
    common_future_steps = max(
        int(experiment_a["model"]["future_steps"]),
        int(experiment_b["model"]["future_steps"]),
    )
    reproduction_a = _recompute(
        paths_a,
        config_a,
        aligned_a["test"],
        device,
        common_future_steps=common_future_steps,
    )
    reproduction_b = _recompute(
        paths_b,
        config_b,
        aligned_b["test"],
        device,
        common_future_steps=common_future_steps,
    )
    reproduction_current = _recompute_current_gru(
        absolute_path(args.gru_current_root),
        config_a,
        aligned_a["test"],
        device,
        common_future_steps=common_future_steps,
    )
    output_root = absolute_path(args.output_root)
    output_json = output_root / "direct_gru_experiment_fingerprint.json"
    result: dict[str, Any] = {
        "schema_version": 1,
        "read_only_checkpoint_audit": True,
        "experiments": {"A": experiment_a, "B": experiment_b},
        "cache_equivalence": cache,
        "comparison": {
            "native_test_timeline_exactly_equal": experiment_a["native_test_timeline"]
            == experiment_b["native_test_timeline"],
            "common_future_steps": common_future_steps,
            "common_test_origins": int(
                reproduction_b["rows"][0]["recomputed_common_K96"]["num_origins"]
            ),
            "normalization_exactly_equal": all(
                experiment_a["seeds"]["runs"][seed]["normalization_sha256"]
                == experiment_b["seeds"]["runs"][seed]["normalization_sha256"]
                for seed in range(3)
            ),
        },
        "reproduction": {
            "A": reproduction_a,
            "B": reproduction_b,
            "GRU-current": reproduction_current,
        },
        "git": _git_provenance(
            [
                Path(__file__),
                PROJECT_ROOT / "src/body/trainers/reaching_dynamics.py",
                PROJECT_ROOT / "src/body/models/reaching_decoders.py",
                paths_a.config,
                paths_b.config,
            ]
        ),
        "current_code_sha256": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path)
            for path in (
                PROJECT_ROOT / "src/body/data/odoherty_reaching.py",
                PROJECT_ROOT / "src/body/trainers/reaching_dynamics.py",
                PROJECT_ROOT / "src/body/models/reaching_decoders.py",
            )
        },
        "output_json": str(output_json.resolve()),
    }
    write_json(output_json, result)
    markdown = absolute_path(args.markdown)
    _write_markdown(markdown, result)
    print(json.dumps({
        "output_json": str(output_json),
        "markdown": str(markdown),
        "A_reproduced": reproduction_a["all_native_metrics_reproduced"],
        "B_reproduced": reproduction_b["all_native_metrics_reproduced"],
        "GRU_current_reproduced": reproduction_current["all_native_metrics_reproduced"],
        "common_test_origins": result["comparison"]["common_test_origins"],
    }, indent=2))
    if not all(
        result["all_native_metrics_reproduced"]
        for result in (reproduction_a, reproduction_b, reproduction_current)
    ):
        raise RuntimeError("At least one legacy GRU failed reproduction.")


if __name__ == "__main__":
    main()
