"""Optional causal hidden-drive diagnostic for autonomous-F adequacy."""

from __future__ import annotations

import argparse
import csv

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import (  # noqa: E402
    CausalWindowDataset,
    absolute_path,
    load_config,
    write_json,
)
from src.body.evaluation.f_structural_pipeline import load_split_arrays  # noqa: E402
from src.body.evaluation.f_timescale_metrics import transition_metric_rows  # noqa: E402
from src.body.evaluation.reaching_metrics import regression_metrics  # noqa: E402
from src.body.evaluation.run_f_structural_candidates import (  # noqa: E402
    _jobs,
    _load_f0,
    _prepare,
)
from src.body.models.reaching_decoders import rollout_dynamics  # noqa: E402
from src.body.trainers.reaching import resolve_device  # noqa: E402


RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--job-scope", choices=("seed0", "confirmatory", "all"), default="seed0")
    parser.add_argument("--session", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _hidden(
    model: torch.nn.Module,
    split,
    config: Mapping[str, Any],
    device: torch.device,
    sample_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    sequence_steps = int(
        round(
            float(config["latent_model"]["sequence_length_ms"])
            / float(config["preprocessing"]["stride_ms"])
        )
    )
    dataset = CausalWindowDataset(
        split, sequence_steps=sequence_steps, future_steps=96, sample_step=sample_step
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["latent_model"]["evaluation_batch_size"]),
        shuffle=False,
        num_workers=int(config["latent_model"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    values, indices = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            spikes = batch["x"].to(device, non_blocking=True)
            projected = model.encoder.projection(spikes)
            hidden, _ = model.encoder.gru(projected)
            values.append(hidden[:, sequence_steps - 1].cpu().numpy())
            indices.append(batch["center_index"].numpy())
    return np.concatenate(values), np.concatenate(indices)


def _f0_predictions(
    dynamics: torch.nn.Module,
    current: np.ndarray,
    horizons: Sequence[int],
    device: torch.device,
) -> np.ndarray:
    selected = torch.as_tensor([int(value) - 1 for value in horizons], device=device)
    values = []
    with torch.no_grad():
        for start in range(0, len(current), 2048):
            state = torch.from_numpy(current[start : start + 2048]).to(device)
            rollout = rollout_dynamics(dynamics, state, max(horizons))
            values.append(rollout.index_select(1, selected).cpu().numpy())
    return np.concatenate(values)


def _rank_weight(x: np.ndarray, y: np.ndarray, alpha: float, rank: int) -> np.ndarray:
    gram = x.T @ x
    weight = np.linalg.solve(
        gram + float(alpha) * np.eye(gram.shape[0], dtype=gram.dtype), x.T @ y
    )
    left, singular, right = np.linalg.svd(weight, full_matrices=False)
    return (left[:, :rank] * singular[:rank]) @ right[:rank]


def _objective(
    baseline: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    teacher: np.ndarray,
    velocity: np.ndarray,
    decoder_weight: np.ndarray,
    decoder_bias: np.ndarray,
) -> float:
    prediction = baseline + x @ weight
    decoded = prediction @ decoder_weight.T + decoder_bias
    return float(np.mean(np.square(prediction - teacher)) + np.mean(np.square(decoded - velocity)))


def _test_rows(
    f0: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    x: np.ndarray,
    weight: np.ndarray,
    scale: np.ndarray,
    device: torch.device,
) -> list[dict[str, Any]]:
    horizons = arrays["horizons"].tolist()
    current = arrays["history"][:, -1]
    initial_baseline = _f0_predictions(f0.dynamics, current, [1], device)[:, 0]
    first = initial_baseline + x @ weight
    predictions = []
    with torch.no_grad():
        for start in range(0, len(first), 2048):
            state = torch.from_numpy(first[start : start + 2048].astype(np.float32)).to(device)
            if max(horizons) > 1:
                remainder = rollout_dynamics(f0.dynamics, state, max(horizons) - 1)
                dense = torch.cat((state[:, None], remainder), dim=1)
            else:
                dense = state[:, None]
            selected = torch.as_tensor([value - 1 for value in horizons], device=device)
            predictions.append(dense.index_select(1, selected).cpu().numpy())
    prediction = np.concatenate(predictions)
    decoder_weight = f0.velocity_decoder.weight.detach().cpu().numpy()
    decoder_bias = f0.velocity_decoder.bias.detach().cpu().numpy()
    transition = transition_metric_rows(
        current, arrays["teacher"], prediction, decoder_weight, horizons
    )
    decoded = prediction @ decoder_weight.T + decoder_bias
    normalized = (prediction - arrays["teacher"]) / scale.reshape(1, 1, -1)
    rows = []
    for index, horizon in enumerate(horizons):
        rows.append(
            {
                **transition[index],
                "horizon_ms": 4 * int(horizon),
                "latent_nrmse": float(np.sqrt(np.mean(np.square(normalized[:, index])))),
                "behavior_mean_r2": regression_metrics(
                    arrays["velocity"][:, index], decoded[:, index]
                )["mean_r2"],
            }
        )
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    gate = root / "controlled_f_gate.json"
    if not gate.exists() or not _read_gate(gate):
        raise RuntimeError("Controlled-F gate is not open; write controlled_f_gate.json after Stages 2/4.")
    jobs = _jobs(root, args.job_scope, args.session)
    jobs = [job for index, job in enumerate(jobs) if index % args.num_shards == args.shard_index]
    device = resolve_device(args.device)
    ranks = [int(value) for value in config["f_structural"]["controlled_f_gate"]["causal_drive_dimensions"]]
    for row, seed in jobs:
        session = str(row["session_id"])
        output = root / "raw/controlled" / session / f"seed{seed}"
        if (output / "complete.json").exists() and not args.force:
            print(f"controlled session={session} seed={seed} skip=true", flush=True)
            continue
        local, aligned, _, _ = _prepare(config, root, session)
        f0, _ = _load_f0(local, root, session, seed, device)
        cache = root / "latent_cache" / session / f"seed{seed}"
        arrays = {split: load_split_arrays(cache / f"{split}.npz") for split in ("train", "validation", "test")}
        hidden = {}
        for split, sample_step in (("train", int(config["f_structural"]["training_sample_step"])), ("validation", int(config["f_structural"]["validation_sample_step"])), ("test", 1)):
            hidden[split], indices = _hidden(f0, aligned[split], local, device, sample_step)
            if not np.array_equal(indices, arrays[split]["indices"]):
                raise AssertionError(f"Causal hidden indices do not match latent cache: {session}/{split}")
        mean = hidden["train"].mean(axis=0)
        std = np.maximum(hidden["train"].std(axis=0), 1e-6)
        x = {split: (hidden[split] - mean) / std for split in hidden}
        one = {split: arrays[split]["horizons"].tolist().index(1) for split in arrays}
        baseline = {
            split: _f0_predictions(
                f0.dynamics, arrays[split]["history"][:, -1], [1], device
            )[:, 0]
            for split in arrays
        }
        residual = arrays["train"]["teacher"][:, one["train"]] - baseline["train"]
        decoder_weight = f0.velocity_decoder.weight.detach().cpu().numpy()
        decoder_bias = f0.velocity_decoder.bias.detach().cpu().numpy()
        results = []
        with np.load(cache / "train_latent_scale.npz") as value:
            scale = value["std"]
        for rank in ranks:
            candidates = []
            for alpha in RIDGE_ALPHAS:
                weight = _rank_weight(x["train"], residual, alpha, rank)
                score = _objective(
                    baseline["validation"],
                    x["validation"],
                    weight,
                    arrays["validation"]["teacher"][:, one["validation"]],
                    arrays["validation"]["velocity"][:, one["validation"]],
                    decoder_weight,
                    decoder_bias,
                )
                candidates.append((score, alpha, weight))
            score, alpha, weight = min(candidates, key=lambda value: value[0])
            results.append(
                {
                    "model_name": f"C1_causal_hidden_rank{rank}",
                    "rank": rank,
                    "selected_ridge_alpha": alpha,
                    "best_validation_objective": score,
                    "causal_drive_source": "current pre-latent GRU hidden from current/past spikes only",
                    "multi_step_drive_policy": "apply current causal drive on first transition only; no future neural input",
                    "test": {"horizons": _test_rows(f0, arrays["test"], x["test"], weight, scale, device)},
                }
            )
        output.mkdir(parents=True, exist_ok=True)
        write_json(
            output / "result.json",
            {
                "stage": "controlled_optional",
                "session_id": session,
                "stratum": row["stratum"],
                "abs_days": int(row["abs_days"]),
                "seed": seed,
                "encoder_dynamics_decoder_frozen": True,
                "future_behavior_or_neural_input_used_as_drive": False,
                "models": results,
            },
        )
        write_json(output / "complete.json", {"complete": True})
        print(f"controlled session={session} seed={seed} complete=true", flush=True)
    rows = []
    for path in sorted((root / "raw/controlled").glob("*/seed*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        for model in result["models"]:
            for metric in model["test"]["horizons"]:
                rows.append(
                    {
                        "session_id": result["session_id"],
                        "stratum": result["stratum"],
                        "abs_days": result["abs_days"],
                        "seed": result["seed"],
                        "model_name": model["model_name"],
                        "rank": model["rank"],
                        "selected_ridge_alpha": model["selected_ridge_alpha"],
                        "best_validation_objective": model["best_validation_objective"],
                        "split": "test",
                        **metric,
                    }
                )
    if rows:
        _write_csv(root / "controlled_models.csv", rows)


def _read_gate(path: Path) -> bool:
    value = json.loads(path.read_text(encoding="utf-8"))
    return bool(value.get("execute_controlled_f", False))


if __name__ == "__main__":
    main()
