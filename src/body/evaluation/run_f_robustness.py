"""Latent perturbation and local Jacobian diagnostics for selected F models."""

from __future__ import annotations



import argparse
import csv
import hashlib

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.data.odoherty_reaching import absolute_path, load_config  # noqa: E402
from src.body.evaluation.f_structural_pipeline import (  # noqa: E402
    load_split_arrays,
    predict_candidate,
)
from src.body.evaluation.reaching_metrics import regression_metrics  # noqa: E402
from src.body.evaluation.run_f_structural_candidates import (  # noqa: E402
    STAGE_MODELS,
    _build_model,
    _load_f0,
    _panel,
)
from src.body.models.reaching_decoders import rollout_dynamics  # noqa: E402
from src.body.trainers.reaching import resolve_device  # noqa: E402


ALL_MODELS = ["F0_deterministic_F4", *sum(STAGE_MODELS.values(), [])]
ROBUST_HORIZONS = [16, 32, 64, 96]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/reaching/f_structural_characterization.yaml")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--job-scope", choices=("seed0", "confirmatory", "all"), default="seed0")
    parser.add_argument("--session", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-noise-origins", type=int, default=5000)
    parser.add_argument("--jacobian-origins", type=int, default=64)
    parser.add_argument("--finite-horizon-origins", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _stage(name: str) -> str:
    for stage, names in STAGE_MODELS.items():
        if name in names:
            return stage
    raise ValueError(name)


def _load_model(
    name: str,
    config: Mapping[str, Any],
    root: Path,
    session: str,
    seed: int,
    f0: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
    if name == "F0_deterministic_F4":
        f0.dynamics.eval()
        return f0.dynamics, "F0"
    stage = _stage(name)
    checkpoint = root / "checkpoints" / stage / name / session / f"seed{seed}/best_checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    model = _build_model(name, f0, config).to(device)
    state = load_checkpoint(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, stage


def _jobs(root: Path, scope: str, sessions: Sequence[str] | None):
    selected = set(sessions or [])
    output = []
    for row in _panel(root / "session_panel.csv"):
        if selected and row["session_id"] not in selected:
            continue
        seeds = [0, 1, 2] if row["confirmatory_multiseed"] else [0]
        for seed in seeds:
            if scope == "seed0" and seed != 0:
                continue
            if scope == "confirmatory" and seed == 0:
                continue
            output.append((row, seed))
    return output


def _predict(
    model: torch.nn.Module,
    name: str,
    history: torch.Tensor,
    horizons: Sequence[int],
) -> tuple[torch.Tensor, list[int]]:
    if name != "F0_deterministic_F4":
        return predict_candidate(model, name, history, horizons)
    dense = rollout_dynamics(model, history[:, -1], max(horizons))
    index = torch.as_tensor([int(value) - 1 for value in horizons], device=history.device)
    return dense.index_select(1, index), [int(value) for value in horizons]


def _single_step(model: torch.nn.Module, name: str, history: torch.Tensor) -> torch.Tensor:
    if name == "F0_deterministic_F4":
        return model(history[:, -1])
    if name.startswith("T1_direct"):
        return model.step(history)
    if name == "T2_shared_multiscale":
        return model.direct(history[:, -1], 1)
    return model.step(history)


def _one_jacobian(
    model: torch.nn.Module, name: str, history: torch.Tensor
) -> np.ndarray:
    prefix = history[:-1].detach()
    current = history[-1].detach().requires_grad_(True)

    def function(value: torch.Tensor) -> torch.Tensor:
        current_history = torch.cat((prefix, value[None]), dim=0)[None]
        return _single_step(model, name, current_history)[0]

    return torch.autograd.functional.jacobian(function, current).detach().cpu().numpy()


def _finite_jacobian(
    model: torch.nn.Module, name: str, history: torch.Tensor, horizon: int
) -> np.ndarray:
    prefix = history[:-1].detach()
    current = history[-1].detach().requires_grad_(True)

    def function(value: torch.Tensor) -> torch.Tensor:
        current_history = torch.cat((prefix, value[None]), dim=0)[None]
        prediction, available = _predict(model, name, current_history, [horizon])
        if horizon not in available:
            raise ValueError(f"{name} does not support horizon {horizon}")
        return prediction[0, available.index(horizon)]

    return torch.autograd.functional.jacobian(function, current).detach().cpu().numpy()


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def _noise_rows(
    model: torch.nn.Module,
    name: str,
    arrays: Mapping[str, np.ndarray],
    scale: np.ndarray,
    decoder: torch.nn.Module,
    sigmas: Sequence[float],
    device: torch.device,
    max_origins: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    count = min(int(max_origins), len(arrays["history"]))
    indices = np.linspace(0, len(arrays["history"]) - 1, count).round().astype(int)
    history = torch.from_numpy(arrays["history"][indices]).to(device)
    requested = [value for value in ROBUST_HORIZONS if value in arrays["horizons"].tolist()]
    clean, available = _predict(model, name, history, requested)
    teacher_indices = [arrays["horizons"].tolist().index(value) for value in available]
    teacher = arrays["teacher"][indices][:, teacher_indices]
    velocity = arrays["velocity"][indices][:, teacher_indices]
    weight = decoder.weight.detach().cpu().numpy()
    bias = decoder.bias.detach().cpu().numpy()
    generator = torch.Generator(device=device).manual_seed(int(random_seed))
    fixed_noise = torch.randn(history[:, -1].shape, generator=generator, device=device)
    scale_tensor = torch.as_tensor(scale, dtype=history.dtype, device=device)
    clean_numpy = clean.cpu().numpy()
    rows = []
    for sigma in sigmas:
        perturbed_history = history.clone()
        perturbed_history[:, -1] += float(sigma) * fixed_noise * scale_tensor
        prediction, current_available = _predict(model, name, perturbed_history, available)
        if current_available != available:
            raise AssertionError("Available horizons changed during perturbation.")
        predicted = prediction.cpu().numpy()
        standardized_error = (predicted - teacher) / scale.reshape(1, 1, -1)
        standardized_deviation = (predicted - clean_numpy) / scale.reshape(1, 1, -1)
        decoded = predicted @ weight.T + bias
        for position, horizon in enumerate(available):
            behavior = regression_metrics(velocity[:, position], decoded[:, position])
            rows.append(
                {
                    "sigma_standardized": float(sigma),
                    "horizon_steps": int(horizon),
                    "horizon_ms": 4 * int(horizon),
                    "n_origins": count,
                    "latent_nrmse": float(np.sqrt(np.mean(np.square(standardized_error[:, position])))),
                    "behavior_mean_r2": behavior["mean_r2"],
                    "sensitivity_mean_latent_l2": float(
                        np.linalg.norm(predicted[:, position] - clean_numpy[:, position], axis=1).mean()
                    ),
                    "sensitivity_standardized_rms": float(
                        np.sqrt(np.mean(np.square(standardized_deviation[:, position])))
                    ),
                    "noise_definition": "z_t + sigma * N(0,I) * source-train per-dimension latent std",
                }
            )
    return rows


def _jacobian_rows(
    model: torch.nn.Module,
    name: str,
    arrays: Mapping[str, np.ndarray],
    device: torch.device,
    origins: int,
    finite_origins: int,
) -> list[dict[str, Any]]:
    histories = torch.from_numpy(arrays["history"]).to(device)
    one_indices = np.linspace(0, len(histories) - 1, min(origins, len(histories))).round().astype(int)
    one_singular, one_radius = [], []
    for index in one_indices:
        jacobian = _one_jacobian(model, name, histories[index])
        one_singular.append(float(np.linalg.svd(jacobian, compute_uv=False)[0]))
        one_radius.append(float(np.max(np.abs(np.linalg.eigvals(jacobian)))))
    transition_ms = int(name.replace("T1_direct", "")) if name.startswith("T1_direct") else 4
    rows = [
        {
            "diagnostic": "one_transition_exact_local_jacobian_wrt_current_state",
            "horizon_steps": transition_ms // 4,
            "horizon_ms": transition_ms,
            "n_origins": len(one_indices),
            "mean_spectral_norm": float(np.mean(one_singular)),
            "median_spectral_norm": float(np.median(one_singular)),
            "max_spectral_norm": float(np.max(one_singular)),
            "mean_spectral_radius": float(np.mean(one_radius)),
            "max_spectral_radius": float(np.max(one_radius)),
            "strict_lyapunov_exponent": False,
        }
    ]
    finite_indices = np.linspace(
        0, len(histories) - 1, min(finite_origins, len(histories))
    ).round().astype(int)
    for horizon in ROBUST_HORIZONS:
        try:
            values = []
            for index in finite_indices:
                jacobian = _finite_jacobian(model, name, histories[index], horizon)
                values.append(float(np.linalg.svd(jacobian, compute_uv=False)[0]))
        except ValueError:
            continue
        rows.append(
            {
                "diagnostic": "finite_horizon_exact_local_jacobian_wrt_initial_current_state",
                "horizon_steps": horizon,
                "horizon_ms": 4 * horizon,
                "n_origins": len(finite_indices),
                "mean_spectral_norm": float(np.mean(values)),
                "median_spectral_norm": float(np.median(values)),
                "max_spectral_norm": float(np.max(values)),
                "mean_spectral_radius": float("nan"),
                "max_spectral_radius": float("nan"),
                "strict_lyapunov_exponent": False,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    unknown = sorted(set(args.model).difference(ALL_MODELS))
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")
    config, _ = load_config(args.config)
    root = absolute_path(config["outputs"]["f_structural_root"])
    jobs = _jobs(root, args.job_scope, args.session)
    expanded = [(row, seed, name) for row, seed in jobs for name in args.model]
    expanded = [job for index, job in enumerate(expanded) if index % args.num_shards == args.shard_index]
    device = resolve_device(args.device)
    for row, seed, name in expanded:
        session = str(row["session_id"])
        output = root / "raw/robustness" / name / session / f"seed{seed}"
        if (output / "complete.json").exists() and not args.force:
            print(f"robustness model={name} session={session} seed={seed} skip=true", flush=True)
            continue
        contract = _read_json(root / "session_contracts" / f"{session}.json")
        local = dict(config)
        local["data"] = dict(config["data"])
        local["data"]["neural_region"] = "M1"
        local["data"]["channel_registry"] = contract["channel_registry"]
        f0, _ = _load_f0(local, root, session, seed, device)
        model, stage = _load_model(name, local, root, session, seed, f0, device)
        cache = root / "latent_cache" / session / f"seed{seed}"
        arrays = load_split_arrays(cache / "test.npz")
        with np.load(cache / "train_latent_scale.npz") as value:
            scale = value["std"]
        identifier = int.from_bytes(
            hashlib.sha256(f"{session}:{seed}:{name}".encode()).digest()[:4], "little"
        )
        noise = _noise_rows(
            model,
            name,
            arrays,
            scale,
            f0.velocity_decoder,
            config["f_structural"]["perturbation_sigma"],
            device,
            args.max_noise_origins,
            identifier,
        )
        jacobian = _jacobian_rows(
            model, name, arrays, device, args.jacobian_origins, args.finite_horizon_origins
        )
        output.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": session,
            "stratum": row["stratum"],
            "abs_days": int(row["abs_days"]),
            "seed": seed,
            "model_name": name,
            "stage": stage,
            "predictive_mean_used_for_stochastic_model": name.startswith("S"),
            "noise_rows": noise,
            "jacobian_rows": jacobian,
        }
        (output / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (output / "complete.json").write_text(json.dumps({"complete": True}, indent=2), encoding="utf-8")
        print(f"robustness model={name} session={session} seed={seed} complete=true", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    noise_rows, jacobian_rows = [], []
    for path in sorted((root / "raw/robustness").glob("*/*/seed*/result.json")):
        result = _read_json(path)
        common = {
            "session_id": result["session_id"],
            "stratum": result["stratum"],
            "abs_days": result["abs_days"],
            "seed": result["seed"],
            "model_name": result["model_name"],
        }
        noise_rows.extend([{**common, **row} for row in result["noise_rows"]])
        jacobian_rows.extend([{**common, **row} for row in result["jacobian_rows"]])
    if noise_rows:
        _write_csv(root / "noise_robustness.csv", noise_rows)
    if jacobian_rows:
        _write_csv(root / "jacobian_stability.csv", jacobian_rows)


if __name__ == "__main__":
    main()
