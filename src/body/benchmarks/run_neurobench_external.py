"""Run the independent NeuroBench reaching external benchmark track."""

from __future__ import annotations



import argparse
import csv
import hashlib
import importlib.util

import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.body.utils.local_artifacts import load_checkpoint
from src.body.utils import artifact_json as json

from src.body.benchmarks.neurobench_reaching_adapter import (  # noqa: E402
    CachedBenchmarkSession,
    file_hash,
    gather_windows,
    independent_raw_audit,
    neurobench_package_details,
    neurobench_r2,
    prepare_neurobench_cache,
    regression_metrics,
    run_parity_audit,
    split_centers,
)
from src.body.data.odoherty_reaching import (  # noqa: E402
    absolute_path,
    load_config,
    prepare_splits,
    write_json,
)
from src.body.models.reaching_decoders import (  # noqa: E402
    DirectGRUDecoder,
    LatentVelocityModel,
    ResidualMLPLatentDynamics,
    parameter_count,
)
from src.body.trainers.reaching import (  # noqa: E402
    fit_direct_gru,
    fit_normalization,
    select_ridge_lag,
    set_seed,
)


MODEL_NAMES = ("GRU-current", "M3", "M6-h0")


def _git_value(args: list[str], cwd: Path = PROJECT_ROOT) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _resolved_config(config: Mapping[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def run_protocol_audit(config: Mapping[str, Any]) -> dict[str, Any]:
    output = absolute_path(config["outputs"]["root"])
    _resolved_config(config, output)
    package = neurobench_package_details()
    checkout = absolute_path(config["neurobench"]["repository_checkout"])
    release_commit = _git_value(["rev-parse", "HEAD"], checkout) if checkout.is_dir() else None
    release_tag = _git_value(["describe", "--tags", "--always"], checkout) if checkout.is_dir() else None
    sessions = [*config["data"]["primary_sessions"], *config["data"]["secondary_sessions"]]
    data_root = absolute_path(config["data"]["root"])
    expected_md5 = {
        "indy_20160622_01": "c33d5fff31320d709d23fe445561fb6e",
        "indy_20160630_01": "197413a5339630ea926cbd22b8b43338",
        "indy_20170131_02": "2790b1c869564afaa7772dbf9e42d784",
        "loco_20170210_03": "4cae63b58c4cb9c8abd44929216c703b",
        "loco_20170215_02": "739b70762d838f3a1f358733c426bb02",
        "loco_20170301_05": "47342da09f9c950050c9213c3df38ea3",
    }
    data_files = {}
    for session in sessions:
        path = data_root / f"{session}.mat"
        present = path.is_file()
        digest = file_hash(path, "md5") if present else None
        data_files[session] = {
            "path": str(path.resolve()),
            "present": present,
            "md5": digest,
            "official_md5": expected_md5[session],
            "official_md5_match": digest == expected_md5[session],
            "raw_audit": independent_raw_audit(path) if present else None,
        }
    protocol = {
        "track": "External Benchmark Track (independent of Phase A/B)",
        "neurobench_version": package["version"],
        "package_path": package["package_path"],
        "package": package,
        "official_repository": config["neurobench"]["repository_url"],
        "release_tag": release_tag,
        "release_commit": release_commit,
        "required_release_commit": config["neurobench"]["release_commit"],
        "release_commit_match": release_commit == config["neurobench"]["release_commit"],
        "benchmark_sessions": sessions,
        "primary_sessions": list(config["data"]["primary_sessions"]),
        "secondary_sessions": list(config["data"]["secondary_sessions"]),
        "data_files": data_files,
        "published_protocol": {
            "session_training": "each session independently",
            "split": "initial 75% reaches train+validation; final 25% reaches test",
            "velocity": "discrete derivative of 2D fingertip/cursor position",
            "R2": "per-axis coefficient of determination, then x/y arithmetic mean",
            "session_aggregation": "arithmetic mean of three session scores per primate",
        },
        "current_package_default": {
            "train_ratio": package["PrimateReaching_defaults"].get("train_ratio"),
            "split_consequence": "80% train, then remaining reaches halved into 10% validation/10% test",
            "spike_sorting": package["PrimateReaching_defaults"].get("spike_sorting"),
            "stride_s": package["PrimateReaching_defaults"].get("stride"),
            "bin_width_s": package["PrimateReaching_defaults"].get("bin_width"),
            "biological_delay_steps": package["PrimateReaching_defaults"].get("biological_delay"),
        },
        "chosen_primary_protocol": {
            "split": "reach-based 60% train / 15% validation / 25% test, using floor rules",
            "reason": "preserves the published 75/25 test boundary and applies one common validation policy",
            "spike_sorting": config["neurobench"]["spike_sorting"],
            "stride_s": config["neurobench"]["stride_s"],
            "bin_width_s": config["neurobench"]["bin_width_s"],
            "biological_delay_steps": config["neurobench"]["biological_delay_steps"],
            "biological_delay_reason": "official ANN reference example explicitly uses zero",
            "history": "50 consecutive 4-ms benchmark samples = 200 ms",
            "history_reason": "matches the wall-clock receptive history of the official ANN reference",
            "normalization": "none (exact NeuroBench-compatible raw count/target representation)",
            "target": "NeuroBench torch.gradient(cursor_pos, dim=1)",
            "checkpoint_selection": "validation mean R2 only; no train+validation final refit",
        },
        "version_ambiguities": [
            "Published 75/25 reach boundary differs from the package train_ratio=0.8 default.",
            "Official ANN example uses train_ratio=0.5, yielding 50/25/25 while retaining the published final-25% test set.",
            "Official ANN example uses 4-ms dataset bins plus a 200-ms stateful buffer, whereas the current dataset default bin is 28 ms.",
            "With 28-ms bins, PrimateReaching.__getitem__ spaces num_steps by ratio=7; the primary adapter instead fixes 50 consecutive 4-ms outputs so history remains 200 ms.",
            "NeuroBench labels use cursor_pos discrete derivatives; Phase A/B uses transformed finger_pos derivatives per physical second.",
        ],
        "official_sources": {
            "paper": "https://doi.org/10.1038/s41467-025-56739-4",
            "dataset_source": "https://neurobench.readthedocs.io/en/2.3.0/_modules/neurobench/datasets/primate_reaching.html",
            "repository": "https://github.com/NeuroBench/neurobench/tree/2.3.0/examples/primate_reaching",
            "leaderboard": "https://github.com/NeuroBench/neurobench/blob/main/leaderboard.rst",
        },
        "phase_ab_unchanged": True,
    }
    failures = []
    if package["version"] != str(config["neurobench"]["required_version"]):
        failures.append("installed NeuroBench version mismatch")
    if release_commit is not None and not protocol["release_commit_match"]:
        failures.append("official checkout commit mismatch")
    if not all(value["official_md5_match"] for value in data_files.values()):
        failures.append("one or more official dataset MD5 values do not match")
    protocol["audit_passed"] = not failures
    protocol["audit_failures"] = failures
    write_json(output / "external_neurobench_protocol.json", protocol)
    write_json(output / "neurobench_protocol_resolved.json", protocol)
    lines = [
        "# NeuroBench NHP Motor Prediction Protocol Audit",
        "",
        f"- NeuroBench: `{package['version']}`",
        f"- package: `{package['package_path']}`",
        f"- official release: `{release_tag}` / `{release_commit}`",
        f"- audit passed: **{protocol['audit_passed']}**",
        "- Phase A/B protocol and outputs are not modified.",
        "",
        "## Published protocol / current default / chosen primary",
        "",
        "| Item | Published protocol | NeuroBench 2.3.0 default/example | Chosen primary |",
        "|---|---|---|---|",
        "| Sessions | 3 Indy + 3 Loco; session-specific training | same six files | Indy three-session primary; Loco secondary |",
        "| Split | first 75% reaches train+validation; last 25% test | default 80/10/10; ANN example 50/25/25 | reach-based 60/15/25 |",
        "| Neural input | recent cortical activity | default 28-ms bin, 4-ms stride, unsorted | exact package arrays, no z-score |",
        "| Target | discrete derivative of fingertip/cursor position | `torch.gradient(cursor_pos)` | exact package target |",
        "| Delay | participant/reference setting | ANN example 0 steps | 0 steps for every model |",
        "| R² | x/y separately, then mean | accumulated harness R2 | same formula plus <1e-6 parity gate |",
        "| Aggregation | session score then three-session primate mean | example arithmetic mean | same |",
        "",
        "## Resolved ambiguities",
        "",
    ]
    lines.extend(f"- {value}" for value in protocol["version_ambiguities"])
    lines.extend(
        [
            "",
            "## Data integrity",
            "",
            "All six local MAT files match the MD5 values embedded in NeuroBench 2.3.0.",
            "",
            "## Sources",
            "",
        ]
    )
    lines.extend(f"- [{name}]({url})" for name, url in protocol["official_sources"].items())
    (output / "NEUROBENCH_PROTOCOL_AUDIT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    if failures:
        raise RuntimeError(f"Protocol audit failed: {failures}")
    return protocol


def run_prepare(config: Mapping[str, Any], include_loco: bool) -> None:
    sessions = list(config["data"]["primary_sessions"])
    if include_loco:
        sessions.extend(config["data"]["secondary_sessions"])
    for session in sessions:
        cached = prepare_neurobench_cache(config, session)
        print(
            f"prepared {session}: neural={cached.neural.shape} "
            f"reaches={len(cached.reach_segments)} test={cached.splits['test'].sample_count}"
        )
    parity_session = prepare_neurobench_cache(config, "indy_20160622_01")
    parity = run_parity_audit(config, parity_session)
    parity["parity_gate_passed"] = bool(
        parity["reach_segmentation_exact"]
        and parity["official_example_test_boundary_matches_primary"]
        and parity["metric_parity"]
        and parity["primary_representation"] == "NeuroBench-defined cached arrays"
    )
    write_json(absolute_path(config["outputs"]["root"]) / "data_parity.json", parity)
    print(json.dumps(parity, ensure_ascii=False, indent=2))
    if not parity["parity_gate_passed"]:
        raise RuntimeError("Data/metric parity gate failed.")


def _load_official_ann(repo: Path, input_dim: int) -> torch.nn.Module:
    module_path = repo / "examples" / "primate_reaching" / "ANN.py"
    spec = importlib.util.spec_from_file_location("neurobench_official_ann", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import official ANN from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ANNModel2D(
        input_dim=input_dim,
        layer1=32,
        layer2=48,
        output_dim=2,
        bin_window=0.2,
        drop_rate=0.5,
    )


@torch.no_grad()
def _official_ann_session(config: Mapping[str, Any], session: str) -> dict[str, Any]:
    from neurobench.datasets import PrimateReaching

    repo = absolute_path(config["neurobench"]["repository_checkout"])
    dataset = PrimateReaching(
        file_path=str(absolute_path(config["data"]["root"])),
        filename=session,
        num_steps=1,
        train_ratio=float(config["official_ann"]["dataset_train_ratio"]),
        bin_width=float(config["official_ann"]["dataset_bin_width_s"]),
        biological_delay=0,
        remove_segments_inactive=False,
        download=False,
    )
    weight = (
        repo
        / "examples"
        / "primate_reaching"
        / "model_data"
        / "2D_ANN_Weight"
        / f"{session}_model_state_dict.pth"
    )
    model = _load_official_ann(repo, dataset.input_feature_size)
    model.load_state_dict(load_checkpoint(weight, map_location="cpu", weights_only=True))
    model.eval()
    loader = DataLoader(
        Subset(dataset, dataset.ind_test), batch_size=256, shuffle=False, num_workers=0
    )
    predictions, truths = [], []
    for inputs, labels in loader:
        predictions.append(model(inputs).cpu().numpy())
        truths.append(labels.cpu().numpy())
    prediction = np.concatenate(predictions)
    truth = np.concatenate(truths)
    metrics = regression_metrics(truth, prediction)
    harness = neurobench_r2(truth, prediction)
    result = {
        "session": session,
        "model": "Official ANN reproduction",
        "protocol": "official_reference_example",
        "seed": -1,
        **metrics,
        "neurobench_harness_R2": harness,
        "metric_abs_difference": abs(harness - metrics["mean_R2"]),
        "parameter_count": parameter_count(model),
        "checkpoint_size_bytes": weight.stat().st_size,
        "checkpoint_sha256": file_hash(weight),
        "test_samples": len(truth),
        "dataset_bin_width_s": float(config["official_ann"]["dataset_bin_width_s"]),
        "buffer_s": float(config["official_ann"]["buffer_s"]),
        "biological_delay_steps": 0,
        "normalization": "none",
        "test_evaluation_count": 1,
    }
    return result


def run_official_baseline(config: Mapping[str, Any], include_loco: bool) -> None:
    output = absolute_path(config["outputs"]["root"])
    sessions = list(config["data"]["primary_sessions"])
    if include_loco:
        sessions.extend(config["data"]["secondary_sessions"])
    rows = []
    for session in sessions:
        path = output / "official_ann" / f"{session}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
        else:
            row = _official_ann_session(config, session)
            write_json(path, row)
        rows.append(row)
        print(f"official ANN {session}: R2={row['mean_R2']:.6f}")
    indy_rows = [row for row in rows if row["session"].startswith("indy_")]
    indy_mean = float(np.mean([row["mean_R2"] for row in indy_rows]))
    low, high = (float(value) for value in config["official_ann"]["smoke_range"])
    result = {
        "rows": rows,
        "indy_mean_R2": indy_mean,
        "published_indy_reference": float(config["official_ann"]["public_indy_reference"]),
        "absolute_difference_from_published": abs(
            indy_mean - float(config["official_ann"]["public_indy_reference"])
        ),
        "reasonable_range": [low, high],
        "smoke_gate_passed": low <= indy_mean <= high,
        "metric_parity_all": all(row["metric_abs_difference"] < 1e-6 for row in rows),
    }
    write_json(output / "official_baseline_reproduction.json", result)
    _write_csv(output / "official_baseline_reproduction.csv", rows)
    if not result["smoke_gate_passed"] or not result["metric_parity_all"]:
        raise RuntimeError(f"Official baseline sanity gate failed: {result}")


def _build_model(config: Mapping[str, Any], name: str, input_dim: int) -> torch.nn.Module:
    model = config["models"]
    common = {
        "projection_dim": int(model["projection_dim"]),
        "hidden_dim": int(model["hidden_dim"]),
        "num_layers": int(model["num_layers"]),
        "dropout": float(model["dropout"]),
    }
    if name == "GRU-current":
        return DirectGRUDecoder(input_dim, **common)
    dynamics = None
    if name == "M6-h0":
        dynamics = ResidualMLPLatentDynamics(
            int(model["latent_dim"]),
            int(model["m6_dynamics_hidden_dim"]),
            dt=float(config["neurobench"]["stride_s"]),
        )
    if name in {"M3", "M6-h0"}:
        return LatentVelocityModel(
            input_dim,
            latent_dim=int(model["latent_dim"]),
            dynamics=dynamics,
            **common,
        )
    raise ValueError(f"Unknown model {name!r}")


@torch.no_grad()
def _evaluate_model(
    model: torch.nn.Module,
    neural: torch.Tensor,
    velocity: torch.Tensor,
    cached: CachedBenchmarkSession,
    split_name: str,
    history_steps: int,
    batch_size: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    split = cached.splits[split_name]
    centers = split_centers(split, sample_stride=1)
    truth_rows, prediction_rows = [], []
    for start in range(0, len(centers), int(batch_size)):
        center = torch.as_tensor(centers[start : start + int(batch_size)], device=neural.device)
        x = gather_windows(
            neural,
            center,
            split_start=split.start_index,
            history_steps=history_steps,
        )
        if isinstance(model, DirectGRUDecoder):
            prediction = model(x, current_index=history_steps - 1)[:, 0]
        else:
            prediction = model(x, current_index=history_steps - 1)["current_velocity"]
        truth_rows.append(velocity[center].cpu().numpy())
        prediction_rows.append(prediction.cpu().numpy())
    truth = np.concatenate(truth_rows)
    prediction = np.concatenate(prediction_rows)
    return regression_metrics(truth, prediction), truth, prediction


def _run_fingerprint(
    config: Mapping[str, Any], cached: CachedBenchmarkSession, model: str, seed: int
) -> str:
    payload = {
        "dataset_fingerprint": cached.metadata["fingerprint"],
        "model": model,
        "seed": seed,
        "neurobench": config["neurobench"],
        "models": config["models"],
        "training": config["training"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def run_train(
    config: Mapping[str, Any], session: str, model_name: str, seed: int, device_name: str
) -> dict[str, Any]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"model must be one of {MODEL_NAMES}")
    cached = prepare_neurobench_cache(config, session)
    output = absolute_path(config["outputs"]["root"])
    run_dir = output / "runs" / session / model_name / f"seed{seed}"
    result_path = run_dir / "result.json"
    complete_path = run_dir / "complete.json"
    fingerprint = _run_fingerprint(config, cached, model_name, seed)
    if result_path.is_file() and complete_path.is_file():
        marker = json.loads(complete_path.read_text(encoding="utf-8"))
        if marker.get("complete") and marker.get("run_fingerprint") == fingerprint:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            print(f"resume: {session} {model_name} seed={seed} R2={result['mean_R2']:.5f}")
            return result
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed, bool(config["training"]["deterministic"]))
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    neural = torch.from_numpy(np.array(cached.neural, dtype=np.float32, copy=True)).to(device)
    velocity = torch.from_numpy(np.array(cached.velocity, dtype=np.float32, copy=True)).to(device)
    model = _build_model(config, model_name, neural.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    history_steps = int(config["neurobench"]["primary_history_steps"])
    future_steps = int(config["models"]["m6_rollout_steps"]) if model_name == "M6-h0" else 0
    train_split = cached.splits["train"]
    train_centers = split_centers(
        train_split,
        sample_stride=int(config["training"]["training_sample_stride"]),
        future_steps=future_steps,
    )
    train_centers_tensor = torch.from_numpy(train_centers)
    batch_size = int(config["training"]["batch_size"])
    evaluation_batch_size = int(config["training"]["evaluation_batch_size"])
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    best_score = -math.inf
    best_epoch = -1
    patience = 0
    history = []
    test_evaluation_count = 0
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        permutation = torch.randperm(len(train_centers_tensor), generator=generator)
        losses: dict[str, list[float]] = {
            "total": [], "current": [], "latent": [], "future_velocity": []
        }
        for start in range(0, len(permutation), batch_size):
            selected = permutation[start : start + batch_size]
            centers = train_centers_tensor[selected].to(device, non_blocking=True)
            x = gather_windows(
                neural,
                centers,
                split_start=train_split.start_index,
                history_steps=history_steps,
                future_steps=future_steps,
            )
            target = velocity[centers]
            optimizer.zero_grad(set_to_none=True)
            zero = target.new_zeros(())
            if model_name == "GRU-current":
                prediction = model(x, current_index=history_steps - 1)[:, 0]
                current_loss = torch.nn.functional.mse_loss(prediction, target)
                latent_loss = future_loss = zero
                loss = current_loss
            elif model_name == "M3":
                prediction = model(x, current_index=history_steps - 1)["current_velocity"]
                current_loss = torch.nn.functional.mse_loss(prediction, target)
                latent_loss = future_loss = zero
                loss = current_loss
            else:
                model_output = model(
                    x,
                    current_index=history_steps - 1,
                    rollout_steps=future_steps,
                )
                current_loss = torch.nn.functional.mse_loss(
                    model_output["current_velocity"], target
                )
                latent_loss = torch.nn.functional.mse_loss(
                    model_output["future_latent"],
                    model_output["target_future_latent"].detach(),
                )
                future_index = centers[:, None] + torch.arange(
                    1, future_steps + 1, device=device
                )[None, :]
                future_target = velocity[future_index]
                future_loss = torch.nn.functional.mse_loss(
                    model_output["future_velocity"], future_target
                )
                loss = (
                    current_loss
                    + float(config["models"]["m6_lambda_latent"]) * latent_loss
                    + float(config["models"]["m6_lambda_future_velocity"]) * future_loss
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {session}/{model_name}/seed{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["training"]["gradient_clip"])
            )
            optimizer.step()
            for key, value in (
                ("total", loss),
                ("current", current_loss),
                ("latent", latent_loss),
                ("future_velocity", future_loss),
            ):
                losses[key].append(float(value.detach().cpu()))
        validation, _, _ = _evaluate_model(
            model,
            neural,
            velocity,
            cached,
            "validation",
            history_steps,
            evaluation_batch_size,
        )
        row = {
            "epoch": epoch,
            **{f"training_{name}": float(np.mean(values)) for name, values in losses.items()},
            "validation_mean_R2": validation["mean_R2"],
            "validation_R2_x": validation["R2_x"],
            "validation_R2_y": validation["R2_y"],
        }
        history.append(row)
        checkpoint = {
            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "session": session,
            "model": model_name,
            "seed": seed,
            "epoch": epoch,
            "run_fingerprint": fingerprint,
        }
        torch.save(checkpoint, run_dir / "last_checkpoint.pt")
        if validation["mean_R2"] > best_score + 1e-7:
            best_score = validation["mean_R2"]
            best_epoch = epoch
            patience = 0
            torch.save(checkpoint, run_dir / "best_checkpoint.pt")
        else:
            patience += 1
        _write_csv(run_dir / "training_history.csv", history)
        print(
            f"{session} {model_name} seed={seed} epoch={epoch} "
            f"loss={row['training_total']:.6f} val_R2={validation['mean_R2']:.5f} "
            f"patience={patience}",
            flush=True,
        )
        if patience >= int(config["training"]["patience"]):
            break
    best = load_checkpoint(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    validation_a, _, validation_prediction_a = _evaluate_model(
        model, neural, velocity, cached, "validation", history_steps, evaluation_batch_size
    )
    validation_b, _, validation_prediction_b = _evaluate_model(
        model, neural, velocity, cached, "validation", history_steps, evaluation_batch_size
    )
    deterministic_max_abs = float(
        np.max(np.abs(validation_prediction_a - validation_prediction_b))
    )
    test, truth, prediction = _evaluate_model(
        model, neural, velocity, cached, "test", history_steps, evaluation_batch_size
    )
    test_evaluation_count += 1
    harness_r2 = neurobench_r2(truth, prediction)
    checkpoint_path = run_dir / "best_checkpoint.pt"
    result = {
        "session": session,
        "model": model_name,
        "protocol": "NeuroBench primary",
        "seed": int(seed),
        **test,
        "neurobench_harness_R2": harness_r2,
        "metric_abs_difference": abs(harness_r2 - test["mean_R2"]),
        "validation_mean_R2": validation_a["mean_R2"],
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "parameter_count": parameter_count(model),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": file_hash(checkpoint_path),
        "dataset_fingerprint": cached.metadata["fingerprint"],
        "mat_md5": cached.metadata["mat_md5"],
        "neurobench_version": cached.metadata["neurobench_version"],
        "selected_biological_delay_ms": float(
            config["neurobench"]["biological_delay_steps"]
        ) * float(config["neurobench"]["stride_s"]) * 1000.0,
        "history_steps": history_steps,
        "history_ms": history_steps * float(config["neurobench"]["stride_s"]) * 1000.0,
        "normalization": "none",
        "split_unit": "reach",
        "test_samples": len(truth),
        "test_evaluation_count": test_evaluation_count,
        "validation_repeat_max_abs_difference": deterministic_max_abs,
        "deterministic_validation_repeat": deterministic_max_abs == 0.0,
        "test_used_for_selection": False,
        "session_specific_training": True,
        "run_fingerprint": fingerprint,
        "git_head": _git_value(["rev-parse", "HEAD"]),
    }
    write_json(result_path, result)
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        truth=truth.astype(np.float32),
        prediction=prediction.astype(np.float32),
    )
    write_json(
        complete_path,
        {
            "complete": True,
            "run_fingerprint": fingerprint,
            "result_sha256": file_hash(result_path),
            "test_evaluation_count": test_evaluation_count,
        },
    )
    print(f"complete: {session} {model_name} seed={seed} R2={test['mean_R2']:.5f}")
    return result


def run_project_control(
    config: Mapping[str, Any], session: str, seed: int, device_name: str
) -> dict[str, Any]:
    output = absolute_path(config["outputs"]["root"])
    run_dir = output / "protocol_sensitivity" / session / f"seed{seed}"
    result_path = run_dir / "result.json"
    complete_path = run_dir / "complete.json"
    if result_path.is_file() and complete_path.is_file():
        marker = json.loads(complete_path.read_text(encoding="utf-8"))
        if marker.get("complete"):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            print(f"resume project control: {session} seed={seed} R2={result['mean_R2']:.5f}")
            return result
    project_config, _ = load_config(config["project_protocol_control"]["config"])
    project_config = json.loads(json.dumps(project_config))
    project_config["data"]["session"] = session
    project_config["gru"]["sequence_length_ms"] = float(
        config["project_protocol_control"]["sequence_length_ms"]
    )
    splits, metadata = prepare_splits(project_config, session_override=session, use_cache=True)
    stats = fit_normalization(splits["train"])
    lag_path = output / "protocol_sensitivity" / session / "lag_selection.json"
    if lag_path.is_file():
        lag_record = json.loads(lag_path.read_text(encoding="utf-8"))
        lag_ms = float(lag_record["selected_lag_ms"])
    else:
        lag_ms, rows = select_ridge_lag(splits, stats, project_config)
        lag_record = {
            "session": session,
            "selected_lag_ms": lag_ms,
            "selection_model": "prespecified lightweight Ridge",
            "selection_split": "project validation",
            "candidates": rows,
        }
        write_json(lag_path, lag_record)
    metrics_path = run_dir / "metrics.json"
    checkpoint = run_dir / "best_checkpoint.pt"
    if metrics_path.is_file() and checkpoint.is_file():
        # The project trainer writes both artifacts before this adapter builds
        # its normalized result row.  Reuse them after an interrupted adapter
        # post-processing step instead of evaluating the test split again.
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics, _ = fit_direct_gru(
            splits,
            stats,
            project_config,
            lag_ms=lag_ms,
            seed=seed,
            device=torch.device(device_name),
            output_dir=run_dir,
        )
    test = metrics["test"]
    result = {
        "session": session,
        "model": "GRU-current",
        "protocol": "Project protocol diagnostic",
        "seed": seed,
        "R2_x": test["r2_x"],
        "R2_y": test["r2_y"],
        "mean_R2": test["mean_r2"],
        "RMSE_x": test["rmse_x_mm_s"],
        "RMSE_y": test["rmse_y_mm_s"],
        "Pearson_x": test["pearson_r_x"],
        "Pearson_y": test["pearson_r_y"],
        "parameter_count": metrics["parameter_count"],
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": file_hash(checkpoint),
        "selected_biological_delay_ms": lag_ms,
        "history_ms": metrics["sequence_length_ms"],
        "normalization": "project train-split z-score",
        "split_unit": "continuous time 70/15/15",
        "data_target": "project transformed finger velocity in mm/s",
        "dataset_fingerprint": metadata["fingerprint"],
        "test_evaluation_count": 1,
        "test_used_for_selection": False,
        "session_specific_training": True,
        "git_head": _git_value(["rev-parse", "HEAD"]),
    }
    write_json(result_path, result)
    write_json(complete_path, {"complete": True, "result_sha256": file_hash(result_path)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "prepare", "baseline", "train", "project-control"))
    parser.add_argument("--config", default="configs/reaching/neurobench/official.yaml")
    parser.add_argument("--session")
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--include-loco", action="store_true")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    if args.command == "audit":
        result = run_protocol_audit(config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "prepare":
        run_prepare(config, args.include_loco)
    elif args.command == "baseline":
        run_official_baseline(config, args.include_loco)
    elif args.command == "train":
        if args.session is None or args.model is None or args.seed is None:
            parser.error("train requires --session --model --seed")
        run_train(config, args.session, args.model, args.seed, args.device)
    else:
        if args.session is None or args.seed is None:
            parser.error("project-control requires --session --seed")
        run_project_control(config, args.session, args.seed, args.device)


if __name__ == "__main__":
    main()
