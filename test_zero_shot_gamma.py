"""Compare zero-shot VoxTell decoder gamma transforms without adaptation.

Example:
    /home/ubuntu/anaconda3/envs/voxtell/bin/python test_zero_shot_gamma.py \
        --config config/train3d.cfg
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from utils import parse_config, set_random


@dataclass(frozen=True)
class GammaCombination:
    name: str
    gammas: tuple[float | None, ...]


# The existing 0.5/0.7/1.5 transforms are deliberately kept as a reference.
# The other combinations concentrate around identity because the HBP zero-shot
# results show that the unmodified decoder currently performs best.
DEFAULT_COMBINATIONS = (
    GammaCombination("screen_bright1", (None, 1.02, 1.05, 1.08)),
    GammaCombination("screen_bright2", (None, 1.03, 1.06, 1.10)),
    GammaCombination("screen_bright3", (None, 1.04, 1.06, 1.08)),
)


def _gamma_label(gamma: float | None) -> str:
    return "identity" if gamma is None else f"{gamma:g}"


def _gamma_json(gammas: tuple[float | None, ...]) -> str:
    return json.dumps(list(gammas), separators=(",", ":"))


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "gamma_search"


def _parse_gamma(value: str) -> float | None:
    lowered = value.strip().lower()
    if lowered in {"none", "identity", "id", "original"}:
        return None
    gamma = float(value)
    if gamma <= 0:
        raise argparse.ArgumentTypeError(f"Gamma must be positive, got {value!r}")
    return gamma


def _parse_combination(spec: str, num_decoders: int) -> GammaCombination:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            "A custom combination must use NAME=G0,G1,..., for example "
            "mild=identity,0.95,1.05,0.9"
        )
    name, values = spec.split("=", 1)
    name = _safe_name(name)
    gammas = tuple(_parse_gamma(value) for value in values.split(","))
    if len(gammas) != num_decoders:
        raise argparse.ArgumentTypeError(
            f"Combination {name!r} has {len(gammas)} gamma values, "
            f"but num_decoders={num_decoders}."
        )
    return GammaCombination(name, gammas)


def _select_combinations(
    custom_specs: list[str] | None,
    num_decoders: int,
) -> list[GammaCombination]:
    if custom_specs:
        combinations = [_parse_combination(spec, num_decoders) for spec in custom_specs]
    else:
        if num_decoders != 4:
            raise ValueError(
                "The built-in gamma combinations require num_decoders=4. "
                "Pass one or more --combo arguments for a different decoder count."
            )
        combinations = list(DEFAULT_COMBINATIONS)

    names = [combination.name for combination in combinations]
    if len(names) != len(set(names)):
        raise ValueError(f"Combination names must be unique, got {names}")
    return combinations


def _read_completed_cases(path: Path, expected_rows_per_case: int) -> set[str]:
    if not path.exists():
        return set()
    counts: dict[str, int] = defaultdict(int)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            counts[row["case"]] += 1
    return {case for case, count in counts.items() if count >= expected_rows_per_case}


def _append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _read_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _write_rows(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(
    per_case_rows: list[dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in per_case_rows:
        key = (row["combination"], row["gammas"], row["threshold"], row["output"])
        grouped[key].append(row)

    summary_rows = []
    for (combination, gammas, threshold, output), rows in grouped.items():
        dice = np.asarray([float(row["dice"]) for row in rows], dtype=np.float64)
        iou = np.asarray([float(row["iou"]) for row in rows], dtype=np.float64)
        summary_rows.append(
            {
                "combination": combination,
                "gammas": gammas,
                "threshold": threshold,
                "output": output,
                "mean_dice": float(dice.mean()),
                "std_dice": float(dice.std()),
                "min_dice": float(dice.min()),
                "max_dice": float(dice.max()),
                "mean_iou": float(iou.mean()),
                "num_cases": len(rows),
            }
        )
    summary_rows.sort(
        key=lambda row: (
            float(row["threshold"]),
            row["output"] != "ensemble",
            -float(row["mean_dice"]),
            row["combination"],
        )
    )

    ensemble_rows = [row.copy() for row in summary_rows if row["output"] == "ensemble"]
    ensemble_rows.sort(key=lambda row: (float(row["threshold"]), -float(row["mean_dice"])))
    rank_by_threshold: dict[str, int] = defaultdict(int)
    for row in ensemble_rows:
        rank_by_threshold[row["threshold"]] += 1
        row["rank_within_threshold"] = rank_by_threshold[row["threshold"]]

    summaries_by_combo: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in summary_rows:
        summaries_by_combo[(row["threshold"], row["combination"])].append(row)
    robust_rows = []
    for (threshold, combination), rows in summaries_by_combo.items():
        ensemble = next((row for row in rows if row["output"] == "ensemble"), None)
        decoder_rows = [row for row in rows if row["output"].startswith("decoder_")]
        if ensemble is None or not decoder_rows:
            continue
        decoder_dice = np.asarray(
            [float(row["mean_dice"]) for row in decoder_rows],
            dtype=np.float64,
        )
        ensemble_case_rows = [
            row
            for row in per_case_rows
            if row["threshold"] == threshold
            and row["combination"] == combination
            and row["output"] == "ensemble"
        ]
        mean_decoder_std = np.asarray(
            [float(row["mean_decoder_std"]) for row in ensemble_case_rows],
            dtype=np.float64,
        )
        p95_decoder_std = np.asarray(
            [float(row["p95_decoder_std"]) for row in ensemble_case_rows],
            dtype=np.float64,
        )
        robust_rows.append(
            {
                "threshold": threshold,
                "combination": combination,
                "gammas": ensemble["gammas"],
                "ensemble_mean_dice": ensemble["mean_dice"],
                "mean_decoder_dice": float(decoder_dice.mean()),
                "min_decoder_dice": float(decoder_dice.min()),
                "max_decoder_dice": float(decoder_dice.max()),
                "decoder_dice_spread": float(decoder_dice.max() - decoder_dice.min()),
                "mean_decoder_probability_std": float(mean_decoder_std.mean()),
                "mean_p95_decoder_probability_std": float(p95_decoder_std.mean()),
                "num_cases": ensemble["num_cases"],
            }
        )
    robust_rows.sort(
        key=lambda row: (
            float(row["threshold"]),
            -float(row["min_decoder_dice"]),
            -float(row["ensemble_mean_dice"]),
        )
    )
    robust_rank_by_threshold: dict[str, int] = defaultdict(int)
    for row in robust_rows:
        robust_rank_by_threshold[row["threshold"]] += 1
        row["rank_within_threshold"] = robust_rank_by_threshold[row["threshold"]]

    gamma_grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in per_case_rows:
        if not row["output"].startswith("decoder_"):
            continue
        gamma_grouped[(row["threshold"], row["gamma"])].append(row)
    gamma_rows = []
    for (threshold, gamma), rows in gamma_grouped.items():
        dice = np.asarray([float(row["dice"]) for row in rows], dtype=np.float64)
        gamma_rows.append(
            {
                "threshold": threshold,
                "gamma": gamma,
                "mean_decoder_dice": float(dice.mean()),
                "std_decoder_dice": float(dice.std()),
                "num_observations": len(rows),
                "num_unique_cases": len({row["case"] for row in rows}),
            }
        )
    gamma_rows.sort(key=lambda row: (float(row["threshold"]), -float(row["mean_decoder_dice"])))
    return summary_rows, ensemble_rows, robust_rows, gamma_rows


def run_search(args: argparse.Namespace) -> Path:
    upl = importlib.import_module(args.backend)
    config = parse_config(args.config)
    train_cfg = config["train"]
    num_decoders = int(train_cfg.get("num_decoders", 4))
    combinations = _select_combinations(args.combo, num_decoders)
    thresholds = args.thresholds or [float(train_cfg.get("predict_threshold", 0.5))]
    if any(threshold <= 0 or threshold >= 1 for threshold in thresholds):
        raise ValueError(f"Thresholds must be strictly between 0 and 1, got {thresholds}")

    data_root = Path(train_cfg["data_root"])
    sequence = str(train_cfg.get("sequence", "P0"))
    prompt = str(train_cfg.get("prompt", "liver"))
    label_value = int(train_cfg.get("liver_label", 5))
    split_json = train_cfg["split_json"]
    crop_nonzero = upl._as_bool(train_cfg.get("crop_to_nonzero", True), True)

    cases = upl._case_paths(data_root, sequence)
    train_cases, test_cases = upl._split_case_paths(cases, split_json)
    if args.max_cases is not None:
        if args.max_cases <= 0:
            raise ValueError("--max-cases must be positive")
        test_cases = test_cases[: args.max_cases]

    exp_name = str(train_cfg.get("exp_name", "VoxTell_UPL_SFDA_3D"))
    default_name = _safe_name(f"{exp_name}_{sequence}_{prompt}")
    output_dir = Path(args.output_dir) if args.output_dir else Path("results_gamma_search") / default_name
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = output_dir / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)

    run_info = {
        "config": str(Path(args.config).resolve()),
        "backend": args.backend,
        "data_root": str(data_root),
        "split_json": str(split_json),
        "sequence": sequence,
        "prompt": prompt,
        "label": label_value,
        "num_train_cases": len(train_cases),
        "num_test_cases": len(test_cases),
        "thresholds": thresholds,
        "combinations": [
            {"name": combination.name, "gammas": list(combination.gammas)}
            for combination in combinations
        ],
    }
    with (output_dir / "search_config.json").open("w") as handle:
        json.dump(run_info, handle, indent=2)

    print(
        f"Loaded split: train={len(train_cases)}, test={len(test_cases)}, "
        f"sequence={sequence}, prompt={prompt!r}, label={label_value}"
    )
    print(f"Backend: {args.backend}")
    print(f"Thresholds: {thresholds}")
    print(f"Output: {output_dir}")

    predictor = upl._make_predictor(config)
    embeddings = getattr(predictor, "_upl_prompt_embeddings", None)
    embeddings = upl._embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    predictor.network.eval()
    reader_writer = upl._load_voxtell_io()

    if len(predictor.network.decoder_heads) != num_decoders:
        raise ValueError(
            f"The config requests {num_decoders} decoders, but the constructed network has "
            f"{len(predictor.network.decoder_heads)}."
        )

    expected_rows_per_case = (num_decoders + 1) * len(thresholds)
    combo_paths = {
        combination.name: progress_dir / f"{combination.name}.csv"
        for combination in combinations
    }
    if args.no_resume:
        for combo_path in combo_paths.values():
            if combo_path.exists():
                combo_path.unlink()
    completed_by_combo = {
        combination.name: _read_completed_cases(
            combo_paths[combination.name],
            expected_rows_per_case,
        )
        for combination in combinations
    }

    unique_gammas: list[float | None] = []
    for combination in combinations:
        for gamma in combination.gammas:
            if gamma not in unique_gammas:
                unique_gammas.append(gamma)
    gamma_batches = [
        unique_gammas[start:start + num_decoders]
        for start in range(0, len(unique_gammas), num_decoders)
    ]
    print(
        f"Search plan: {len(combinations)} combinations, {len(unique_gammas)} unique gamma values, "
        f"{len(gamma_batches)} forward configurations per case"
    )
    print("Unique gammas: " + ", ".join(_gamma_label(gamma) for gamma in unique_gammas))

    for case_index, (image_path, label_path) in enumerate(test_cases, start=1):
        pending_combinations = [
            combination
            for combination in combinations
            if image_path.name not in completed_by_combo[combination.name]
        ]
        if not pending_combinations:
            continue
        print(
            f"[{case_index}/{len(test_cases)}] {image_path.name}: "
            f"{len(pending_combinations)} pending combinations",
            flush=True,
        )
        image, _ = reader_writer.read_images([str(image_path)])
        label, _ = reader_writer.read_seg(str(label_path))
        preprocessed, bbox, _ = upl._preprocess_image(predictor, image, crop_nonzero)
        cropped_label = upl._crop_label_to_bbox(label, bbox)
        ground_truth = np.squeeze(cropped_label == label_value)

        gamma_probabilities: dict[float | None, np.ndarray] = {}
        for batch_index, gamma_batch in enumerate(gamma_batches, start=1):
            padded_batch = list(gamma_batch)
            padded_batch.extend([gamma_batch[-1]] * (num_decoders - len(gamma_batch)))
            upl.DECODER_INTENSITY_GAMMAS = tuple(padded_batch)
            print(
                f"  gamma batch {batch_index}/{len(gamma_batches)}: "
                + ", ".join(_gamma_label(gamma) for gamma in gamma_batch),
                flush=True,
            )
            probabilities = upl._sliding_window_decoder_probabilities(
                predictor,
                preprocessed,
                embeddings,
                use_intensity_augmentations=True,
                return_decoder_inputs=False,
            )
            if probabilities.shape != (num_decoders, *ground_truth.shape):
                raise ValueError(
                    f"Shape mismatch for {image_path.name}: probabilities={probabilities.shape}, "
                    f"ground_truth={ground_truth.shape}"
                )
            for decoder_idx, gamma in enumerate(gamma_batch):
                gamma_probabilities[gamma] = probabilities[decoder_idx]

        for combination in pending_combinations:
            decoder_probabilities = [
                gamma_probabilities[gamma]
                for gamma in combination.gammas
            ]
            stacked_decoder_probabilities = np.stack(decoder_probabilities, axis=0)
            decoder_probability_std = stacked_decoder_probabilities.std(axis=0)
            mean_decoder_std = float(decoder_probability_std.mean())
            p95_decoder_std = float(np.percentile(decoder_probability_std, 95))
            output_probabilities = [
                (f"decoder_{decoder_idx}", probability, combination.gammas[decoder_idx])
                for decoder_idx, probability in enumerate(decoder_probabilities)
            ]
            output_probabilities.append(
                ("ensemble", stacked_decoder_probabilities.mean(axis=0), None)
            )
            case_rows = []
            for threshold in thresholds:
                for output_name, probability, gamma in output_probabilities:
                    prediction = probability > threshold
                    dice, iou = upl._binary_dice_iou(prediction, ground_truth)
                    case_rows.append(
                        {
                            "combination": combination.name,
                            "gammas": _gamma_json(combination.gammas),
                            "threshold": f"{threshold:g}",
                            "output": output_name,
                            "gamma": "ensemble" if output_name == "ensemble" else _gamma_label(gamma),
                            "case": image_path.name,
                            "dice": dice,
                            "iou": iou,
                            "predicted_voxels": int(prediction.sum(dtype=np.int64)),
                            "gt_voxels": int(ground_truth.sum(dtype=np.int64)),
                            "mean_decoder_std": mean_decoder_std,
                            "p95_decoder_std": p95_decoder_std,
                        }
                    )
            _append_rows(combo_paths[combination.name], case_rows)
        if predictor.device.type == "cuda":
            torch.cuda.empty_cache()

    progress_paths = [progress_dir / f"{combination.name}.csv" for combination in combinations]
    per_case_rows = _read_rows(progress_paths)
    _write_rows(output_dir / "per_case.csv", per_case_rows)
    summary_rows, ensemble_rows, robust_rows, gamma_rows = _summarize(per_case_rows)
    _write_rows(output_dir / "summary.csv", summary_rows)
    _write_rows(output_dir / "ensemble_ranking.csv", ensemble_rows)
    _write_rows(output_dir / "robust_combination_ranking.csv", robust_rows)
    _write_rows(output_dir / "gamma_ranking.csv", gamma_rows)

    print("\nEnsemble ranking:")
    for row in ensemble_rows:
        print(
            f"  threshold={row['threshold']} rank={row['rank_within_threshold']} "
            f"{row['combination']}: Dice={float(row['mean_dice']):.6f} "
            f"gammas={row['gammas']}"
        )
    print("\nRobust combination ranking (prioritizes the worst decoder):")
    for row in robust_rows:
        print(
            f"  threshold={row['threshold']} rank={row['rank_within_threshold']} "
            f"{row['combination']}: min decoder Dice={float(row['min_decoder_dice']):.6f}, "
            f"ensemble Dice={float(row['ensemble_mean_dice']):.6f}, "
            f"mean probability std={float(row['mean_decoder_probability_std']):.6f}"
        )
    print(f"Saved gamma search results to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Offline zero-shot search for decoder-specific gamma intensity combinations. "
            "No adaptation or checkpoint update is performed."
        )
    )
    parser.add_argument("--config", default="config/train3d.cfg", help="Experiment configuration file")
    parser.add_argument(
        "--backend",
        default="run_3d_upl_CUDA",
        help="UPL module providing the VoxTell model and preprocessing helpers",
    )
    parser.add_argument(
        "--combo",
        action="append",
        help=(
            "Custom combination NAME=G0,G1,...; repeat for multiple combinations. "
            "Use identity/none for an unmodified decoder. Supplying --combo replaces defaults."
        ),
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Prediction thresholds; defaults to train.predict_threshold from the config",
    )
    parser.add_argument("--max-cases", type=int, default=None, help="Evaluate only the first N test cases")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite progress for the selected combinations instead of resuming",
    )
    args = parser.parse_args()
    set_random()
    run_search(args)


if __name__ == "__main__":
    main()
