#!/usr/bin/env python3
"""Keep the largest 3D prediction component and evaluate it against labels.

Examples:
    python postprocess_largest_component.py predictions
    python postprocess_largest_component.py predictions labels --output-dir outputs

The default task is binary segmentation: prediction values greater than 0.5 are
foreground and label value 1 is foreground. For consistency with
``run_3d_upl.py``, ``miou`` here is foreground-only IoU.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


DEFAULT_LABELS_DIR = Path("/data/hilab/datasets/WCH_MRI145/HBP/labels")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Keep the largest connected component in each prediction, save the "
            "postprocessed masks, and calculate Dice/mIoU against matching labels."
        )
    )
    parser.add_argument("predictions", type=Path, help="Folder containing prediction .nii.gz files")
    parser.add_argument(
        "labels",
        type=Path,
        nargs="?",
        default=DEFAULT_LABELS_DIR,
        help=f"Folder containing same-named label .nii.gz files (default: {DEFAULT_LABELS_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder (default: <predictions parent>/postprocess)",
    )
    parser.add_argument(
        "--prediction-threshold",
        type=float,
        default=0.5,
        help="Prediction values greater than this are foreground (default: 0.5)",
    )
    parser.add_argument(
        "--label-value",
        type=int,
        default=1,
        help="Ground-truth value regarded as foreground (default: 1)",
    )
    parser.add_argument(
        "--connectivity",
        choices=(6, 26),
        type=int,
        default=26,
        help="3D component connectivity (default: 26)",
    )
    return parser.parse_args()

"""
python postprocess_largest_component.py \
    "/home/ubuntu/zy/pythoncode/sfda/UPL-SFDA/results_TMI/lora_qkv_HBP_liver_cancer/validation/iter_000003/predictions/HBP"
"""

def check_input_dirs(predictions_dir: Path, labels_dir: Path, output_dir: Path) -> list[Path]:
    if not predictions_dir.is_dir():
        raise FileNotFoundError(f"Prediction folder does not exist: {predictions_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Label folder does not exist: {labels_dir}")

    prediction_files = sorted(predictions_dir.glob("*.nii.gz"))
    if not prediction_files:
        raise FileNotFoundError(f"No .nii.gz files found in: {predictions_dir}")

    missing = [path.name for path in prediction_files if not (labels_dir / path.name).is_file()]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"Missing {len(missing)} same-named label file(s): {preview}{suffix}"
        )

    output_resolved = output_dir.resolve()
    if output_resolved in {predictions_dir.resolve(), labels_dir.resolve()}:
        raise ValueError("Output folder must differ from the prediction and label folders")
    return prediction_files


def keep_largest_component(
    prediction_image: sitk.Image,
    threshold: float,
    fully_connected: bool,
) -> tuple[sitk.Image, int, int]:
    prediction = sitk.GetArrayFromImage(prediction_image)
    if prediction.ndim != 3:
        raise ValueError(f"Expected a 3D prediction, got array shape {prediction.shape}")

    binary_array = (prediction > threshold).astype(np.uint8)
    foreground_before = int(binary_array.sum(dtype=np.int64))
    binary_image = sitk.GetImageFromArray(binary_array)
    binary_image.CopyInformation(prediction_image)

    component_filter = sitk.ConnectedComponentImageFilter()
    component_filter.SetFullyConnected(fully_connected)
    components = component_filter.Execute(binary_image)

    shape_filter = sitk.LabelShapeStatisticsImageFilter()
    shape_filter.Execute(components)
    component_labels = list(shape_filter.GetLabels())

    if component_labels:
        largest_label = max(component_labels, key=shape_filter.GetNumberOfPixels)
        result = sitk.Cast(components == largest_label, sitk.sitkUInt8)
    else:
        result = sitk.Image(binary_image.GetSize(), sitk.sitkUInt8)
        result.CopyInformation(binary_image)

    foreground_after = int(sitk.GetArrayViewFromImage(result).sum(dtype=np.int64))
    return result, foreground_before, foreground_after


def same_image_geometry(first: sitk.Image, second: sitk.Image, tolerance: float = 1e-5) -> bool:
    """Check size, spacing, origin, and direction of two image grids."""
    return (
        first.GetDimension() == second.GetDimension()
        and first.GetSize() == second.GetSize()
        and np.allclose(first.GetSpacing(), second.GetSpacing(), atol=tolerance, rtol=0.0)
        and np.allclose(first.GetOrigin(), second.GetOrigin(), atol=tolerance, rtol=0.0)
        and np.allclose(first.GetDirection(), second.GetDirection(), atol=tolerance, rtol=0.0)
    )


def align_label_to_prediction(label_image: sitk.Image, prediction_image: sitk.Image) -> sitk.Image:
    """Align a discrete label map to the prediction grid using nearest-neighbor resampling."""
    if label_image.GetDimension() != prediction_image.GetDimension():
        raise ValueError(
            "Prediction and label must have the same number of spatial dimensions, got "
            f"{prediction_image.GetDimension()}D and {label_image.GetDimension()}D"
        )
    if same_image_geometry(label_image, prediction_image):
        return label_image

    return sitk.Resample(
        label_image,
        prediction_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        label_image.GetPixelID(),
    )


def binary_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | int]:
    prediction = prediction.astype(bool, copy=False)
    target = target.astype(bool, copy=False)

    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    tn = int(np.count_nonzero(~prediction & ~target))

    dice_denominator = 2 * tp + fp + fn
    foreground_union = tp + fp + fn
    # A class absent from both prediction and target is treated as perfectly matched.
    dice = 1.0 if dice_denominator == 0 else 2.0 * tp / dice_denominator
    foreground_iou = 1.0 if foreground_union == 0 else tp / foreground_union

    return {
        "dice": dice,
        "miou": foreground_iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir is not None else args.predictions.parent / "postprocess"
    prediction_files = check_input_dirs(args.predictions, args.labels, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for index, prediction_path in enumerate(prediction_files, start=1):
        label_path = args.labels / prediction_path.name
        prediction_image = sitk.ReadImage(str(prediction_path))
        label_image = sitk.ReadImage(str(label_path))

        if prediction_image.GetDimension() != 3 or label_image.GetDimension() != 3:
            raise ValueError(
                f"{prediction_path.name}: prediction and label must both be 3D, got "
                f"{prediction_image.GetDimension()}D and {label_image.GetDimension()}D"
            )
        if not same_image_geometry(label_image, prediction_image):
            print(
                f"[{index}/{len(prediction_files)}] {prediction_path.name}: aligning label "
                f"grid {label_image.GetSize()} to prediction grid {prediction_image.GetSize()}"
            )
            label_image = align_label_to_prediction(label_image, prediction_image)

        largest_component, foreground_before, foreground_after = keep_largest_component(
            prediction_image,
            threshold=args.prediction_threshold,
            fully_connected=args.connectivity == 26,
        )
        sitk.WriteImage(largest_component, str(output_dir / prediction_path.name), True)

        prediction_mask = sitk.GetArrayViewFromImage(largest_component) > 0
        target_mask = sitk.GetArrayFromImage(label_image) == args.label_value
        metrics = binary_metrics(prediction_mask, target_mask)
        row: dict[str, object] = {
            "case": prediction_path.name,
            "foreground_before": foreground_before,
            "foreground_after": foreground_after,
            "label_foreground": int(target_mask.sum(dtype=np.int64)),
            **metrics,
        }
        rows.append(row)
        print(
            f"[{index}/{len(prediction_files)}] {prediction_path.name}: "
            f"Dice={metrics['dice']:.6f}, mIoU={metrics['miou']:.6f}, "
            f"voxels={foreground_before}->{foreground_after}"
        )

    average_dice = float(np.mean([float(row["dice"]) for row in rows]))
    average_miou = float(np.mean([float(row["miou"]) for row in rows]))

    fieldnames = ["case", "dice", "miou"]
    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fieldnames} for row in rows)
        writer.writerow(
            {
                "case": "__mean__",
                "dice": average_dice,
                "miou": average_miou,
            }
        )

    summary = {
        "num_cases": len(rows),
        "average_dice": average_dice,
        "average_miou": average_miou,
        "prediction_threshold": args.prediction_threshold,
        "label_value": args.label_value,
        "connectivity": args.connectivity,
        "miou_definition": "foreground-only intersection over union",
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nProcessed {len(rows)} case(s)")
    print(f"Average Dice: {average_dice:.6f}")
    print(f"Average foreground mIoU: {average_miou:.6f}")
    print(f"Postprocessed masks: {output_dir}")
    print(f"Per-case metrics: {metrics_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
