import csv
from pathlib import Path
from scipy import ndimage

import argparse
import numpy as np

from run_3d_upl_v1 import _load_voxtell_io, _binary_dice_iou, _embed_prompt, _predict_single_image_with_embeddings, \
    _make_predictor, _case_paths, _split_case_paths
from utils import parse_config


def keep_largest_connected_component(mask):
    """保留二值掩码中的最大连通域"""
    labeled, num_features = ndimage.label(mask)
    if num_features == 0:
        return mask
    component_sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
    largest_label = np.argmax(component_sizes) + 1
    return labeled == largest_label


def as_single_channel_3d(array, name):
    """Convert nnUNet channel-first segmentations from (1, z, y, x) to (z, y, x)."""
    array = np.asarray(array)
    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"{name} must be 3D or single-channel channel-first, got shape {array.shape}")
    return array


def test_voxtell(config, predictor, cases, result_dir, embeddings=None):
    train_cfg = config["train"]
    prompt = train_cfg.get("prompt", "liver")
    liver_label = int(train_cfg.get("liver_label", 5))
    predict_threshold = float(train_cfg.get("predict_threshold", 0.5))
    reader_writer = _load_voxtell_io()

    result_dir = Path(result_dir)
    pred_dir = result_dir / "adapted_voxtell_pred_postprocess"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = result_dir / "metrics.csv"

    rows = []
    predictor.network.eval()
    embeddings = _embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    for index, (image_path, label_path) in enumerate(cases, start=1):
        print(f"[test {index}/{len(cases)}] {image_path.name}")
        image, image_props = reader_writer.read_images([str(image_path)])
        label, _ = reader_writer.read_seg(str(label_path))
        label = as_single_channel_3d(label, "label")
        prediction = _predict_single_image_with_embeddings(predictor, image, embeddings, predict_threshold)[0].astype(
            np.uint8)
        prediction = keep_largest_connected_component(prediction > 0)
        gt_liver = label == liver_label
        dice, iou = _binary_dice_iou(prediction, gt_liver)

        pred_path = pred_dir / image_path.name
        # reader_writer.write_seg(prediction, str(pred_path), image_props)
        rows.append(
            {
                "case": image_path.name,
                "dice": dice,
                "iou": iou,
                "miou": iou,
                "pred_liver_voxels": int((prediction > 0).sum(dtype=np.int64)),
                "gt_liver_voxels": int(gt_liver.sum(dtype=np.int64)),
                "prediction": str(pred_path),
            }
        )

    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case", "dice", "iou", "miou", "pred_liver_voxels", "gt_liver_voxels", "prediction"],
        )
        writer.writeheader()
        writer.writerows(rows)

    mean_dice = float(np.mean([row["dice"] for row in rows]))
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    print(f"Adapted VoxTell mean Dice={mean_dice:.6f}, mean IoU={mean_iou:.6f}, n={len(rows)}")
    print(f"Saved predictions to {pred_dir}")
    print(f"Saved metrics to {metrics_path}")

def process_preds_and_evaluate(pred_dir, label_dir, liver_label=5):
    """读取预测文件，保留最大连通域后覆盖源文件，并计算与ground truth的dice和mIoU"""
    pred_dir = Path(pred_dir)
    label_dir = Path(label_dir)
    reader_writer = _load_voxtell_io()
    
    pred_files = sorted(pred_dir.glob("*.nii.gz"))
    if not pred_files:
        pred_files = sorted(pred_dir.glob("*.nii"))
    
    rows = []
    for pred_path in pred_files:
        print(f"[processing] {pred_path.name}")
        
        # 读取预测文件
        pred, pred_props = reader_writer.read_seg(str(pred_path))
        pred = as_single_channel_3d(pred, "prediction")
        
        # 保留最大连通域
        pred_processed = keep_largest_connected_component(pred > 0).astype(np.uint8)
        
        # 覆盖源文件
        reader_writer.write_seg(pred_processed, str(pred_path), pred_props)
        
        # 读取对应的ground truth
        label_path = label_dir / pred_path.name
        if not label_path.exists():
            print(f"  Warning: label not found {label_path}")
            continue
            
        label, _ = reader_writer.read_seg(str(label_path))
        label = as_single_channel_3d(label, "label")
        gt_liver = label == liver_label
        
        # 计算dice和iou
        dice, iou = _binary_dice_iou(pred_processed, gt_liver)
        
        rows.append(
            {
                "case": pred_path.name,
                "dice": dice,
                "iou": iou,
                "miou": iou,
                "pred_liver_voxels": int(pred_processed.sum(dtype=np.int64)),
                "gt_liver_voxels": int(gt_liver.sum(dtype=np.int64)),
                "prediction": str(pred_path),
            }
        )
    
    # 保存metrics
    metrics_path = pred_dir.parent / "metrics_postprocessed.csv"
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case", "dice", "iou", "miou", "pred_liver_voxels", "gt_liver_voxels", "prediction"],
        )
        writer.writeheader()
        writer.writerows(rows)
    
    mean_dice = float(np.mean([row["dice"] for row in rows]))
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    print(f"\nPostprocessed mean Dice={mean_dice:.6f}, mean IoU={mean_iou:.6f}, n={len(rows)}")
    print(f"Saved metrics to {metrics_path}")


def main():
    # parser = argparse.ArgumentParser(description="Adapt VoxTell with UPL-SFDA-style uncertainty pseudo labels.")
    # parser.add_argument("--config", type=str, default="./config/train3d.cfg", help="Path to the configuration file")
    # parser.add_argument("--test-only", action="store_true", help="Skip adaptation and only test an adapted checkpoint")
    # parser.add_argument("--checkpoint", type=str, default=None, help="Adapted checkpoint path for --test-only")
    # parser.add_argument("--debug-first-case", action="store_true",
    #                     help="Save transformed image and decoder outputs for one case")
    # parser.add_argument("--debug-case-index", type=int, default=0, help="Case index for --debug-first-case")
    # args = parser.parse_args()
    # config = parse_config(args.config)
    #
    # train_cfg = config["train"]
    # prompt = train_cfg.get("prompt", "liver")
    # data_root = Path(train_cfg.get("data_root", "/data/zy/CT_MRI_DATA_3D"))
    # sequence = train_cfg.get("sequence", "P0")
    # split_json = train_cfg.get(
    #     "split_json",
    #     "/data/zy/ProtoContra_VoxTell_SFDA/worst_zeroshot_split_p0/worst_zeroshot_split.json",
    # )
    #
    # predictor = _make_predictor(config)
    # embeddings = _embed_prompt(predictor, prompt)
    #
    # cases = _case_paths(data_root, sequence)
    # train_cases, test_cases = _split_case_paths(cases, split_json)
    # result_dir = Path("/data/zy/UPL-SFDA/results_TMI_v1/tensity_transform_qkv_P0_liver")
    # test_voxtell(config, predictor, test_cases, result_dir, embeddings)

    process_preds_and_evaluate(
        pred_dir="/results_TMI_v1/tensity_transform_qkv_P0_liver/adapted_voxtell_pred_postprocess",
        label_dir="/data/zy/CT_MRI_DATA_3D/labels/P0",
        liver_label=5
    )


if __name__ == "__main__":
    main()
