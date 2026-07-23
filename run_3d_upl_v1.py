from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from positional_encodings.torch_encodings import PositionalEncoding3D
from torch.utils.data import DataLoader, Dataset

from utils import parse_config, set_random


DECODER_INTENSITY_GAMMAS = (None, 0.7, 1.5, 0.5)


def _decoder_intensity_gamma(head_idx, use_augmentations=False):
    if not use_augmentations:
        return None
    return DECODER_INTENSITY_GAMMAS[head_idx % len(DECODER_INTENSITY_GAMMAS)]


def _minmax_gamma_tensor(tensor, gamma):
    if gamma is None:
        return tensor
    dims = tuple(range(2, tensor.ndim))
    min_val = tensor.amin(dim=dims, keepdim=True)
    max_val = tensor.amax(dim=dims, keepdim=True)
    norm = (tensor - min_val) / (max_val - min_val).clamp_min(1e-6)
    enhanced = norm.clamp(0.0, 1.0).pow(float(gamma))
    return enhanced * (max_val - min_val) + min_val


def _minmax_gamma_numpy(image, gamma):
    if gamma is None:
        return image.copy()
    image_tensor = torch.from_numpy(np.ascontiguousarray(image)).float()[None, None]
    enhanced = _minmax_gamma_tensor(image_tensor, gamma)[0, 0].numpy()
    return enhanced.astype(image.dtype, copy=False)


def _add_voxtell_to_path(voxtell_root):
    voxtell_root = Path(voxtell_root)
    if not voxtell_root.exists():
        raise FileNotFoundError(
            f"VoxTell root not found: {voxtell_root}. "
            "On this machine the existing path is /data/zy/VoxTell_from_disk."
        )
    voxtell_root_str = str(voxtell_root)
    if voxtell_root_str not in sys.path:
        sys.path.insert(0, voxtell_root_str)


def _load_voxtell_io():
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient

    return NibabelIOWithReorient()


class LoRALinear(nn.Module):
    # Keep this consistent with /data/zy/SRPL-SFDA-main/voxtell_sfda/modeling.py.
    # nn.MultiheadAttention.out_proj reads weight/bias directly, so exposing the
    # frozen base weight keeps that path stable instead of silently using LoRA.
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(base.weight.new_zeros((rank, base.in_features)))
        self.lora_B = nn.Parameter(base.weight.new_zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        result = self.base(x)
        update = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return result + update * self.scaling

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


class LoRAMultiheadAttention(nn.Module):
    """LoRA wrapper for PyTorch MultiheadAttention Q/K/V/O matrices."""

    def __init__(self, base: nn.MultiheadAttention, rank: int, alpha: float, dropout: float, matrices: str) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if base._qkv_same_embed_dim is not True:
            raise ValueError("LoRAMultiheadAttention currently expects packed QKV weights.")
        if dropout != 0:
            raise ValueError("Attention LoRA currently requires lora_dropout=0.")
        selected = set(matrices.lower())
        invalid = selected.difference({"q", "k", "v", "o"})
        if invalid:
            raise ValueError(f"Unknown LoRA attention matrix letters: {sorted(invalid)}")
        if not selected:
            raise ValueError("lora_attention must select at least one of q/k/v/o.")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.matrices = "".join(letter for letter in "qkvo" if letter in selected)

        embed_dim = base.embed_dim
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        for letter in self.matrices:
            self.register_parameter(
                f"lora_{letter}_A",
                nn.Parameter(base.in_proj_weight.new_empty((rank, embed_dim))),
            )
            self.register_parameter(
                f"lora_{letter}_B",
                nn.Parameter(base.in_proj_weight.new_zeros((embed_dim, rank))),
            )
            nn.init.kaiming_uniform_(getattr(self, f"lora_{letter}_A"), a=5 ** 0.5)

    def _delta_weight(self, letter):
        if letter not in self.matrices:
            raise KeyError(letter)
        lora_a = getattr(self, f"lora_{letter}_A")
        lora_b = getattr(self, f"lora_{letter}_B")
        return (lora_b @ lora_a) * self.scaling

    def _merged_in_proj_weight(self):
        weight = self.base.in_proj_weight
        if not any(letter in self.matrices for letter in "qkv"):
            return weight
        delta = torch.zeros_like(weight)
        embed_dim = self.base.embed_dim
        if "q" in self.matrices:
            delta[0:embed_dim, :] = self._delta_weight("q").to(dtype=weight.dtype, device=weight.device)
        if "k" in self.matrices:
            delta[embed_dim : 2 * embed_dim, :] = self._delta_weight("k").to(dtype=weight.dtype, device=weight.device)
        if "v" in self.matrices:
            delta[2 * embed_dim : 3 * embed_dim, :] = self._delta_weight("v").to(dtype=weight.dtype, device=weight.device)
        return weight + delta

    def _merged_out_proj_weight(self):
        weight = self.base.out_proj.weight
        if "o" not in self.matrices:
            return weight
        return weight + self._delta_weight("o").to(dtype=weight.dtype, device=weight.device)

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        is_batched = query.dim() == 3
        if self.base.batch_first and is_batched:
            query, key, value = (x.transpose(1, 0) for x in (query, key, value))
        out, weights = F.multi_head_attention_forward(
            query=query,
            key=key,
            value=value,
            embed_dim_to_check=self.base.embed_dim,
            num_heads=self.base.num_heads,
            in_proj_weight=self._merged_in_proj_weight(),
            in_proj_bias=self.base.in_proj_bias,
            bias_k=self.base.bias_k,
            bias_v=self.base.bias_v,
            add_zero_attn=self.base.add_zero_attn,
            dropout_p=self.base.dropout if self.training else 0.0,
            out_proj_weight=self._merged_out_proj_weight(),
            out_proj_bias=self.base.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )
        if self.base.batch_first and is_batched:
            out = out.transpose(1, 0)
        return out, weights

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = super().__getattr__("base")
            return getattr(base, name)


def _preprocess_image(predictor, data, crop_nonzero=True):
    if crop_nonzero:
        return predictor.preprocess(data)
    if data.ndim == 3:
        data = data[None]
    data = data.astype(np.float32)
    original_shape = data.shape[1:]
    bbox = [[0, int(dim)] for dim in original_shape]
    data = predictor.normalization.run(data, None)
    return torch.from_numpy(data), bbox, original_shape


def _case_paths(data_root, sequence):
    data_root = Path(data_root)
    image_dir = data_root / "images" / sequence
    label_dir = data_root / "labels" / sequence
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    cases = []
    for image_path in sorted(image_dir.glob("*.nii.gz")):
        label_path = label_dir / image_path.name
        if label_path.exists():
            cases.append((image_path, label_path))
        else:
            print(f"Skip {image_path.name}: missing label {label_path}")
    if not cases:
        raise RuntimeError(f"No matched image/label pairs found under {image_dir} and {label_dir}")
    return cases


def _split_case_paths(cases, split_json_path):
    split_json_path = Path(split_json_path)
    with split_json_path.open() as handle:
        split_data = json.load(handle)

    train_names = split_data.get("train_cases", split_data.get("train"))
    test_names = split_data.get("test_cases", split_data.get("test"))
    if train_names is None or test_names is None:
        raise KeyError(
            f"Split file {split_json_path} must contain train_cases/train and test_cases/test lists."
        )

    case_by_name = {image_path.name: (image_path, label_path) for image_path, label_path in cases}

    def select(names, split_name):
        missing = [name for name in names if Path(name).name not in case_by_name]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "" if len(missing) <= 5 else f", ... ({len(missing)} missing total)"
            raise FileNotFoundError(f"Missing {split_name} cases from {split_json_path}: {preview}{suffix}")
        return [case_by_name[Path(name).name] for name in names]

    train_cases = select(train_names, "train")
    test_cases = select(test_names, "test")
    overlap = {image_path.name for image_path, _ in train_cases} & {image_path.name for image_path, _ in test_cases}
    if overlap:
        raise ValueError(f"Train/test split overlap in {split_json_path}: {sorted(overlap)[:5]}")
    return train_cases, test_cases


def _binary_dice_iou(pred, gt, eps=1e-7):
    pred = pred.astype(bool, copy=False)
    gt = gt.astype(bool, copy=False)
    pred_sum = pred.sum(dtype=np.int64)
    gt_sum = gt.sum(dtype=np.int64)
    if gt_sum == 0:
        empty_score = 1.0 if pred_sum == 0 else 0.0
        return empty_score, empty_score
    intersection = np.logical_and(pred, gt).sum(dtype=np.int64)
    union = np.logical_or(pred, gt).sum(dtype=np.int64)
    dice = (2.0 * intersection + eps) / (pred_sum + gt_sum + eps)
    iou = (intersection + eps) / (union + eps)
    return float(dice), float(iou)


def _safe_surface_distance(metric_name, pred, gt, spacing=None):
    pred = pred.astype(bool, copy=False)
    gt = gt.astype(bool, copy=False)
    if not pred.any() or not gt.any():
        return float("nan")
    union = np.logical_or(pred, gt)
    coords = np.argwhere(union)
    starts = np.maximum(coords.min(axis=0) - 2, 0)
    stops = np.minimum(coords.max(axis=0) + 3, pred.shape)
    slicer = tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    pred = pred[slicer]
    gt = gt[slicer]
    try:
        from medpy import metric

        fn = metric.binary.hd95 if metric_name == "hd95" else metric.binary.assd
        return float(fn(pred, gt, voxelspacing=spacing))
    except Exception as exc:
        print(f"Warning: failed to compute {metric_name}: {exc}")
        return float("nan")


def _connected_component_stats(mask):
    mask = mask.astype(bool, copy=False)
    if not mask.any():
        return 0, 0.0
    try:
        from scipy import ndimage

        structure = np.ones((3, 3, 3), dtype=np.uint8)
        components, component_count = ndimage.label(mask, structure=structure)
        if component_count == 0:
            return 0, 0.0
        sizes = np.bincount(components.ravel())[1:]
        return int(component_count), float(sizes.max() / mask.sum(dtype=np.int64))
    except Exception as exc:
        print(f"Warning: failed to compute connected components: {exc}")
        return -1, float("nan")


def _binary_segmentation_metrics(pred, gt, spacing=None):
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction/GT shape mismatch: prediction={pred.shape}, gt={gt.shape}")
    dice, iou = _binary_dice_iou(pred, gt)
    tp = int(np.logical_and(pred, gt).sum(dtype=np.int64))
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum(dtype=np.int64))
    fn = int(np.logical_and(np.logical_not(pred), gt).sum(dtype=np.int64))
    pred_volume = int(pred.sum(dtype=np.int64))
    gt_volume = int(gt.sum(dtype=np.int64))
    component_count, largest_component_ratio = _connected_component_stats(pred)
    return {
        "dice": dice,
        "iou": iou,
        "miou": iou,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if gt_volume == 0 else 0.0),
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0,
        "fp_volume": fp,
        "fn_volume": fn,
        "hd95": _safe_surface_distance("hd95", pred, gt, spacing=spacing),
        "assd": _safe_surface_distance("assd", pred, gt, spacing=spacing),
        "connected_components": component_count,
        "largest_component_ratio": largest_component_ratio,
        "pred_liver_voxels": pred_volume,
        "gt_liver_voxels": gt_volume,
        "pred_gt_volume_ratio": float(pred_volume / gt_volume) if gt_volume > 0 else float("inf"),
    }


def _write_metric_tables(metric_rows, output_root, prompt, label_value):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics_per_case.csv"
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    mean_dice = float(np.mean([float(row["dice"]) for row in metric_rows]))
    mean_iou = float(np.mean([float(row["iou"]) for row in metric_rows]))
    mean_precision = float(np.mean([float(row["precision"]) for row in metric_rows]))
    mean_recall = float(np.mean([float(row["recall"]) for row in metric_rows]))
    mean_fp_volume = float(np.mean([float(row["fp_volume"]) for row in metric_rows]))
    mean_fn_volume = float(np.mean([float(row["fn_volume"]) for row in metric_rows]))
    mean_hd95 = float(np.nanmean([float(row["hd95"]) for row in metric_rows]))
    mean_assd = float(np.nanmean([float(row["assd"]) for row in metric_rows]))
    mean_components = float(np.mean([float(row["connected_components"]) for row in metric_rows]))
    mean_largest_component_ratio = float(np.nanmean([float(row["largest_component_ratio"]) for row in metric_rows]))
    mean_pred_gt_volume_ratio = float(np.mean([float(row["pred_gt_volume_ratio"]) for row in metric_rows]))
    mean_dice_delta = float(
        np.mean([float(row["dice_delta"]) for row in metric_rows if np.isfinite(float(row["dice_delta"]))]))
    mean_iou_delta = float(
        np.mean([float(row["iou_delta"]) for row in metric_rows if np.isfinite(float(row["iou_delta"]))]))
    summary_rows = [
        {
            "label": label_value,
            "prompt": prompt,
            "mean_dice": mean_dice,
            "mean_iou": mean_iou,
            "mean_miou": mean_iou,
            "mean_precision": mean_precision,
            "mean_recall": mean_recall,
            "mean_fp_volume": mean_fp_volume,
            "mean_fn_volume": mean_fn_volume,
            "mean_hd95": mean_hd95,
            "mean_assd": mean_assd,
            "mean_connected_components": mean_components,
            "mean_largest_component_ratio": mean_largest_component_ratio,
            "mean_pred_gt_volume_ratio": mean_pred_gt_volume_ratio,
            "mean_dice_delta": mean_dice_delta,
            "mean_iou_delta": mean_iou_delta,
            "num_cases": len(metric_rows),
        },
        {
            "label": "mean",
            "prompt": "overall",
            "mean_dice": mean_dice,
            "mean_iou": mean_iou,
            "mean_miou": mean_iou,
            "mean_precision": mean_precision,
            "mean_recall": mean_recall,
            "mean_fp_volume": mean_fp_volume,
            "mean_fn_volume": mean_fn_volume,
            "mean_hd95": mean_hd95,
            "mean_assd": mean_assd,
            "mean_connected_components": mean_components,
            "mean_largest_component_ratio": mean_largest_component_ratio,
            "mean_pred_gt_volume_ratio": mean_pred_gt_volume_ratio,
            "mean_dice_delta": mean_dice_delta,
            "mean_iou_delta": mean_iou_delta,
            "num_cases": "",
        },
    ]
    summary_path = output_root / "metrics_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "prompt",
                "mean_dice",
                "mean_iou",
                "mean_miou",
                "mean_precision",
                "mean_recall",
                "mean_fp_volume",
                "mean_fn_volume",
                "mean_hd95",
                "mean_assd",
                "mean_connected_components",
                "mean_largest_component_ratio",
                "mean_pred_gt_volume_ratio",
                "mean_dice_delta",
                "mean_iou_delta",
                "num_cases",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved per-case metrics: {metrics_path}")
    print(f"Saved summary metrics: {summary_path}")
    print(f"Validation mean Dice={mean_dice:.6f}, mean mIoU={mean_iou:.6f}")
    return mean_dice, mean_iou


def _read_metric_rows(metrics_csv):
    metrics_csv = Path(metrics_csv)
    if not metrics_csv.exists():
        raise FileNotFoundError(f"Baseline metrics CSV not found: {metrics_csv}")
    with metrics_csv.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_debug_nii(array, path, reference_image=None, dtype=np.float32):
    array = np.asarray(array)
    image = sitk.GetImageFromArray(array.astype(dtype, copy=False))
    reference_shape = tuple(reversed(reference_image.GetSize())) if reference_image is not None else None
    if reference_image is not None and tuple(array.shape) == reference_shape:
        image.SetSpacing(reference_image.GetSpacing())
        image.SetOrigin(reference_image.GetOrigin())
        image.SetDirection(reference_image.GetDirection())
    sitk.WriteImage(image, str(path))


def _pad_to_patch(image, pseudo, confidence, patch_size):
    pads = []
    for dim, patch_dim in zip(image.shape[-3:], patch_size):
        extra = max(int(patch_dim) - int(dim), 0)
        pads.append((extra // 2, extra - extra // 2))
    if any(before or after for before, after in pads):
        image = np.pad(image, ((0, 0), *pads), mode="constant")
        pseudo = np.pad(pseudo, pads, mode="constant")
        confidence = np.pad(confidence, pads, mode="constant")
    return image, pseudo, confidence


def _pad_full_image_for_network(image, patch_size, divisible_by=32):
    from acvl_utils.cropping_and_padding.padding import pad_nd_image

    spatial_divisibility = [int(divisible_by)] * len(patch_size)
    padded, slicer = pad_nd_image(
        image,
        new_shape=patch_size,
        mode="constant",
        kwargs={"constant_values": 0},
        return_slicer=True,
        shape_must_be_divisible_by=spatial_divisibility,
    )
    return padded, slicer


def _random_crop(image, pseudo, confidence, patch_size):
    image, pseudo, confidence = _pad_to_patch(image, pseudo, confidence, patch_size)
    starts = []
    for dim, patch_dim in zip(image.shape[-3:], patch_size):
        patch_dim = int(patch_dim)
        starts.append(np.random.randint(0, dim - patch_dim + 1) if dim > patch_dim else 0)
    slices = tuple(slice(start, start + int(patch_dim)) for start, patch_dim in zip(starts, patch_size))
    return image[(slice(None), *slices)], pseudo[slices], confidence[slices]


def _guided_crop(image, pseudo, confidence, patch_size, foreground_mask, foreground_crop_prob):
    image, pseudo, confidence = _pad_to_patch(image, pseudo, confidence, patch_size)
    if foreground_mask is not None:
        foreground_mask = np.pad(
            foreground_mask,
            [
                (
                    max(int(patch_dim) - int(dim), 0) // 2,
                    max(int(patch_dim) - int(dim), 0) - max(int(patch_dim) - int(dim), 0) // 2,
                )
                for dim, patch_dim in zip(foreground_mask.shape[-3:], patch_size)
            ],
            mode="constant",
        )

    use_foreground = (
            foreground_mask is not None
            and foreground_mask.sum() > 0
            and np.random.rand() < foreground_crop_prob
    )
    if use_foreground:
        center = np.array(np.argwhere(foreground_mask > 0)[np.random.randint(int(foreground_mask.sum()))])
        starts = []
        for axis, (dim, patch_dim) in enumerate(zip(image.shape[-3:], patch_size)):
            patch_dim = int(patch_dim)
            low = max(int(center[axis]) - patch_dim + 1, 0)
            high = min(int(center[axis]), dim - patch_dim)
            starts.append(np.random.randint(low, high + 1) if high >= low else 0)
    else:
        starts = []
        for dim, patch_dim in zip(image.shape[-3:], patch_size):
            patch_dim = int(patch_dim)
            starts.append(np.random.randint(0, dim - patch_dim + 1) if dim > patch_dim else 0)

    slices = tuple(slice(start, start + int(patch_dim)) for start, patch_dim in zip(starts, patch_size))
    return image[(slice(None), *slices)], pseudo[slices], confidence[slices]


class VoxTellCropDataset(Dataset):
    def __init__(
            self,
            cases,
            patch_size,
            predictor,
            sampling_mask_dir=None,
            foreground_crop_prob=0.8,
            use_full_image=False,
            full_image_divisibility=32,
            crop_nonzero=True,
            tile_training=False,
    ):
        self.cases = cases
        self.patch_size = tuple(int(x) for x in patch_size)
        self.predictor = predictor
        self.reader_writer = _load_voxtell_io()
        self.sampling_mask_dir = Path(sampling_mask_dir) if sampling_mask_dir is not None else None
        self.foreground_crop_prob = foreground_crop_prob
        self.use_full_image = use_full_image
        self.full_image_divisibility = int(full_image_divisibility)
        self.crop_nonzero = crop_nonzero
        self.tile_training = tile_training

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        image_path, _ = self.cases[index]
        image, _ = self.reader_writer.read_images([str(image_path)])
        data, _, _ = _preprocess_image(self.predictor, image, self.crop_nonzero)
        if self.use_full_image:
            if self.tile_training:
                return {
                    "image": data.float(),
                    "name": image_path.name,
                }
            padded, _ = _pad_full_image_for_network(data.numpy(), self.patch_size, self.full_image_divisibility)
            return {
                "image": torch.from_numpy(padded.astype(np.float32, copy=False)),
                "name": image_path.name,
            }
        dummy = np.zeros(data.shape[1:], dtype=np.float32)
        foreground_mask = None
        if self.sampling_mask_dir is not None:
            mask_path = self.sampling_mask_dir / f"{image_path.name}.npz"
            if mask_path.exists():
                foreground_mask = np.load(mask_path)["mask"].astype(np.uint8, copy=False)
                if foreground_mask.ndim == 4 and foreground_mask.shape[0] == 1:
                    foreground_mask = foreground_mask[0]
        crop_image, crop_pseudo, crop_confidence = _guided_crop(
            data.numpy(),
            dummy,
            dummy,
            self.patch_size,
            foreground_mask,
            self.foreground_crop_prob,
        )
        return {
            "image": torch.from_numpy(crop_image.astype(np.float32, copy=False)),
            "name": image_path.name,
        }


def _make_predictor(config):
    train_cfg = config["train"]
    voxtell_root = Path(train_cfg.get("voxtell_root", "/data/zy/VoxTell_from_disk"))
    voxtell_model_dir = Path(train_cfg.get("voxtell_model_dir", voxtell_root / "model"))
    prompt = train_cfg.get("prompt", "liver")
    gpus = _gpu_list(train_cfg.get("gpu", 0))

    _add_voxtell_to_path(voxtell_root)
    from voxtell.inference.predictor import VoxTellPredictor

    device = torch.device(f"cuda:{gpus[0]}" if torch.cuda.is_available() else "cpu")
    predictor = VoxTellPredictor(model_dir=str(voxtell_model_dir), device=device)
    prompt_embeddings = _embed_prompt(predictor, prompt)
    if hasattr(predictor, "text_backbone") and predictor.text_backbone is not None:
        predictor.text_backbone.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    num_decoders = int(train_cfg.get("num_decoders", 4))
    mask_embedding_dropout = float(train_cfg.get("mask_embedding_dropout", 0.1))
    logit_dropout = float(train_cfg.get("logit_dropout", 0.05))
    decoder_device_policy = train_cfg.get("decoder_device_policy", "secondary")
    predictor.network = UPLVoxTellModel(
        predictor.network,
        num_decoders=num_decoders,
        mask_embedding_dropout=mask_embedding_dropout,
        logit_dropout=logit_dropout,
        devices=[torch.device(f"cuda:{gpu}") for gpu in gpus] if torch.cuda.is_available() else [torch.device("cpu")],
        decoder_device_policy=decoder_device_policy,
    )
    trainable = train_cfg.get("trainable", train_cfg.get("adaptation_mode", "decoder"))
    if trainable == "lora":
        lora_rank = int(train_cfg.get("lora_rank", 8))
        lora_alpha = float(train_cfg.get("lora_alpha", 16.0))
        lora_dropout = float(train_cfg.get("lora_dropout", 0.0))
        lora_target = train_cfg.get("lora_target", "attention")
        lora_attention = train_cfg.get("lora_attention", "qkv")
        linear_count = predictor.network.apply_lora_to_linear_modules(
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target=lora_target,
        )
        attention_count = predictor.network.apply_lora_to_attention_modules(
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target=lora_target,
            matrices=lora_attention,
        )
        if linear_count + attention_count == 0:
            raise RuntimeError("No modules were selected for LoRA.")
        print(
            "Applied LoRA to "
            f"{linear_count} nn.Linear modules and {attention_count} nn.MultiheadAttention modules, "
            f"target={lora_target}, attention={lora_attention}"
        )
    decoder_devices = [
        str(next(decoder.parameters()).device)
        for decoder in predictor.network.decoder_heads
    ]
    print(f"VoxTell base device: {predictor.network.primary_device}; decoder devices: {decoder_devices}")
    predictor._upl_prompt_embeddings = prompt_embeddings
    return predictor


class UPLVoxTellModel(nn.Module):
    def __init__(
            self,
            base_model,
            num_decoders=4,
            mask_embedding_dropout=0.1,
            logit_dropout=0.05,
            devices=None,
            decoder_device_policy="secondary",
    ):
        super().__init__()
        self.devices = devices or [torch.device("cpu")]
        self.primary_device = self.devices[0]
        self.decoder_device_policy = decoder_device_policy
        original_decoder = base_model.decoder
        delattr(base_model, "decoder")
        self.base_model = base_model
        self.mask_embedding_dropout = mask_embedding_dropout
        self.logit_dropout = logit_dropout
        # num_decoders is the total number of decoder heads: one pretrained
        # decoder plus num_decoders - 1 independent copies initialized from it.
        self.decoder_heads = nn.ModuleList([original_decoder])
        for _ in range(num_decoders - 1):
            self.decoder_heads.append(copy.deepcopy(original_decoder))
        self._place_modules()

    def _decoder_device(self, head_idx):
        if self.decoder_device_policy == "secondary" and len(self.devices) > 1:
            return self.devices[1]
        if self.decoder_device_policy == "round_robin":
            return self.devices[head_idx % len(self.devices)]
        if self.decoder_device_policy == "primary":
            return self.primary_device
        raise ValueError(f"Unknown decoder_device_policy: {self.decoder_device_policy}, self.devices: {self.devices}")

    def _lora_target_specs(self, target):
        if target == "attention":
            return [
                (self.base_model, "transformer_decoder", self.base_model.transformer_decoder),
            ]
        prompt_decoder = [
            (self.base_model, "transformer_decoder", self.base_model.transformer_decoder),
            (self.base_model, "project_bottleneck_embed", self.base_model.project_bottleneck_embed),
            (self.base_model, "project_text_embed", self.base_model.project_text_embed),
            (self.base_model, "project_to_decoder_channels", self.base_model.project_to_decoder_channels),
        ]
        if target == "prompt_decoder":
            return prompt_decoder
        if target == "decoder":
            return [(self, "decoder_heads", self.decoder_heads), *prompt_decoder]
        if target == "all":
            return [(None, None, self)]
        raise ValueError(f"Unknown LoRA target: {target}")

    def apply_lora_to_linear_modules(self, rank, alpha, dropout, target):
        replaced = 0
        for parent, root_name, root in self._lora_target_specs(target):
            if target == "attention":
                continue
            if isinstance(root, nn.Linear):
                if parent is None or root_name is None:
                    raise RuntimeError("Cannot replace the top-level network module with LoRA.")
                setattr(parent, root_name, LoRALinear(root, rank, alpha, dropout))
                replaced += 1
                continue
            for module in root.modules():
                if isinstance(module, (LoRALinear, LoRAMultiheadAttention)):
                    continue
                if isinstance(module, nn.MultiheadAttention):
                    continue
                for child_name, child in list(module.named_children()):
                    if isinstance(child, (LoRALinear, LoRAMultiheadAttention)):
                        continue
                    if isinstance(child, nn.MultiheadAttention):
                        continue
                    if isinstance(child, nn.Linear):
                        setattr(module, child_name, LoRALinear(child, rank, alpha, dropout))
                        replaced += 1
        if replaced == 0 and target != "attention":
            raise RuntimeError(f"No nn.Linear modules found for LoRA target '{target}'.")
        self._place_modules()
        return replaced

    def apply_lora_to_attention_modules(self, rank, alpha, dropout, target, matrices):
        if matrices == "none":
            return 0
        replaced = 0
        for _, _, root in self._lora_target_specs(target):
            for module in root.modules():
                if isinstance(module, LoRAMultiheadAttention):
                    continue
                for child_name, child in list(module.named_children()):
                    if isinstance(child, LoRAMultiheadAttention):
                        continue
                    if isinstance(child, nn.MultiheadAttention):
                        setattr(
                            module,
                            child_name,
                            LoRAMultiheadAttention(
                                child,
                                rank=rank,
                                alpha=alpha,
                                dropout=dropout,
                                matrices=matrices,
                            ),
                        )
                        replaced += 1
        if replaced == 0:
            raise RuntimeError(f"No nn.MultiheadAttention modules found for LoRA target '{target}'.")
        self._place_modules()
        return replaced

    def _place_modules(self):
        self.base_model.to(self.primary_device)
        for head_idx, decoder in enumerate(self.decoder_heads):
            decoder.to(self._decoder_device(head_idx))
        return self

    def to(self, *args, **kwargs):
        return self._place_modules()


    def _mask_embeddings(self, img, text_embedding):
        self.base_model.to(self.primary_device)
        img = img.to(self.primary_device)
        text_embedding = text_embedding.to(self.primary_device)
        skips = self.base_model.encoder(img)
        selected_feature = skips[self.base_model.selected_decoder_layer]
        bottleneck_embed = selected_feature.permute(0, 3, 4, 2, 1).contiguous()  # (B, C, D, H, W) -> (B, H, W, D, C)
        bottleneck_embed = self.base_model.project_bottleneck_embed(bottleneck_embed)
        _, h, w, d, _ = bottleneck_embed.shape
        pos = PositionalEncoding3D(self.base_model.query_dim).to(bottleneck_embed.device)
        pos_embed = pos(torch.zeros(1, h, w, d, self.base_model.query_dim, device=bottleneck_embed.device,
                                    dtype=bottleneck_embed.dtype, ))
        pos_embed = pos_embed.permute(1, 2, 3, 0, 4).reshape(-1, img.shape[0], self.base_model.query_dim)
        bottleneck_embed = bottleneck_embed.permute(1, 2, 3, 0, 4).reshape(-1, img.shape[0],
                                                                           self.base_model.query_dim)  # (H*W*D, B, query_dim)

        text_embedding = text_embedding.squeeze(2)  # (B, N, 1, D) -> (B, N, D)
        text_embed = text_embedding.permute(1, 0, 2).contiguous()  # (N, B, D)
        text_embed = self.base_model.project_text_embed(text_embed)

        mask_embedding, _ = self.base_model.transformer_decoder(
            tgt=text_embed,
            memory=bottleneck_embed,
            pos=pos_embed,
            memory_key_padding_mask=None,
        )
        mask_embedding = mask_embedding.permute(1, 0, 2).contiguous()
        mask_embeddings = [
            projection(mask_embedding)
            for projection in self.base_model.project_to_decoder_channels
        ]  # 把融合后的 text-image embedding 投影到 VoxTell decoder 各个 stage 需要的 channel 维度。返回的是一个list，每个元素对应 decoder 的一个融合阶段
        return skips, text_embedding.shape[1], mask_embeddings

    def _forward_one_decoder(self, img, text_embedding, decoder, decoder_device):
        skips, num_prompts, mask_embeddings = self._mask_embeddings(img, text_embedding)
        decoder.to(decoder_device)
        decoder_skips = [skip.to(decoder_device) for skip in skips]
        prompt_outputs = []
        for prompt_idx in range(num_prompts):
            prompt_embeds = [
                F.dropout(
                    m[:, prompt_idx:prompt_idx + 1].to(decoder_device),
                    p=self.mask_embedding_dropout,
                    training=self.training,
                )
                for m in mask_embeddings  # 对mask embedding做dropout
            ]
            prompt_outputs.append(decoder(decoder_skips, prompt_embeds))
        outs = [torch.cat(scale_outs, dim=1) for scale_outs in zip(*prompt_outputs)]  # 多prompt拼接
        if not self.base_model.deep_supervision:
            outs = outs[0]  # 返回多尺度输出列表，就只用最高分辨率输出
        outs = F.dropout3d(outs, p=self.logit_dropout, training=self.training)  # 对输出logits做dropout
        return outs.to(img.device)

    def forward_all(self, img, text_embedding, use_intensity_augmentations=False):
        decoder_outputs = []
        for head_idx, decoder in enumerate(self.decoder_heads):
            intensity_gamma = _decoder_intensity_gamma(head_idx, use_intensity_augmentations)
            enhanced_img = _minmax_gamma_tensor(img, intensity_gamma)
            outs = self._forward_one_decoder(enhanced_img, text_embedding, decoder, self._decoder_device(head_idx))
            decoder_outputs.append(outs)
        return decoder_outputs

    def forward(self, img, text_embedding=None):
        outputs = self.forward_all(img, text_embedding)
        return torch.stack(outputs, dim=0).mean(dim=0)


def _embed_prompt(predictor, prompt):
    embeddings = predictor.embed_text_prompts([prompt])
    return embeddings.detach().clone().to(predictor.device)  # clone()可以把 torch.inference_mode() 里生成的 tensor 变成普通 tensor


def _predict_single_image_with_embeddings(predictor, image, embeddings, threshold=0.5):
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image

    data, bbox, orig_shape = predictor.preprocess(image)
    old_perform_everything_on_device = predictor.perform_everything_on_device
    predictor.perform_everything_on_device = False
    try:
        with torch.no_grad():
            logits = predictor.predict_sliding_window_return_logits(data, embeddings.to(predictor.device)).to("cpu")
            prediction = (torch.sigmoid(logits.float()) > threshold)
    finally:
        predictor.perform_everything_on_device = old_perform_everything_on_device
        if predictor.device.type == "cuda":
            torch.cuda.empty_cache()

    segmentation_reverted_cropping = np.zeros([prediction.shape[0], *orig_shape], dtype=np.uint8)
    segmentation_reverted_cropping = insert_crop_into_image(segmentation_reverted_cropping, prediction, bbox)
    return segmentation_reverted_cropping


def _decoder_input_images(image, num_decoders, use_intensity_augmentations=False):
    images = []
    for head_idx in range(num_decoders):
        intensity_gamma = _decoder_intensity_gamma(head_idx, use_intensity_augmentations)
        enhanced = _minmax_gamma_numpy(image, intensity_gamma)
        images.append(enhanced.copy())
    return images


def _sliding_window_decoder_probabilities(predictor, input_image, embeddings, use_intensity_augmentations=False,
                                          return_decoder_inputs=False):
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian

    data, slicer_revert_padding = pad_nd_image(
        input_image,
        predictor.patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    slicers = predictor._internal_get_sliding_window_slicers(data.shape[1:])
    num_decoders = len(predictor.network.decoder_heads)
    results = torch.zeros((num_decoders, *data.shape[1:]), dtype=torch.float32, device="cpu")
    n_predictions = torch.zeros(data.shape[1:], dtype=torch.float32, device="cpu")
    gaussian = compute_gaussian(
        tuple(predictor.patch_size),
        sigma_scale=1.0 / 8,
        value_scaling_factor=10,
        device=torch.device("cpu"),
    ).float()

    was_training = predictor.network.training
    predictor.network.eval()
    embeddings = embeddings.to(predictor.device)
    with torch.no_grad():
        for tile_slice in slicers:
            patch = torch.clone(data[tile_slice][None], memory_format=torch.contiguous_format).to(predictor.device)
            logits_all = predictor.network.forward_all(
                patch,
                embeddings,
                use_intensity_augmentations=use_intensity_augmentations,
            )
            probs = torch.cat(
                [
                    torch.sigmoid(torch.nan_to_num(logits[:, 0:1].float(), nan=0.0, posinf=20.0, neginf=-20.0)).cpu()
                    for logits in logits_all
                ],
                dim=1,
            )[0]
            prob_slice = (slice(None), *tile_slice[1:])
            results[prob_slice] += probs * gaussian
            n_predictions[tile_slice[1:]] += gaussian
    predictor.network.train(was_training)
    results = results / torch.clamp(n_predictions[None], min=1e-6)
    results = results[(slice(None), *slicer_revert_padding[1:])]
    probabilities = results.numpy()
    if not return_decoder_inputs:
        return probabilities
    decoder_inputs = _decoder_input_images(input_image.numpy()[0], num_decoders, use_intensity_augmentations)
    return probabilities, decoder_inputs


def _training_tiles(image, patch_size, tile_step_size=0.5):
    '''
    将3d volume划窗划分为patch_size大小的patch并返回，tile_step_size表示patch之间的重叠比例，0.5表示patch之间有50%的重叠
    '''
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

    data, _ = pad_nd_image(  # 填充边界，确保patch_size整数倍
        image,
        patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    steps = compute_steps_for_sliding_window(data.shape[1:], patch_size, tile_step_size)
    for sx in steps[0]:
        for sy in steps[1]:
            for sz in steps[2]:
                tile_slice = (slice(None), slice(sx, sx + patch_size[0]), slice(sy, sy + patch_size[1]),
                              slice(sz, sz + patch_size[2]))
                yield data[tile_slice][None]


def _crop_label_to_bbox(label, bbox):
    if label.ndim == 4 and label.shape[0] == 1:
        label = label[0]
    slicer = tuple(slice(int(start), int(end)) for start, end in bbox)
    return label[slicer]


def _decoder_liver_metric_rows(
        probabilities,
        gt_liver,
        threshold,
        case_name,
        sequence,
        iteration,
):
    rows = []
    for decoder_idx, probability in enumerate(probabilities):
        prediction = probability > threshold
        dice, iou = _binary_dice_iou(prediction, gt_liver)
        rows.append(
            {
                "iteration": int(iteration),
                "sequence": sequence,
                "case": case_name,
                "decoder": decoder_idx,
                "dice": dice,
                "iou": iou,
                "miou": iou,
                "pred_liver_voxels": int(prediction.sum(dtype=np.int64)),
                "gt_liver_voxels": int(gt_liver.sum(dtype=np.int64)),
            }
        )
    mean_prediction = np.mean(probabilities, axis=0) > threshold
    dice, iou = _binary_dice_iou(mean_prediction, gt_liver)
    rows.append(
        {
            "iteration": int(iteration),
            "sequence": sequence,
            "case": case_name,
            "decoder": "mean",
            "dice": dice,
            "iou": iou,
            "miou": iou,
            "pred_liver_voxels": int(mean_prediction.sum(dtype=np.int64)),
            "gt_liver_voxels": int(gt_liver.sum(dtype=np.int64)),
        }
    )
    return rows


def _write_decoder_metric_tables(decoder_metric_rows, output_root):
    if not decoder_metric_rows:
        return
    output_root = Path(output_root)
    per_case_path = output_root / "decoder_metrics_per_case.csv"
    fieldnames = [
        "iteration",
        "sequence",
        "case",
        "decoder",
        "dice",
        "iou",
        "miou",
        "pred_liver_voxels",
        "gt_liver_voxels",
    ]
    with per_case_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(decoder_metric_rows)

    decoder_ids = sorted({str(row["decoder"]) for row in decoder_metric_rows}, key=lambda x: (x != "mean", x))
    summary_rows = []
    for decoder_id in decoder_ids:
        rows = [row for row in decoder_metric_rows if str(row["decoder"]) == decoder_id]
        mean_dice = float(np.mean([float(row["dice"]) for row in rows]))
        mean_iou = float(np.mean([float(row["iou"]) for row in rows]))
        summary_rows.append(
            {
                "decoder": decoder_id,
                "mean_dice": mean_dice,
                "mean_iou": mean_iou,
                "mean_miou": mean_iou,
                "num_cases": len(rows),
            }
        )
    summary_path = output_root / "decoder_metrics_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["decoder", "mean_dice", "mean_iou", "mean_miou", "num_cases"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Saved decoder per-case metrics: {per_case_path}")
    print(f"Saved decoder summary metrics: {summary_path}")
    for row in summary_rows:
        print(
            "Decoder {decoder}: mean Dice={mean_dice:.6f}, mean mIoU={mean_iou:.6f}, n={num_cases}".format(
                **row
            )
        )


def prepare_sampling_masks(config, predictor, cases, sampling_mask_dir):
    train_cfg = config["train"]
    liver_label = int(train_cfg.get("liver_label", 5))
    crop_nonzero = _as_bool(train_cfg.get("crop_to_nonzero", True), True)
    sampling_mask_dir = Path(sampling_mask_dir)
    sampling_mask_dir.mkdir(parents=True, exist_ok=True)
    missing = [image_path for image_path, _ in cases if not (sampling_mask_dir / f"{image_path.name}.npz").exists()]
    if not missing:
        print(f"Using cached GT foreground sampling masks from {sampling_mask_dir}")
        return

    reader_writer = _load_voxtell_io()
    label_paths = dict(cases)
    print(f"Preparing {len(missing)} GT foreground-guided crop masks")
    for index, image_path in enumerate(missing, start=1):
        label_path = label_paths[image_path]
        print(f"[sampling {index}/{len(missing)}] {image_path.name}")
        image, _ = reader_writer.read_images([str(image_path)])
        label, _ = reader_writer.read_seg(str(label_path))
        _, bbox, _ = _preprocess_image(predictor, image, crop_nonzero)
        cropped_label = _crop_label_to_bbox(label, bbox)
        mask = (cropped_label == liver_label).astype(np.uint8)
        np.savez_compressed(sampling_mask_dir / f"{image_path.name}.npz", mask=mask)


def _gpu_list(gpu):
    if isinstance(gpu, (list, tuple)):
        return [int(item) for item in gpu]
    if isinstance(gpu, str) and "," in gpu:
        return [int(item.strip()) for item in gpu.split(",") if item.strip()]
    return [int(gpu)]


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _masked_channel_dice_loss(probability, target, mask):
    probability = probability.float()
    target = target.float()
    mask = mask.float()
    masked_probability = probability * mask
    masked_target = target * mask
    numerator = 2.0 * torch.sum(masked_probability * masked_target) + 1e-5
    denominator = torch.sum(masked_probability) + torch.sum(masked_target) + 1e-5
    return 1.0 - numerator / denominator


def _binary_upl_dice_loss(foreground_probability, foreground_pseudo, foreground_confidence, background_confidence):
    foreground_target = foreground_pseudo * foreground_confidence
    background_target = (1.0 - foreground_pseudo) * background_confidence
    reliable_mask = torch.clamp(foreground_confidence + background_confidence, 0.0, 1.0)
    foreground_loss = _masked_channel_dice_loss(foreground_probability, foreground_target, reliable_mask)
    background_loss = _masked_channel_dice_loss(1.0 - foreground_probability, background_target, reliable_mask)
    return foreground_loss + background_loss


def _entropy_probability_loss(probability, mask=None):
    probability = torch.nan_to_num(probability.float(), nan=0.5, posinf=1.0, neginf=0.0)
    probability = torch.clamp(probability, 1e-6, 1.0 - 1e-6)
    entropy = -(
            probability * torch.log2(probability)
            + (1.0 - probability) * torch.log2(1.0 - probability)
    )
    if mask is not None:
        mask = mask.to(device=entropy.device, dtype=entropy.dtype)
        denominator = mask.sum().clamp_min(1.0)
        return (entropy * mask).sum() / denominator
    return entropy.mean()


def _stage1_entropy_loss(
        mean_probability,
        probabilities,
        mode,
        pseudo_threshold,
        background_threshold,
        uncertainty_threshold,
        confidence_threshold,
):
    mode = str(mode).strip().lower()
    if mode in {"off", "none", "disabled", "zero"}:
        return mean_probability.new_zeros(())
    if mode in {"global", "all"}:
        return _entropy_probability_loss(mean_probability)

    stacked_probabilities = torch.stack(probabilities, dim=0)
    uncertainty = stacked_probabilities.std(dim=0, unbiased=False)
    reliable = uncertainty <= uncertainty_threshold

    if mode in {"confident", "high_confidence", "high-confidence"}:
        confidence = torch.abs(mean_probability - 0.5) * 2.0
        mask = (confidence >= confidence_threshold) & reliable
        return _entropy_probability_loss(mean_probability, mask.float())

    if mode in {"exclude_boundary", "no_boundary", "boundary_ignore", "ignore_boundary"}:
        boundary = (
            ((mean_probability > background_threshold) & (mean_probability < pseudo_threshold))
            | (uncertainty > uncertainty_threshold)
        )
        return _entropy_probability_loss(mean_probability, (~boundary).float())

    raise ValueError(
        f"Unknown entropy_mode={mode!r}. Use one of: global, off, confident, exclude_boundary."
    )


def _pseudo_from_first_forward(logits_all, pseudo_threshold, background_threshold, uncertainty_threshold):
    probabilities = torch.stack([torch.sigmoid(logits[:, 0:1].float()) for logits in logits_all], dim=0)
    probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0)
    mean_probability = probabilities.mean(dim=0)
    uncertainty = probabilities.std(dim=0, unbiased=False)
    reliable = uncertainty <= uncertainty_threshold
    foreground_confidence = ((mean_probability >= pseudo_threshold) & reliable).float().detach()
    background_confidence = ((mean_probability <= background_threshold) & reliable).float().detach()
    pseudo = (mean_probability >= pseudo_threshold).float().detach()
    return pseudo, foreground_confidence, background_confidence


def _stage2_pseudo_regions_from_first_forward(
        logits_all,
        pseudo_threshold,
        background_threshold,
        uncertainty_threshold,
        core_vote_fraction,
        envelope_vote_fraction,
        background_vote_fraction,
        envelope_threshold,
):
    probabilities = torch.stack([torch.sigmoid(logits[:, 0:1].float()) for logits in logits_all], dim=0)
    probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0)
    mean_probability = probabilities.mean(dim=0)
    uncertainty = probabilities.std(dim=0, unbiased=False)
    reliable = uncertainty <= uncertainty_threshold

    # 统计T次预测里，满足条件的次数占总次数比例（0~1）
    foreground_votes = (probabilities >= pseudo_threshold).float().mean(dim=0)
    envelope_votes = (probabilities >= envelope_threshold).float().mean(dim=0)
    background_votes = (probabilities <= background_threshold).float().mean(dim=0)

    core_fg = (foreground_votes >= core_vote_fraction) & (mean_probability >= pseudo_threshold) & reliable # 高可靠前景
    envelope_fg = envelope_votes >= envelope_vote_fraction  # 前景包络区
    reliable_bg = (background_votes >= background_vote_fraction) & reliable  # 高可靠背景
    boundary_shell = envelope_fg & (~core_fg)  # 边界壳

    pseudo = (mean_probability >= pseudo_threshold).float().detach()
    foreground_confidence = core_fg.float().detach()
    background_confidence = reliable_bg.float().detach()
    stats = {
        "core_fg": float(foreground_confidence.sum().item()),
        "envelope_fg": float(envelope_fg.float().sum().item()),
        "boundary_shell": float(boundary_shell.float().sum().item()),
        "reliable_bg": float(background_confidence.sum().item()),
    }
    return pseudo, foreground_confidence, background_confidence, boundary_shell.float().detach(), stats


def _dilate_mask_3d(mask, radius):
    radius = int(radius)
    if radius <= 0:
        return mask.bool()
    mask_float = mask.float()
    kernel_size = 2 * radius + 1
    padding = radius
    while mask_float.dim() < 5:
        mask_float = mask_float.unsqueeze(0)
    dilated = F.max_pool3d(mask_float, kernel_size=kernel_size, stride=1, padding=padding)
    return (dilated > 0).to(device=mask.device)


def _stage2_soft_shell_regions_from_first_forward(
        logits_all,
        pseudo_threshold,
        background_threshold,
        uncertainty_threshold,
        envelope_threshold,
        soft_shell_w_min,
        restrict_bg_outside_envelope=False,
        bg_envelope_dilation=0,
):
    '''
    基于概率区间直接划分边界过渡区域
    '''
    probabilities = torch.stack([torch.sigmoid(logits[:, 0:1].float()) for logits in logits_all], dim=0)
    probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0)
    mean_probability = probabilities.mean(dim=0)
    uncertainty = probabilities.std(dim=0, unbiased=False)
    reliable = uncertainty <= uncertainty_threshold

    pseudo = (mean_probability >= pseudo_threshold).float().detach()
    foreground_confidence = ((mean_probability >= pseudo_threshold) & reliable).float().detach()
    background_confidence = ((mean_probability <= background_threshold) & reliable)

    envelope_fg = mean_probability >= envelope_threshold
    if restrict_bg_outside_envelope:
        dilated_envelope = _dilate_mask_3d(envelope_fg, bg_envelope_dilation)
        background_confidence = background_confidence & (~dilated_envelope)  # 膨胀后的前景区域内部允许算作可信背景

    boundary_shell = (
            (mean_probability > background_threshold)
            & (mean_probability < pseudo_threshold)
    )
    if restrict_bg_outside_envelope:
        boundary_shell = boundary_shell | (envelope_fg & (~foreground_confidence.bool()))

    reliability = 1.0 - torch.clamp(uncertainty / max(float(uncertainty_threshold), 1e-6), 0.0, 1.0)
    soft_weight = float(soft_shell_w_min) + (1.0 - float(soft_shell_w_min)) * reliability
    soft_weight = (soft_weight * boundary_shell.float()).detach()
    soft_target = mean_probability.detach()

    stats = {
        "core_fg": float(foreground_confidence.sum().item()),
        "envelope_fg": float(envelope_fg.float().sum().item()),
        "boundary_shell": float(boundary_shell.float().sum().item()),
        "reliable_bg": float(background_confidence.float().sum().item()),
        "soft_shell_weight_sum": float(soft_weight.sum().item()),
    }
    return (
        pseudo,
        foreground_confidence,
        background_confidence.float().detach(),
        boundary_shell.float().detach(),
        soft_target,
        soft_weight,
        stats,
    )


def _boundary_shell_consistency_loss(probabilities, boundary_shell):
    if boundary_shell is None:
        return probabilities[0].new_zeros(())
    mask = boundary_shell.to(device=probabilities[0].device, dtype=probabilities[0].dtype)
    if torch.sum(mask) < 1:
        return probabilities[0].new_zeros(())
    stacked = torch.stack(probabilities, dim=0)
    target = stacked.mean(dim=0).detach()
    squared_error = (stacked - target).pow(2)
    return (squared_error * mask.unsqueeze(0)).sum() / (mask.sum() * stacked.shape[0]).clamp_min(1.0)


def _boundary_shell_soft_teacher_loss(probabilities, soft_target, soft_weight):
    if soft_target is None or soft_weight is None:
        return probabilities[0].new_zeros(())
    target = soft_target.to(device=probabilities[0].device, dtype=probabilities[0].dtype)
    weight = soft_weight.to(device=probabilities[0].device, dtype=probabilities[0].dtype)
    if torch.sum(weight) < 1e-6:
        return probabilities[0].new_zeros(())
    losses = [(probability - target).pow(2) * weight for probability in probabilities]
    return torch.stack([loss.sum() / weight.sum().clamp_min(1.0) for loss in losses]).sum()


def _scheduled_boundary_weight(train_cfg, epoch_index):
    base_weight = float(train_cfg.get("boundary_soft_weight", train_cfg.get("boundary_consistency_weight", 0.05)))
    final_weight = float(train_cfg.get("boundary_soft_final_weight", base_weight))
    warmup_epochs = int(train_cfg.get("boundary_soft_warmup_epochs", 0))
    schedule = str(train_cfg.get("boundary_soft_schedule", "constant")).strip().lower()
    current_epoch = epoch_index + 1
    if schedule not in {"linear_decay", "linear", "warmup_linear_decay"}:
        return base_weight
    if warmup_epochs > 0 and current_epoch <= warmup_epochs:  # 预热：0->base
        return base_weight * current_epoch / warmup_epochs
    remaining_epochs = max(int(train_cfg.get("num_epochs", 1)) - warmup_epochs, 1)
    progress = min(max((current_epoch - warmup_epochs) / remaining_epochs, 0.0), 1.0) # 衰减：base->final
    return base_weight + (final_weight - base_weight) * progress


def adapt_voxtell(config, predictor, train_cases, val_cases, adapted_model_dir, result_dir, embeddings=None):
    train_cfg = config["train"]
    prompt = train_cfg.get("prompt", "liver")
    batch_size = int(train_cfg.get("batch_size", 1))
    num_epochs = int(train_cfg.get("num_epochs", 15))
    lr = float(train_cfg.get("lr", 1e-5))
    entropy_weight = float(train_cfg.get("entropy_weight", 1.0))
    entropy_mode = train_cfg.get("entropy_mode", "global")
    entropy_confidence_threshold = float(train_cfg.get("entropy_confidence_threshold", 0.8))
    dice_weight = float(train_cfg.get("dice_weight", 1.0))
    pseudo_region_mode = str(train_cfg.get("pseudo_region_mode", "upl")).strip().lower()
    core_vote_fraction = float(train_cfg.get("core_vote_fraction", 0.5))
    envelope_vote_fraction = float(train_cfg.get("envelope_vote_fraction", 0.25))
    background_vote_fraction = float(train_cfg.get("background_vote_fraction", 1.0))
    boundary_consistency_weight = float(train_cfg.get("boundary_consistency_weight", 0.05))
    boundary_soft_weight = float(train_cfg.get("boundary_soft_weight", boundary_consistency_weight))
    boundary_soft_w_min = float(train_cfg.get("boundary_soft_w_min", 0.5))
    restrict_bg_outside_envelope = _as_bool(train_cfg.get("restrict_bg_outside_envelope", False), False)
    bg_envelope_dilation = int(train_cfg.get("bg_envelope_dilation", 0))
    background_threshold = float(train_cfg.get("background_threshold", train_cfg.get("background_conf_threshold", 0.1)))
    pseudo_threshold = float(train_cfg.get("pseudo_threshold", 0.5))
    envelope_threshold = float(train_cfg.get("envelope_threshold", pseudo_threshold))
    uncertainty_threshold = float(train_cfg.get("uncertainty_threshold", 0.05))
    min_pseudo_foreground = int(train_cfg.get("min_pseudo_foreground", 1))
    patch_size = tuple(int(x) for x in train_cfg.get("train_patch_size", [96, 96, 96]))
    use_amp = _as_bool(train_cfg.get("use_amp", True), True) and predictor.device.type == "cuda"
    train_decoder_only = _as_bool(train_cfg.get("train_decoder_only", True), True)
    trainable = train_cfg.get("trainable", train_cfg.get("adaptation_mode", "decoder"))
    foreground_crop_prob = float(train_cfg.get("foreground_crop_prob", 0.8))
    sampling_mask_dir = train_cfg.get("sampling_mask_dir", None)
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    use_full_image = _as_bool(train_cfg.get("use_full_image", False), False)
    use_decoder_intensity_augmentations = _as_bool(
        train_cfg.get(
            "use_decoder_intensity_augmentations",
            train_cfg.get("use_decoder_rotations", False),
        ),
        False,
    )
    full_image_divisibility = int(train_cfg.get("full_image_divisibility", 32))
    crop_nonzero = _as_bool(train_cfg.get("crop_to_nonzero", True), True)
    tile_training = _as_bool(train_cfg.get("tile_training", False), False)
    tile_step_size = float(train_cfg.get("tile_step_size", 0.5))

    if batch_size != 1:
        raise ValueError("VoxTell prompt embeddings are prepared for batch_size=1 in this script.")

    embeddings = _embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    dataset = VoxTellCropDataset(
        train_cases,
        patch_size,
        predictor,
        sampling_mask_dir=sampling_mask_dir,
        foreground_crop_prob=foreground_crop_prob,
        use_full_image=use_full_image,
        full_image_divisibility=full_image_divisibility,
        crop_nonzero=crop_nonzero,
        tile_training=tile_training,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    if trainable == "lora":
        for parameter in predictor.network.parameters():
            parameter.requires_grad = False
        for module in predictor.network.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad = True
                module.lora_B.requires_grad = True
            elif isinstance(module, LoRAMultiheadAttention):
                for name, parameter in module.named_parameters(recurse=False):
                    if name.startswith("lora_"):
                        parameter.requires_grad = True
        optimizer_params = [parameter for parameter in predictor.network.parameters() if parameter.requires_grad]
        if not optimizer_params:
            raise RuntimeError("No LoRA parameters are trainable. Set trainable=lora before building the predictor.")
    elif train_decoder_only:
        for parameter in predictor.network.base_model.parameters():
            parameter.requires_grad = False
        for parameter in predictor.network.decoder_heads.parameters():
            parameter.requires_grad = True
        optimizer_params = list(predictor.network.decoder_heads.parameters())
    else:
        for parameter in predictor.network.parameters():
            parameter.requires_grad = True
        optimizer_params = list(predictor.network.parameters())
    total_params = sum(parameter.numel() for parameter in predictor.network.parameters())
    trainable_params = sum(parameter.numel() for parameter in optimizer_params)
    print(f"Trainable mode: {trainable}; trainable parameters: {trainable_params}/{total_params}")
    print(
        "Entropy: mode={} weight={} confidence_threshold={} uncertainty_threshold={}".format(
            entropy_mode,
            entropy_weight,
            entropy_confidence_threshold,
            uncertainty_threshold,
        )
    )
    print(
        "Pseudo regions: mode={} core_vote={} envelope_vote={} bg_vote={} envelope_threshold={} boundary_consistency_weight={} boundary_soft_weight={} boundary_soft_w_min={} restrict_bg_outside_envelope={} bg_envelope_dilation={}".format(
            pseudo_region_mode,
            core_vote_fraction,
            envelope_vote_fraction,
            background_vote_fraction,
            envelope_threshold,
            boundary_consistency_weight,
            boundary_soft_weight,
            boundary_soft_w_min,
            restrict_bg_outside_envelope,
            bg_envelope_dilation,
        )
    )
    optimizer = torch.optim.Adam(optimizer_params, lr=lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    result_dir = Path(result_dir)
    baseline_metrics_csv = train_cfg.get("baseline_metrics_csv", None)
    if baseline_metrics_csv:
        baseline_rows = _read_metric_rows(baseline_metrics_csv)
        print(f"Loaded baseline metrics from {baseline_metrics_csv}; n={len(baseline_rows)}")
    else:
        print("Validating zero-shot VoxTell before adaptation")
        _, _, baseline_rows = validate_and_save_voxtell_masks(
            config,
            predictor,
            val_cases,
            result_dir,
            iteration=0,
            embeddings=embeddings,
            baseline_rows=None,
        )

    predictor.network.train()
    for epoch in range(num_epochs):
        print(f"Adapt VoxTell epoch {epoch + 1}/{num_epochs}")
        current_boundary_soft_weight = _scheduled_boundary_weight(train_cfg, epoch)
        if pseudo_region_mode in {"soft_shell", "stage2a_soft_shell", "stage2b_soft_shell", "stage2c_soft_shell"}:
            print(f"Boundary soft teacher weight: {current_boundary_soft_weight:.6f}")
        for data in loader:
            optimizer.zero_grad(set_to_none=True)
            case_loss = 0.0
            case_dice = 0.0
            case_entropy = 0.0
            case_consistency = 0.0
            case_confident_fg = 0.0
            case_confident_all = 0.0
            case_boundary_shell = 0.0
            case_reliable_bg = 0.0
            case_prob_mean = 0.0
            case_prob_max = 0.0
            trained_tiles = 0
            skipped_tiles = 0
            image_volume = data["image"][0] if tile_training else data["image"].to(predictor.device).detach()
            tiles = list(_training_tiles(image_volume, patch_size, tile_step_size)) if tile_training else [image_volume]
            tile_loss_scale = 1.0 / max(len(tiles), 1)  # 每个patch的权重系数
            for tile in tiles:
                image = tile.to(predictor.device).detach()
                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        first_logits_all = predictor.network.forward_all(  # 对一个patch进行多次前向传播（不同的数据增强）
                            image,
                            embeddings,
                            use_intensity_augmentations=use_decoder_intensity_augmentations,
                        )
                    boundary_shell = None
                    soft_target = None
                    soft_weight = None
                    region_stats = None
                    if pseudo_region_mode in {"core_shell_bg", "stage2", "regional"}:
                        (
                            pseudo,
                            foreground_confidence,
                            background_confidence,
                            boundary_shell,
                            region_stats,
                        ) = _stage2_pseudo_regions_from_first_forward(
                            first_logits_all,
                            pseudo_threshold,
                            background_threshold,
                            uncertainty_threshold,
                            core_vote_fraction,
                            envelope_vote_fraction,
                            background_vote_fraction,
                            envelope_threshold,
                        )
                    elif pseudo_region_mode in {
                        "soft_shell",
                        "stage2a_soft_shell",
                        "stage2b_soft_shell",
                        "stage2c_soft_shell",
                    }:
                        (
                            pseudo,
                            foreground_confidence,
                            background_confidence,
                            boundary_shell,
                            soft_target,
                            soft_weight,
                            region_stats,
                        ) = _stage2_soft_shell_regions_from_first_forward(
                            first_logits_all,
                            pseudo_threshold,
                            background_threshold,
                            uncertainty_threshold,
                            envelope_threshold,
                            boundary_soft_w_min,
                            restrict_bg_outside_envelope=restrict_bg_outside_envelope,
                            bg_envelope_dilation=bg_envelope_dilation,
                        )
                    elif pseudo_region_mode in {"upl", "original", "baseline"}:
                        pseudo, foreground_confidence, background_confidence = _pseudo_from_first_forward(
                            first_logits_all,
                            pseudo_threshold,
                            background_threshold,
                            uncertainty_threshold,
                        )
                    else:
                        raise ValueError(
                            f"Unknown pseudo_region_mode={pseudo_region_mode!r}. Use upl, core_shell_bg, or soft_shell."
                        )
                    del first_logits_all
                    if predictor.device.type == "cuda":
                        torch.cuda.empty_cache()
                reliable_foreground = pseudo * foreground_confidence
                if torch.sum(reliable_foreground) < min_pseudo_foreground:
                    skipped_tiles += 1
                    continue

                with torch.amp.autocast('cuda', enabled=use_amp):
                    logits_all = [
                        logits[:, 0:1]
                        for logits in predictor.network.forward_all(
                            image,
                            embeddings,
                            use_intensity_augmentations=use_decoder_intensity_augmentations,
                        )
                    ]
                logits_all = [torch.nan_to_num(logits.float(), nan=0.0, posinf=20.0, neginf=-20.0) for logits in
                              logits_all]
                probabilities = [torch.sigmoid(logits) for logits in logits_all]
                dice_loss = torch.stack([
                    _binary_upl_dice_loss(
                        probability,
                        pseudo,
                        foreground_confidence,
                        background_confidence,
                    )
                    for probability in probabilities
                ]).sum()
                mean_probability = torch.stack(probabilities, dim=0).mean(dim=0)
                entropy_loss = _stage1_entropy_loss(
                    mean_probability,
                    probabilities,
                    entropy_mode,
                    pseudo_threshold,
                    background_threshold,
                    uncertainty_threshold,
                    entropy_confidence_threshold,
                )
                if pseudo_region_mode in {
                    "soft_shell",
                    "stage2a_soft_shell",
                    "stage2b_soft_shell",
                    "stage2c_soft_shell",
                }:
                    consistency_loss = _boundary_shell_soft_teacher_loss(probabilities, soft_target, soft_weight)
                    boundary_loss_weight = current_boundary_soft_weight
                else:
                    consistency_loss = _boundary_shell_consistency_loss(probabilities, boundary_shell)
                    boundary_loss_weight = boundary_consistency_weight
                loss = (
                    dice_weight * dice_loss
                    + entropy_weight * entropy_loss
                    + boundary_loss_weight * consistency_loss
                )
                if not torch.isfinite(loss):
                    skipped_tiles += 1
                    continue
                scaler.scale(loss * tile_loss_scale).backward()
                trained_tiles += 1
                confident_all = foreground_confidence + background_confidence
                case_loss += float(loss.item())
                case_dice += float(dice_loss.item())
                case_entropy += float(entropy_loss.item())
                case_consistency += float(consistency_loss.item())
                case_confident_fg += float(torch.sum(reliable_foreground).item())
                case_confident_all += float(torch.sum(confident_all).item())
                if region_stats is not None:
                    case_boundary_shell += float(region_stats["boundary_shell"])
                    case_reliable_bg += float(region_stats["reliable_bg"])
                case_prob_mean += float(mean_probability.mean().item())
                case_prob_max = max(case_prob_max, float(mean_probability.max().item()))
                del logits_all, probabilities, loss, dice_loss, entropy_loss, consistency_loss, mean_probability
                if predictor.device.type == "cuda":
                    torch.cuda.empty_cache()

            if trained_tiles == 0:
                print(f"Skip {data['name'][0]}: no trainable tiles, skipped_tiles={skipped_tiles}")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(optimizer_params, max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            print(
                "loss={:.6f} dice={:.6f} entropy={:.6f} consistency={:.6f} confident_fg={:.0f} confident_all={:.0f} boundary_shell={:.0f} reliable_bg={:.0f} prob_mean={:.4f} prob_max={:.4f} trained_tiles={} skipped_tiles={}".format(
                    case_loss / trained_tiles,
                    case_dice / trained_tiles,
                    case_entropy / trained_tiles,
                    case_consistency / trained_tiles,
                    case_confident_fg,
                    case_confident_all,
                    case_boundary_shell,
                    case_reliable_bg,
                    case_prob_mean / trained_tiles,
                    case_prob_max,
                    trained_tiles,
                    skipped_tiles,
                )
            )
        validate_and_save_voxtell_masks(
            config,
            predictor,
            val_cases,
            result_dir,
            iteration=epoch + 1,
            embeddings=embeddings,
            baseline_rows=baseline_rows,
        )

    adapted_model_dir = Path(adapted_model_dir)
    adapted_model_dir.mkdir(parents=True, exist_ok=True)
    source_model_dir = Path(config["train"].get("voxtell_model_dir", "/data/zy/VoxTell_from_disk/model"))
    plans_src = source_model_dir / "plans.json"
    if plans_src.exists():
        shutil.copy2(plans_src, adapted_model_dir / "plans.json")
    checkpoint_path = adapted_model_dir / "checkpoint_final.pth"
    torch.save(
        {
            "network_weights": predictor.network.state_dict(),
            "upl_num_decoders": len(predictor.network.decoder_heads),
            "mask_embedding_dropout": predictor.network.mask_embedding_dropout,
            "logit_dropout": predictor.network.logit_dropout,
            "architecture": "UPLVoxTellModel",
            "trainable": train_cfg.get("trainable", train_cfg.get("adaptation_mode", "decoder")),
            "lora_rank": int(train_cfg.get("lora_rank", 8)),
            "lora_alpha": float(train_cfg.get("lora_alpha", 16.0)),
            "lora_dropout": float(train_cfg.get("lora_dropout", 0.0)),
            "lora_target": train_cfg.get("lora_target", "attention"),
            "lora_attention": train_cfg.get("lora_attention", "qkv"),
        },
        checkpoint_path,
    )
    predictor.network.eval()
    print(f"Saved adapted VoxTell checkpoint to {checkpoint_path}")
    return checkpoint_path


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
        prediction = _predict_single_image_with_embeddings(predictor, image, embeddings, predict_threshold)[0].astype(
            np.uint8)
        gt_liver = np.squeeze(label == liver_label)
        metrics = _binary_segmentation_metrics(prediction > 0, gt_liver)

        pred_path = pred_dir / image_path.name
        reader_writer.write_seg(prediction, str(pred_path), image_props)
        row = {"case": image_path.name}
        row.update(metrics)
        row["prediction"] = str(pred_path)
        rows.append(row)

    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    mean_dice = float(np.mean([row["dice"] for row in rows]))
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    print(f"Adapted VoxTell mean Dice={mean_dice:.6f}, mean IoU={mean_iou:.6f}, n={len(rows)}")
    print(f"Saved predictions to {pred_dir}")
    print(f"Saved metrics to {metrics_path}")


@torch.no_grad()
def validate_and_save_voxtell_masks(
        config,
        predictor,
        cases,
        output_dir,
        iteration,
        embeddings=None,
        baseline_rows=None,
):
    train_cfg = config["train"]
    prompt = train_cfg.get("prompt", "liver")
    liver_label = int(train_cfg.get("liver_label", 5))
    sequence = train_cfg.get("sequence", "P0")
    predict_threshold = float(train_cfg.get("predict_threshold", 0.5))
    crop_nonzero = _as_bool(train_cfg.get("crop_to_nonzero", True), True)
    save_decoder_metrics = _as_bool(train_cfg.get("save_decoder_metrics", True), True)
    use_decoder_intensity_augmentations = _as_bool(
        train_cfg.get(
            "use_decoder_intensity_augmentations",
            train_cfg.get("use_decoder_rotations", False),
        ),
        False,
    )
    reader_writer = _load_voxtell_io()
    val_root = Path(output_dir) / "validation" / f"iter_{int(iteration):06d}"
    pred_root = val_root / "predictions"
    val_root.mkdir(parents=True, exist_ok=True)

    old_training = predictor.network.training
    predictor.network.eval()
    embeddings = _embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    baseline_by_case = {row["case"]: row for row in baseline_rows} if baseline_rows is not None else {}
    metric_rows = []
    decoder_metric_rows = []
    try:
        for image_index, (image_path, label_path) in enumerate(cases, start=1):
            print(f"[val iter {int(iteration)}] [{image_index}/{len(cases)}] {sequence}/{image_path.name}")
            image, image_props = reader_writer.read_images([str(image_path)])
            label, _ = reader_writer.read_seg(str(label_path))
            prediction = _predict_single_image_with_embeddings(
                predictor,
                image,
                embeddings,
                predict_threshold,
            )[0].astype(np.uint8)
            label_map_prediction = (prediction > 0).astype(np.uint8) * np.uint8(liver_label)
            gt_liver = np.squeeze(label == liver_label)
            metrics = _binary_segmentation_metrics(prediction > 0, gt_liver)
            dice = metrics["dice"]
            iou = metrics["iou"]

            baseline = baseline_by_case.get(image_path.name)
            baseline_dice = float(baseline["dice"]) if baseline is not None else dice
            baseline_iou = float(baseline["iou"]) if baseline is not None else iou
            dice_delta = dice - baseline_dice
            iou_delta = iou - baseline_iou

            if save_decoder_metrics:
                preprocessed_image, bbox, _ = _preprocess_image(predictor, image, crop_nonzero)
                cropped_label = _crop_label_to_bbox(label, bbox)
                decoder_gt_liver = np.squeeze(cropped_label == liver_label)
                decoder_probabilities = _sliding_window_decoder_probabilities(
                    predictor,
                    preprocessed_image,
                    embeddings,
                    use_intensity_augmentations=use_decoder_intensity_augmentations,
                    return_decoder_inputs=False,
                )
                if decoder_probabilities.shape[1:] != decoder_gt_liver.shape:
                    raise ValueError(
                        f"Decoder metric shape mismatch for {image_path.name}: "
                        f"prediction={decoder_probabilities.shape[1:]}, gt={decoder_gt_liver.shape}"
                    )
                decoder_metric_rows.extend(
                    _decoder_liver_metric_rows(
                        decoder_probabilities,
                        decoder_gt_liver,
                        predict_threshold,
                        image_path.name,
                        sequence,
                        iteration,
                    )
                )

            pred_path = pred_root / sequence / image_path.name
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            reader_writer.write_seg(label_map_prediction, str(pred_path), image_props)
            row = {
                "sequence": sequence,
                "case": image_path.name,
                "label": liver_label,
                "prompt": prompt,
            }
            row.update(metrics)
            row.update(
                {
                    "baseline_dice": baseline_dice,
                    "baseline_iou": baseline_iou,
                    "baseline_miou": baseline_iou,
                    "dice_delta": dice_delta,
                    "iou_delta": iou_delta,
                    "miou_delta": iou_delta,
                    "prediction": str(pred_path),
                }
            )
            metric_rows.append(row)
    finally:
        predictor.network.train(old_training)
        if predictor.device.type == "cuda":
            torch.cuda.empty_cache()

    if not metric_rows:
        return None, None, []
    mean_dice, mean_iou = _write_metric_tables(metric_rows, val_root, prompt, liver_label)
    if save_decoder_metrics:
        _write_decoder_metric_tables(decoder_metric_rows, val_root)
    return mean_dice, mean_iou, metric_rows


def debug_first_case(config, predictor, cases, result_dir, embeddings=None, case_index=0):
    train_cfg = config["train"]
    prompt = train_cfg.get("prompt", "liver")
    liver_label = int(train_cfg.get("liver_label", 5))
    patch_size = tuple(int(x) for x in train_cfg.get("train_patch_size", [96, 96, 96]))
    foreground_crop_prob = float(train_cfg.get("debug_foreground_crop_prob", 1.0))
    predict_threshold = float(train_cfg.get("predict_threshold", 0.5))
    background_threshold = float(train_cfg.get("background_threshold", train_cfg.get("background_conf_threshold", 0.1)))
    pseudo_threshold = float(train_cfg.get("pseudo_threshold", 0.5))
    uncertainty_threshold = float(train_cfg.get("uncertainty_threshold", 0.05))
    debug_use_full_image = _as_bool(train_cfg.get("debug_use_full_image", train_cfg.get("use_full_image", True)), True)
    use_decoder_intensity_augmentations = _as_bool(
        train_cfg.get(
            "use_decoder_intensity_augmentations",
            train_cfg.get("use_decoder_rotations", False),
        ),
        False,
    )
    full_image_divisibility = int(train_cfg.get("full_image_divisibility", 32))
    crop_nonzero = _as_bool(train_cfg.get("crop_to_nonzero", True), True)

    reader_writer = _load_voxtell_io()
    image_path, label_path = cases[case_index]
    out_dir = Path(result_dir) / "debug_first_case" / image_path.name.replace(".nii.gz", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_image = sitk.ReadImage(str(image_path))

    image, _ = reader_writer.read_images([str(image_path)])
    label, _ = reader_writer.read_seg(str(label_path))
    data, bbox, original_shape = _preprocess_image(predictor, image, crop_nonzero)
    cropped_label = _crop_label_to_bbox(label, bbox)
    gt_mask = (cropped_label == liver_label).astype(np.uint8)
    if debug_use_full_image:
        crop_image, slicer_revert_padding = _pad_full_image_for_network(
            data.numpy(),
            patch_size,
            full_image_divisibility,
        )
        crop_gt_mask = np.pad(
            gt_mask,
            [(pad.start, crop_image.shape[axis + 1] - pad.stop) for axis, pad in enumerate(slicer_revert_padding[1:])],
            mode="constant",
        )
    else:
        dummy = np.zeros(data.shape[1:], dtype=np.float32)
        crop_image, crop_gt_mask, _ = _guided_crop(
            data.numpy(),
            gt_mask.astype(np.float32),
            dummy,
            patch_size,
            gt_mask,
            foreground_crop_prob,
        )

    embeddings = _embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    if debug_use_full_image:
        probabilities_np, decoder_input_images = _sliding_window_decoder_probabilities(
            predictor,
            data,
            embeddings,
            use_decoder_intensity_augmentations,
            return_decoder_inputs=True,
        )
        probabilities = list(probabilities_np)
    else:
        image_tensor = torch.from_numpy(crop_image.astype(np.float32, copy=False))[None].to(predictor.device)
        decoder_input_images = _decoder_input_images(
            crop_image[0],
            len(predictor.network.decoder_heads),
            use_decoder_intensity_augmentations,
        )
        was_training = predictor.network.training
        predictor.network.eval()
        with torch.no_grad():
            logits_all = predictor.network.forward_all(
                image_tensor,
                embeddings,
                use_intensity_augmentations=use_decoder_intensity_augmentations,
            )
            probabilities = [
                torch.sigmoid(
                    torch.nan_to_num(logits[:, 0:1].float(), nan=0.0, posinf=20.0, neginf=-20.0)).cpu().numpy()[0, 0]
                for logits in logits_all
            ]
        predictor.network.train(was_training)

    probabilities_np = np.stack(probabilities, axis=0)
    mean_probability = probabilities_np.mean(axis=0)
    uncertainty = probabilities_np.std(axis=0)
    reliable = uncertainty <= uncertainty_threshold
    pseudo_np = (mean_probability >= pseudo_threshold).astype(np.uint8)
    foreground_confidence_np = ((mean_probability >= pseudo_threshold) & reliable).astype(np.uint8)
    background_confidence_np = ((mean_probability <= background_threshold) & reliable).astype(np.uint8)
    metric_gt_mask = gt_mask if debug_use_full_image else crop_gt_mask.astype(np.uint8)
    if metric_gt_mask.shape != mean_probability.shape:
        raise ValueError(
            f"Debug metric shape mismatch for {image_path.name}: "
            f"prediction={mean_probability.shape}, gt={metric_gt_mask.shape}"
        )

    _write_debug_nii(data.numpy()[0], out_dir / "preprocessed_image_bbox_space.nii.gz", reference_image)
    _write_debug_nii(gt_mask, out_dir / "preprocessed_gt_liver_bbox_space.nii.gz", reference_image, dtype=np.uint8)
    _write_debug_nii(crop_image[0], out_dir / "train_crop_image.nii.gz", reference_image)
    _write_debug_nii(crop_gt_mask.astype(np.uint8), out_dir / "train_crop_gt_liver.nii.gz", reference_image,
                     dtype=np.uint8)
    decoder_metric_rows = []
    for decoder_idx, probability in enumerate(probabilities):
        aligned_decoder_input = decoder_input_images[decoder_idx]
        decoder_prediction = (probability > predict_threshold).astype(np.uint8)
        dice, iou = _binary_dice_iou(decoder_prediction > 0, metric_gt_mask > 0)
        decoder_metric_rows.append(
            {
                "decoder": decoder_idx,
                "dice": dice,
                "iou": iou,
                "miou": iou,
                "pred_liver_voxels": int(decoder_prediction.sum(dtype=np.int64)),
                "gt_liver_voxels": int(metric_gt_mask.sum(dtype=np.int64)),
            }
        )
        _write_debug_nii(decoder_input_images[decoder_idx],
                         out_dir / f"decoder_{decoder_idx}_input_image_network_space.nii.gz")
        _write_debug_nii(aligned_decoder_input, out_dir / f"decoder_{decoder_idx}_input_image.nii.gz", reference_image)
        _write_debug_nii(aligned_decoder_input, out_dir / f"decoder_{decoder_idx}_input_image_aligned_to_output.nii.gz",
                         reference_image)
        _write_debug_nii(probability, out_dir / f"decoder_{decoder_idx}_probability.nii.gz", reference_image)
        _write_debug_nii(decoder_prediction,
                         out_dir / f"decoder_{decoder_idx}_prediction_thr_{predict_threshold:.2f}.nii.gz",
                         reference_image, dtype=np.uint8)
    mean_prediction = (mean_probability > predict_threshold).astype(np.uint8)
    mean_dice, mean_iou = _binary_dice_iou(mean_prediction > 0, metric_gt_mask > 0)
    decoder_metric_rows.append(
        {
            "decoder": "mean",
            "dice": mean_dice,
            "iou": mean_iou,
            "miou": mean_iou,
            "pred_liver_voxels": int(mean_prediction.sum(dtype=np.int64)),
            "gt_liver_voxels": int(metric_gt_mask.sum(dtype=np.int64)),
        }
    )
    with (out_dir / "decoder_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["decoder", "dice", "iou", "miou", "pred_liver_voxels", "gt_liver_voxels"],
        )
        writer.writeheader()
        writer.writerows(decoder_metric_rows)
    _write_debug_nii(mean_probability, out_dir / "mean_probability.nii.gz", reference_image)
    _write_debug_nii(uncertainty, out_dir / "uncertainty_std.nii.gz", reference_image)
    _write_debug_nii(mean_prediction, out_dir / f"mean_prediction_thr_{predict_threshold:.2f}.nii.gz", reference_image,
                     dtype=np.uint8)
    threshold_sweep = {}
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        mean_mask = (mean_probability > threshold).astype(np.uint8)
        decoder_votes = (probabilities_np > threshold).sum(axis=0).astype(np.uint8)
        _write_debug_nii(mean_mask, out_dir / f"mean_prediction_thr_{threshold:.2f}.nii.gz", reference_image,
                         dtype=np.uint8)
        _write_debug_nii(decoder_votes, out_dir / f"decoder_vote_count_thr_{threshold:.2f}.nii.gz", reference_image,
                         dtype=np.uint8)
        threshold_sweep[f"{threshold:.2f}"] = {
            "mean_predicted_voxels": int(mean_mask.sum(dtype=np.int64)),
            "decoder_votes_ge_1": int((decoder_votes >= 1).sum(dtype=np.int64)),
            "decoder_votes_ge_2": int((decoder_votes >= 2).sum(dtype=np.int64)),
            "decoder_votes_ge_3": int((decoder_votes >= 3).sum(dtype=np.int64)),
            "decoder_votes_eq_4": int((decoder_votes == 4).sum(dtype=np.int64)),
        }
    _write_debug_nii(pseudo_np, out_dir / "pseudo_foreground.nii.gz", reference_image, dtype=np.uint8)
    _write_debug_nii(foreground_confidence_np, out_dir / "foreground_confidence.nii.gz", reference_image,
                     dtype=np.uint8)
    _write_debug_nii(background_confidence_np, out_dir / "background_confidence.nii.gz", reference_image,
                     dtype=np.uint8)

    bbox_json = [[int(start), int(end)] for start, end in bbox]
    stats = {
        "case": image_path.name,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "bbox": bbox_json,
        "original_shape": list(original_shape),
        "preprocessed_shape": list(data.shape),
        "patch_size": list(patch_size),
        "debug_use_full_image": debug_use_full_image,
        "use_decoder_intensity_augmentations": use_decoder_intensity_augmentations,
        "full_image_divisibility": full_image_divisibility,
        "crop_to_nonzero": crop_nonzero,
        "crop_image_shape": list(crop_image.shape),
        "gt_liver_voxels_in_bbox": int(gt_mask.sum(dtype=np.int64)),
        "gt_liver_voxels_in_crop": int(crop_gt_mask.sum(dtype=np.int64)),
        "predict_threshold": predict_threshold,
        "background_threshold": background_threshold,
        "pseudo_threshold": pseudo_threshold,
        "uncertainty_threshold": uncertainty_threshold,
        "pseudo_foreground_voxels": int(pseudo_np.sum(dtype=np.int64)),
        "foreground_confidence_voxels": int(foreground_confidence_np.sum(dtype=np.int64)),
        "background_confidence_voxels": int(background_confidence_np.sum(dtype=np.int64)),
        "mean_probability_min": float(mean_probability.min()),
        "mean_probability_mean": float(mean_probability.mean()),
        "mean_probability_max": float(mean_probability.max()),
        "uncertainty_mean": float(uncertainty.mean()),
        "uncertainty_max": float(uncertainty.max()),
        "decoder_probability_stats": [
            {
                "decoder": idx,
                "min": float(prob.min()),
                "mean": float(prob.mean()),
                "max": float(prob.max()),
                "predicted_voxels": int((prob > predict_threshold).sum(dtype=np.int64)),
            }
            for idx, prob in enumerate(probabilities)
        ],
        "decoder_metrics": decoder_metric_rows,
        "mean_prediction_dice": mean_dice,
        "mean_prediction_iou": mean_iou,
        "mean_prediction_miou": mean_iou,
        "mean_predicted_voxels": int(mean_prediction.sum(dtype=np.int64)),
        "threshold_sweep": threshold_sweep,
    }
    with (out_dir / "stats.json").open("w") as handle:
        json.dump(stats, handle, indent=2)
    print(f"Saved debug first-case outputs to {out_dir}")


def _load_adapted_checkpoint(predictor, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Adapted checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("network_weights", checkpoint)
    predictor.network.load_state_dict(state_dict, strict=True)
    predictor.network.eval()
    print(f"Loaded adapted VoxTell checkpoint from {checkpoint_path}")


def run_voxtell_upl_sfda(config, test_only=False, checkpoint_path=None, debug_first=False, debug_case_index=0):
    train_cfg = config["train"]
    data_root = Path(train_cfg.get("data_root", "/data/zy/CT_MRI_DATA_3D"))
    sequence = train_cfg.get("sequence", "P0")
    prompt = train_cfg.get("prompt", "liver")
    exp_name = train_cfg.get("exp_name", "VoxTell_UPL_SFDA_3D")
    split_json = train_cfg.get(
        "split_json",
        "/data/zy/ProtoContra_VoxTell_SFDA/worst_zeroshot_split_p0/worst_zeroshot_split.json",
    )

    cases = _case_paths(data_root, sequence)
    train_cases, test_cases = _split_case_paths(cases, split_json)
    print(
        f"Loaded split from {split_json}: "
        f"train={len(train_cases)}, test={len(test_cases)}, total_available={len(cases)}"
    )
    result_dir = Path("results_TMI_v1") / f"{exp_name}_{sequence}_{prompt}"
    adapted_model_dir = Path("save_model_feta3d_v1") / f"{exp_name}_{sequence}_{prompt}"
    sampling_mask_dir = result_dir / "gt_foreground_sampling_masks"
    train_cfg["sampling_mask_dir"] = str(sampling_mask_dir)

    predictor = _make_predictor(config)
    embeddings = getattr(predictor, "_upl_prompt_embeddings", None)
    embeddings = _embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    if debug_first and checkpoint_path is not None:
        _load_adapted_checkpoint(predictor, checkpoint_path)
    if debug_first:
        debug_first_case(config, predictor, train_cases, result_dir, embeddings, case_index=debug_case_index)
        return
    if test_only:
        checkpoint_path = checkpoint_path or adapted_model_dir / "checkpoint_final.pth"
        _load_adapted_checkpoint(predictor, checkpoint_path)
    else:
        prepare_sampling_masks(config, predictor, train_cases, sampling_mask_dir)
        adapt_voxtell(config, predictor, train_cases, test_cases, adapted_model_dir, result_dir, embeddings)
    if predictor.device.type == "cuda":
        torch.cuda.empty_cache()
    run_final_test = _as_bool(train_cfg.get("run_final_test", True), True)
    if not run_final_test:
        print("Skipping final test_voxtell because run_final_test=False")
        return
    test_voxtell(config, predictor, test_cases, result_dir, embeddings)


def main():
    parser = argparse.ArgumentParser(description="Adapt VoxTell with UPL-SFDA-style uncertainty pseudo labels.")
    parser.add_argument("--config", type=str, default="./config/train3d.cfg", help="Path to the configuration file")
    parser.add_argument("--test-only", action="store_true", help="Skip adaptation and only test an adapted checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="Adapted checkpoint path for --test-only")
    parser.add_argument("--debug-first-case", action="store_true",
                        help="Save transformed image and decoder outputs for one case")
    parser.add_argument("--debug-case-index", type=int, default=0, help="Case index for --debug-first-case")
    args = parser.parse_args()
    config = parse_config(args.config)

    train_cfg = config["train"]
    exp_name = train_cfg.get("exp_name", "VoxTell_UPL_SFDA_3D")
    sequence = train_cfg.get("sequence", "P0")
    prompt = train_cfg.get("prompt", "liver")
    result_dir = Path("results_TMI_v1") / f"{exp_name}_{sequence}_{prompt}"
    result_dir.mkdir(parents=True, exist_ok=True)

    log_path = result_dir / "run.log"
    file_handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(message)s"))

    class DualOutput:
        def __init__(self, terminal, file_handler):
            self.terminal = terminal
            self.file_handler = file_handler

        def write(self, message):
            self.terminal.write(message)
            self.terminal.flush()
            if message.strip():
                self.file_handler.emit(logging.LogRecord(
                    name="root", level=logging.INFO, pathname="", lineno=0,
                    msg=message.strip(), args=None, exc_info=None
                ))

        def flush(self):
            self.terminal.flush()

    sys.stdout = DualOutput(sys.stdout, file_handler)
    sys.stderr = DualOutput(sys.stderr, file_handler)

    print(f"Log file: {log_path}")

    try:
        run_voxtell_upl_sfda(
            config,
            test_only=args.test_only,
            checkpoint_path=args.checkpoint,
            debug_first=args.debug_first_case,
            debug_case_index=args.debug_case_index,
        )
    finally:
        file_handler.close()


if __name__ == "__main__":
    set_random()
    main()

'''
pip install -U "transformers>=4.51.0,<5" "tokenizers>=0.21.0" "huggingface-hub>=0.30.0,<1.0.0" "safetensors" "accelerate" && pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 positional_encodings nnunetv2
'''
