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
            "On this machine the existing path is /mnt/afs2/zy/VoxTell_from_disk."
        )
    voxtell_root_str = str(voxtell_root)
    if voxtell_root_str not in sys.path:
        sys.path.insert(0, voxtell_root_str)


def _load_voxtell_io():
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient

    return NibabelIOWithReorient()


class LoRALinear(nn.Module):
    # Keep this consistent with /mnt/afs2/zy/SRPL-SFDA-main/voxtell_sfda/modeling.py.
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


def _connected_component_stats(mask):
    mask = np.asarray(mask).astype(bool, copy=False)
    if not np.any(mask):
        return 0, 0.0
    try:
        from scipy import ndimage

        structure = np.ones((3, 3, 3), dtype=np.uint8)
        labeled, num_components = ndimage.label(mask, structure=structure)
        counts = np.bincount(labeled.reshape(-1))
        largest = int(counts[1:].max()) if counts.size > 1 else 0
    except Exception:
        # Fallback keeps the metric available if scipy is unavailable.
        num_components = 1
        largest = int(mask.sum(dtype=np.int64))
    pred_voxels = int(mask.sum(dtype=np.int64))
    largest_ratio = float(largest / pred_voxels) if pred_voxels > 0 else 0.0
    return int(num_components), largest_ratio


def _segmentation_metric_dict(pred, gt):
    pred = np.asarray(pred).astype(bool, copy=False)
    gt = np.asarray(gt).astype(bool, copy=False)
    dice, iou = _binary_dice_iou(pred, gt)
    tp = int(np.logical_and(pred, gt).sum(dtype=np.int64))
    fp = int(np.logical_and(pred, ~gt).sum(dtype=np.int64))
    fn = int(np.logical_and(~pred, gt).sum(dtype=np.int64))
    pred_voxels = int(pred.sum(dtype=np.int64))
    gt_voxels = int(gt.sum(dtype=np.int64))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    pred_gt_ratio = float(pred_voxels / gt_voxels) if gt_voxels > 0 else float("nan")
    components, largest_ratio = _connected_component_stats(pred)
    return {
        "dice": dice,
        "iou": iou,
        "miou": iou,
        "precision": precision,
        "recall": recall,
        "fp_volume": fp,
        "fn_volume": fn,
        "pred_gt_volume_ratio": pred_gt_ratio,
        "connected_components": components,
        "largest_component_ratio": largest_ratio,
        "pred_liver_voxels": pred_voxels,
        "gt_liver_voxels": gt_voxels,
    }


def _binary_auroc(labels, scores):
    labels = np.asarray(labels).astype(bool, copy=False).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    valid = np.isfinite(scores)
    labels = labels[valid]
    scores = scores[valid]
    num_pos = int(labels.sum(dtype=np.int64))
    num_neg = int(labels.size - num_pos)
    if num_pos == 0 or num_neg == 0:
        return float("nan"), num_pos, num_neg

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    pos_rank_sum = float(ranks[labels].sum())
    auc = (pos_rank_sum - num_pos * (num_pos + 1) / 2.0) / (num_pos * num_neg)
    return float(auc), num_pos, num_neg


def _safe_zscore(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(values)) if values.size else 0.0
    std = float(np.std(values)) if values.size else 0.0
    if not np.isfinite(std) or std < 1e-8:
        return np.zeros_like(values, dtype=np.float64)
    return (values - mean) / std


def _logit_np(probability, eps=1e-6):
    probability = np.clip(np.asarray(probability, dtype=np.float64), eps, 1.0 - eps)
    return np.log(probability / (1.0 - probability))


def _case_reliability(probability, variance, lambda_value, eps=1e-8):
    prob_score = _safe_zscore(_logit_np(probability))
    var_score = _safe_zscore(np.log(np.asarray(variance, dtype=np.float64) + eps))
    return prob_score - float(lambda_value) * var_score


def _tp_retention_fp_deletion(labels, scores, retention):
    labels = np.asarray(labels).astype(bool, copy=False)
    scores = np.asarray(scores, dtype=np.float64)
    tp_scores = scores[labels]
    fp_scores = scores[~labels]
    if tp_scores.size == 0 or fp_scores.size == 0:
        return float("nan"), float("nan"), float("nan")
    threshold = float(np.percentile(tp_scores, (1.0 - retention) * 100.0))
    tp_keep = float(np.mean(tp_scores >= threshold))
    fp_delete = float(np.mean(fp_scores < threshold))
    return threshold, tp_keep, fp_delete


def _foreground_boundary_shell_np(prediction, width):
    prediction = np.asarray(prediction).astype(bool, copy=False)
    width = int(width)
    if width <= 0 or not np.any(prediction):
        return np.zeros_like(prediction, dtype=bool)
    try:
        from scipy import ndimage

        eroded = ndimage.binary_erosion(
            prediction,
            structure=np.ones((3, 3, 3), dtype=bool),
            iterations=width,
            border_value=0,
        )
        return np.logical_and(prediction, ~eroded)
    except Exception:
        tensor = torch.from_numpy(prediction.astype(np.float32))[None, None]
        shell = _foreground_boundary_shell_torch(tensor, width)[0, 0]
        return shell.cpu().numpy().astype(bool)


def _foreground_boundary_shell_torch(foreground_mask, width):
    foreground_mask = foreground_mask.float()
    width = int(width)
    if width <= 0:
        return torch.zeros_like(foreground_mask)
    eroded = foreground_mask
    for _ in range(width):
        eroded = -F.max_pool3d(-eroded, kernel_size=3, stride=1, padding=1)
    return torch.clamp(foreground_mask - eroded, 0.0, 1.0)


def _write_v4_reliability_reports(per_case_signal_data, result_dir, lambda_values, shell_widths):
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    lambda_rows = []
    per_case_rows = []
    shell_rows = []
    for lambda_value in lambda_values:
        all_labels = []
        all_scores = []
        case_aucs = []
        for case_data in per_case_signal_data:
            labels = case_data["labels"]
            reliability = _case_reliability(case_data["mean_probability"], case_data["prediction_variance"], lambda_value)
            auc, num_tp, num_fp = _binary_auroc(labels, reliability)
            if np.isfinite(auc):
                case_aucs.append(auc)
            all_labels.append(labels)
            all_scores.append(reliability)
            retention_metrics = {}
            for retention in (0.99, 0.97, 0.95):
                threshold, tp_keep, fp_delete = _tp_retention_fp_deletion(labels, reliability, retention)
                suffix = int(retention * 100)
                retention_metrics[f"threshold_tp_keep_{suffix}"] = threshold
                retention_metrics[f"actual_tp_keep_{suffix}"] = tp_keep
                retention_metrics[f"fp_delete_at_tp_keep_{suffix}"] = fp_delete
            per_case_rows.append(
                {
                    "case": case_data["case"],
                    "lambda": lambda_value,
                    "auc_tp_higher": auc,
                    "tp_voxels": num_tp,
                    "fp_voxels": num_fp,
                    "direction_consistent": bool(np.nanmean(reliability[labels.astype(bool)]) > np.nanmean(reliability[~labels.astype(bool)]))
                    if num_tp > 0 and num_fp > 0 else "",
                    **retention_metrics,
                }
            )
        labels_all = np.concatenate(all_labels, axis=0) if all_labels else np.asarray([], dtype=np.uint8)
        scores_all = np.concatenate(all_scores, axis=0) if all_scores else np.asarray([], dtype=np.float64)
        global_auc, global_tp, global_fp = _binary_auroc(labels_all, scores_all)
        global_retention = {}
        for retention in (0.99, 0.97, 0.95):
            threshold, tp_keep, fp_delete = _tp_retention_fp_deletion(labels_all, scores_all, retention)
            suffix = int(retention * 100)
            global_retention[f"threshold_tp_keep_{suffix}"] = threshold
            global_retention[f"actual_tp_keep_{suffix}"] = tp_keep
            global_retention[f"fp_delete_at_tp_keep_{suffix}"] = fp_delete
        lambda_rows.append(
            {
                "lambda": lambda_value,
                "global_auc_tp_higher": global_auc,
                "per_case_auc_mean": float(np.mean(case_aucs)) if case_aucs else float("nan"),
                "per_case_auc_std": float(np.std(case_aucs)) if case_aucs else float("nan"),
                "worst_case_auc": float(np.min(case_aucs)) if case_aucs else float("nan"),
                "tp_voxels": global_tp,
                "fp_voxels": global_fp,
                **global_retention,
            }
        )

    for case_data in per_case_signal_data:
        prediction = case_data["prediction"]
        labels_map = case_data["labels_map"]
        pred_count = int(prediction.sum(dtype=np.int64))
        fp_map = np.logical_and(prediction, ~labels_map)
        tp_map = np.logical_and(prediction, labels_map)
        for width in shell_widths:
            shell = _foreground_boundary_shell_np(prediction, width)
            shell_count = int(shell.sum(dtype=np.int64))
            total_fp = int(fp_map.sum(dtype=np.int64))
            total_tp = int(tp_map.sum(dtype=np.int64))
            shell_rows.append(
                {
                    "case": case_data["case"],
                    "shell_width": int(width),
                    "shell_voxels": shell_count,
                    "pred_voxels": pred_count,
                    "shell_pred_fraction": float(shell_count / pred_count) if pred_count > 0 else float("nan"),
                    "shell_fp_voxels": int(np.logical_and(shell, fp_map).sum(dtype=np.int64)),
                    "total_fp_voxels": total_fp,
                    "shell_fp_coverage": float(np.logical_and(shell, fp_map).sum(dtype=np.int64) / total_fp) if total_fp > 0 else float("nan"),
                    "shell_tp_voxels": int(np.logical_and(shell, tp_map).sum(dtype=np.int64)),
                    "total_tp_voxels": total_tp,
                    "shell_tp_fraction": float(np.logical_and(shell, tp_map).sum(dtype=np.int64) / total_tp) if total_tp > 0 else float("nan"),
                }
            )

    for filename, rows in (
        ("v4_reliability_lambda_summary.csv", lambda_rows),
        ("v4_reliability_per_case.csv", per_case_rows),
        ("v4_shell_stats.csv", shell_rows),
    ):
        if not rows:
            continue
        path = result_dir / filename
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved v4 report: {path}")


def _checkpoint_payload(predictor, train_cfg, epoch=None, val_dice=None):
    payload = {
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
    }
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if val_dice is not None:
        payload["val_dice"] = float(val_dice)
    return payload


def _copy_voxtell_plans(config, adapted_model_dir):
    source_model_dir = Path(config["train"].get("voxtell_model_dir", "/mnt/afs2/zy/VoxTell_from_disk/model"))
    plans_src = source_model_dir / "plans.json"
    if plans_src.exists():
        shutil.copy2(plans_src, Path(adapted_model_dir) / "plans.json")


def _save_adapted_checkpoint(config, predictor, adapted_model_dir, checkpoint_path, epoch=None, val_dice=None):
    adapted_model_dir = Path(adapted_model_dir)
    adapted_model_dir.mkdir(parents=True, exist_ok=True)
    _copy_voxtell_plans(config, adapted_model_dir)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_checkpoint_payload(predictor, config["train"], epoch=epoch, val_dice=val_dice), checkpoint_path)
    return checkpoint_path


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
    mean_dice_delta = float(
        np.mean([float(row["dice_delta"]) for row in metric_rows if np.isfinite(float(row["dice_delta"]))]))
    mean_iou_delta = float(
        np.mean([float(row["iou_delta"]) for row in metric_rows if np.isfinite(float(row["iou_delta"]))]))
    summary_metric_names = [
        "precision",
        "recall",
        "fp_volume",
        "fn_volume",
        "pred_gt_volume_ratio",
        "connected_components",
        "largest_component_ratio",
    ]
    summary_metrics = {}
    for name in summary_metric_names:
        values = [float(row[name]) for row in metric_rows if name in row and np.isfinite(float(row[name]))]
        summary_metrics[f"mean_{name}"] = float(np.mean(values)) if values else float("nan")
    summary_rows = [
        {
            "label": label_value,
            "prompt": prompt,
            "mean_dice": mean_dice,
            "mean_iou": mean_iou,
            "mean_miou": mean_iou,
            "mean_dice_delta": mean_dice_delta,
            "mean_iou_delta": mean_iou_delta,
            "num_cases": len(metric_rows),
            **summary_metrics,
        },
        {
            "label": "mean",
            "prompt": "overall",
            "mean_dice": mean_dice,
            "mean_iou": mean_iou,
            "mean_miou": mean_iou,
            "mean_dice_delta": mean_dice_delta,
            "mean_iou_delta": mean_iou_delta,
            "num_cases": "",
            **summary_metrics,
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
                "mean_dice_delta",
                "mean_iou_delta",
                "num_cases",
                *summary_metrics.keys(),
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved per-case metrics: {metrics_path}")
    print(f"Saved summary metrics: {summary_path}")
    print(f"Validation mean Dice={mean_dice:.6f}, mean mIoU={mean_iou:.6f}")
    return mean_dice, mean_iou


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
    voxtell_root = Path(train_cfg.get("voxtell_root", "/mnt/afs2/zy/VoxTell_from_disk"))
    voxtell_model_dir = Path(train_cfg.get("voxtell_model_dir", voxtell_root / "model"))
    gpus = _gpu_list(train_cfg.get("gpu", 0))
    decoder_device_policy = train_cfg.get("decoder_device_policy", "secondary")
    devices, decoder_device_policy = _resolve_cuda_devices(gpus, decoder_device_policy)

    _add_voxtell_to_path(voxtell_root)
    from voxtell.inference.predictor import VoxTellPredictor

    device = devices[0]
    predictor = VoxTellPredictor(model_dir=str(voxtell_model_dir), device=device)
    num_decoders = int(train_cfg.get("num_decoders", 4))
    mask_embedding_dropout = float(train_cfg.get("mask_embedding_dropout", 0.1))
    logit_dropout = float(train_cfg.get("logit_dropout", 0.05))
    predictor.network = UPLVoxTellModel(
        predictor.network,
        num_decoders=num_decoders,
        mask_embedding_dropout=mask_embedding_dropout,
        logit_dropout=logit_dropout,
        devices=devices,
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
        if self.decoder_device_policy == "secondary":
            return self.devices[1] if len(self.devices) > 1 else self.primary_device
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


@torch.no_grad()
def _sliding_window_visual_prototype_gap(predictor, input_image, prediction_mask, encoder_layer=None):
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
    padded_prediction = np.zeros(data.shape[1:], dtype=np.float32)
    padded_prediction[slicer_revert_padding[1:]] = prediction_mask.astype(np.float32, copy=False)
    padded_background = np.zeros(data.shape[1:], dtype=np.float32)
    padded_background[slicer_revert_padding[1:]] = 1.0 - prediction_mask.astype(np.float32, copy=False)

    slicers = predictor._internal_get_sliding_window_slicers(data.shape[1:])
    gaussian = compute_gaussian(
        tuple(predictor.patch_size),
        sigma_scale=1.0 / 8,
        value_scaling_factor=10,
        device=torch.device("cpu"),
    ).float()

    base_model = predictor.network.base_model if hasattr(predictor.network, "base_model") else predictor.network
    if encoder_layer is None:
        encoder_layer = getattr(base_model, "selected_decoder_layer", -1)
    encoder_layer = int(encoder_layer)

    was_training = predictor.network.training
    predictor.network.eval()
    fg_sum = None
    bg_sum = None
    fg_weight_total = 0.0
    bg_weight_total = 0.0

    for tile_slice in slicers:
        patch = torch.clone(data[tile_slice][None], memory_format=torch.contiguous_format).to(predictor.device)
        feature = base_model.encoder(patch)[encoder_layer].float()
        feature = F.normalize(feature[0], dim=0, eps=1e-6)
        feature_shape = feature.shape[1:]
        fg_mask = torch.from_numpy(padded_prediction[tile_slice[1:]][None, None]).to(
            device=feature.device,
            dtype=feature.dtype,
        )
        bg_mask = torch.from_numpy(padded_background[tile_slice[1:]][None, None]).to(
            device=feature.device,
            dtype=feature.dtype,
        )
        tile_weight = gaussian[None, None].to(device=feature.device, dtype=feature.dtype)
        fg_weight = F.interpolate(fg_mask * tile_weight, size=feature_shape, mode="trilinear", align_corners=False)[0, 0]
        bg_weight = F.interpolate(bg_mask * tile_weight, size=feature_shape, mode="trilinear", align_corners=False)[0, 0]

        if fg_sum is None:
            fg_sum = torch.zeros(feature.shape[0], device=feature.device, dtype=torch.float64)
            bg_sum = torch.zeros_like(fg_sum)
        fg_sum += (feature.double() * fg_weight.double()).sum(dim=(1, 2, 3))
        bg_sum += (feature.double() * bg_weight.double()).sum(dim=(1, 2, 3))
        fg_weight_total += float(fg_weight.sum().item())
        bg_weight_total += float(bg_weight.sum().item())
        del patch, feature, fg_mask, bg_mask, tile_weight, fg_weight, bg_weight

    if fg_sum is None or fg_weight_total <= 0.0 or bg_weight_total <= 0.0:
        predictor.network.train(was_training)
        return np.full(prediction_mask.shape, np.nan, dtype=np.float32)

    fg_proto = F.normalize((fg_sum / max(fg_weight_total, 1e-6)).float(), dim=0, eps=1e-6)
    bg_proto = F.normalize((bg_sum / max(bg_weight_total, 1e-6)).float(), dim=0, eps=1e-6)

    score_sum = torch.zeros(data.shape[1:], dtype=torch.float32, device="cpu")
    weight_sum = torch.zeros(data.shape[1:], dtype=torch.float32, device="cpu")
    for tile_slice in slicers:
        patch = torch.clone(data[tile_slice][None], memory_format=torch.contiguous_format).to(predictor.device)
        feature = base_model.encoder(patch)[encoder_layer].float()
        feature = F.normalize(feature[0], dim=0, eps=1e-6)
        fg_similarity = torch.sum(feature * fg_proto[:, None, None, None], dim=0)
        bg_similarity = torch.sum(feature * bg_proto[:, None, None, None], dim=0)
        prototype_gap = fg_similarity - bg_similarity
        prototype_gap = F.interpolate(
            prototype_gap[None, None],
            size=tuple(predictor.patch_size),
            mode="trilinear",
            align_corners=False,
        )[0, 0].cpu()
        score_sum[tile_slice[1:]] += prototype_gap * gaussian
        weight_sum[tile_slice[1:]] += gaussian
        del patch, feature, fg_similarity, bg_similarity, prototype_gap

    predictor.network.train(was_training)
    score = score_sum / torch.clamp(weight_sum, min=1e-6)
    score = score[slicer_revert_padding[1:]].numpy()
    if predictor.device.type == "cuda":
        torch.cuda.empty_cache()
    return score.astype(np.float32, copy=False)


def _training_tiles(image, patch_size, tile_step_size=0.5):
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

    data, _ = pad_nd_image(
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


def _resolve_cuda_devices(gpus, decoder_device_policy):
    if not torch.cuda.is_available():
        if decoder_device_policy != "primary":
            print(f"CUDA is not available; using CPU and decoder_device_policy=primary instead of {decoder_device_policy}.")
        return [torch.device("cpu")], "primary"

    visible_count = torch.cuda.device_count()
    if visible_count <= 0:
        print("CUDA reports available but no visible devices were found; using CPU.")
        return [torch.device("cpu")], "primary"

    valid_gpus = []
    for gpu in gpus:
        if 0 <= gpu < visible_count:
            if gpu not in valid_gpus:
                valid_gpus.append(gpu)
        else:
            print(f"Requested cuda:{gpu} is not visible; valid CUDA ordinals are 0..{visible_count - 1}.")

    if not valid_gpus:
        print("No requested CUDA ordinals are visible; falling back to cuda:0.")
        valid_gpus = [0]

    if decoder_device_policy == "secondary" and len(valid_gpus) < 2:
        print("decoder_device_policy=secondary requested with fewer than two visible GPUs; using primary.")
        decoder_device_policy = "primary"

    return [torch.device(f"cuda:{gpu}") for gpu in valid_gpus], decoder_device_policy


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


def _entropy_probability_loss(probability):
    probability = torch.nan_to_num(probability.float(), nan=0.5, posinf=1.0, neginf=0.0)
    probability = torch.clamp(probability, 1e-6, 1.0 - 1e-6)
    entropy = -(
            probability * torch.log2(probability)
            + (1.0 - probability) * torch.log2(1.0 - probability)
    )
    return entropy.mean()


def _pseudo_from_first_forward(logits_all, pseudo_threshold, background_threshold, uncertainty_threshold, return_details=False):
    probabilities = torch.stack([torch.sigmoid(logits[:, 0:1].float()) for logits in logits_all], dim=0)
    probabilities = torch.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0)
    mean_probability = probabilities.mean(dim=0)
    uncertainty = probabilities.std(dim=0, unbiased=False)
    reliable = uncertainty <= uncertainty_threshold
    foreground_confidence = ((mean_probability >= pseudo_threshold) & reliable).float().detach()
    background_confidence = ((mean_probability <= background_threshold) & reliable).float().detach()
    pseudo = (mean_probability >= pseudo_threshold).float().detach()
    if return_details:
        return pseudo, foreground_confidence, background_confidence, mean_probability.detach(), uncertainty.detach()
    return pseudo, foreground_confidence, background_confidence


def _boundary_reliability_schedule(epoch, num_epochs):
    progress = float(epoch) / max(float(num_epochs), 1.0)
    if progress < 0.2:
        return 0.0
    if progress < 0.6:
        return (progress - 0.2) / 0.4
    return 1.0


def _apply_v4_boundary_reliability_weight(
        foreground_confidence,
        pseudo,
        mean_probability,
        uncertainty,
        train_cfg,
        epoch,
        num_epochs,
):
    mode = train_cfg.get("pseudo_region_mode", train_cfg.get("v4_pseudo_region_mode", "original"))
    if mode not in {"v4_boundary_reliability", "boundary_reliability"}:
        return foreground_confidence, {}

    width = int(train_cfg.get("boundary_shell_width", train_cfg.get("shell_width", 3)))
    w_min = float(train_cfg.get("boundary_reliability_w_min", train_cfg.get("boundary_soft_w_min", 0.7)))
    lambda_value = float(train_cfg.get("reliability_lambda", 0.0))
    sigmoid_a = float(train_cfg.get("reliability_sigmoid_a", 1.0))
    sigmoid_b = float(train_cfg.get("reliability_sigmoid_b", 0.0))
    eps = float(train_cfg.get("reliability_eps", 1e-8))
    schedule = _boundary_reliability_schedule(epoch, num_epochs)

    pred_fg = (pseudo >= 0.5).float()
    shell = _foreground_boundary_shell_torch(pred_fg, width) * foreground_confidence
    if float(shell.sum().item()) <= 0.0:
        return foreground_confidence, {
            "v4_shell_voxels": 0.0,
            "v4_shell_weight_mean": 1.0,
            "v4_schedule": schedule,
        }

    fg_mask = pred_fg > 0.5
    prob_logit = torch.logit(torch.clamp(mean_probability.float(), 1e-6, 1.0 - 1e-6))
    variance_log = torch.log(torch.square(uncertainty.float()) + eps)

    def zscore_tensor(values, mask):
        selected = values[mask]
        if selected.numel() <= 1:
            return torch.zeros_like(values)
        std = torch.std(selected, unbiased=False)
        if float(std.item()) < 1e-8:
            return torch.zeros_like(values)
        return (values - torch.mean(selected)) / std

    prob_score = zscore_tensor(prob_logit, fg_mask)
    var_score = zscore_tensor(variance_log, fg_mask)
    reliability = prob_score - lambda_value * var_score
    normalized = torch.sigmoid(sigmoid_a * reliability + sigmoid_b)
    target_weight = w_min + (1.0 - w_min) * normalized
    effective_weight = 1.0 - schedule * (1.0 - target_weight)
    weighted_confidence = foreground_confidence * (1.0 - shell + shell * effective_weight)
    shell_weights = effective_weight[shell > 0.5]
    return weighted_confidence.detach(), {
        "v4_shell_voxels": float(shell.sum().item()),
        "v4_shell_weight_mean": float(shell_weights.mean().item()) if shell_weights.numel() else 1.0,
        "v4_schedule": schedule,
    }


def adapt_voxtell(config, predictor, train_cases, val_cases, adapted_model_dir, result_dir, embeddings=None):
    train_cfg = config["train"]
    prompt = train_cfg.get("prompt", "liver")
    batch_size = int(train_cfg.get("batch_size", 1))
    num_epochs = int(train_cfg.get("num_epochs", 15))
    lr = float(train_cfg.get("lr", 1e-5))
    entropy_weight = float(train_cfg.get("entropy_weight", 1.0))
    dice_weight = float(train_cfg.get("dice_weight", 1.0))
    background_threshold = float(train_cfg.get("background_threshold", train_cfg.get("background_conf_threshold", 0.1)))
    pseudo_threshold = float(train_cfg.get("pseudo_threshold", 0.5))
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
    optimizer = torch.optim.Adam(optimizer_params, lr=lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    result_dir = Path(result_dir)
    print("Validating zero-shot VoxTell before adaptation")
    best_checkpoint_path = Path(train_cfg.get("best_checkpoint_path", Path(adapted_model_dir) / "checkpoint_best.pth"))
    save_best_checkpoint = _as_bool(train_cfg.get("save_best_checkpoint", True), True)
    best_val_dice = -float("inf")
    best_epoch = None
    mean_dice, _, baseline_rows = validate_and_save_voxtell_masks(
        config,
        predictor,
        val_cases,
        result_dir,
        iteration=0,
        embeddings=embeddings,
        baseline_rows=None,
    )
    if save_best_checkpoint and mean_dice is not None and float(mean_dice) > best_val_dice:
        best_val_dice = float(mean_dice)
        best_epoch = 0
        _save_adapted_checkpoint(
            config,
            predictor,
            adapted_model_dir,
            best_checkpoint_path,
            epoch=best_epoch,
            val_dice=best_val_dice,
        )
        print(f"Saved best validation checkpoint to {best_checkpoint_path} (epoch={best_epoch}, dice={best_val_dice:.6f})")

    predictor.network.train()
    for epoch in range(num_epochs):
        print(f"Adapt VoxTell epoch {epoch + 1}/{num_epochs}")
        for data in loader:
            optimizer.zero_grad(set_to_none=True)
            case_loss = 0.0
            case_dice = 0.0
            case_entropy = 0.0
            case_confident_fg = 0.0
            case_confident_all = 0.0
            case_prob_mean = 0.0
            case_prob_max = 0.0
            case_v4_shell = 0.0
            case_v4_shell_weight = 0.0
            case_v4_schedule = 0.0
            trained_tiles = 0
            skipped_tiles = 0
            image_volume = data["image"][0] if tile_training else data["image"].to(predictor.device).detach()
            tiles = list(_training_tiles(image_volume, patch_size, tile_step_size)) if tile_training else [image_volume]
            tile_loss_scale = 1.0 / max(len(tiles), 1)
            for tile in tiles:
                image = tile.to(predictor.device).detach()
                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        first_logits_all = predictor.network.forward_all(
                            image,
                            embeddings,
                            use_intensity_augmentations=use_decoder_intensity_augmentations,
                        )
                    pseudo, foreground_confidence, background_confidence, pseudo_mean_probability, pseudo_uncertainty = _pseudo_from_first_forward(
                        first_logits_all,
                        pseudo_threshold,
                        background_threshold,
                        uncertainty_threshold,
                        return_details=True,
                    )
                    foreground_confidence, v4_weight_stats = _apply_v4_boundary_reliability_weight(
                        foreground_confidence,
                        pseudo,
                        pseudo_mean_probability,
                        pseudo_uncertainty,
                        train_cfg,
                        epoch,
                        num_epochs,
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
                entropy_loss = _entropy_probability_loss(mean_probability)
                loss = dice_weight * dice_loss + entropy_weight * entropy_loss
                if not torch.isfinite(loss):
                    skipped_tiles += 1
                    continue
                scaler.scale(loss * tile_loss_scale).backward()
                trained_tiles += 1
                confident_all = foreground_confidence + background_confidence
                case_loss += float(loss.item())
                case_dice += float(dice_loss.item())
                case_entropy += float(entropy_loss.item())
                case_confident_fg += float(torch.sum(reliable_foreground).item())
                case_confident_all += float(torch.sum(confident_all).item())
                case_prob_mean += float(mean_probability.mean().item())
                case_prob_max = max(case_prob_max, float(mean_probability.max().item()))
                if v4_weight_stats:
                    case_v4_shell += v4_weight_stats["v4_shell_voxels"]
                    case_v4_shell_weight += v4_weight_stats["v4_shell_weight_mean"]
                    case_v4_schedule = v4_weight_stats["v4_schedule"]
                del logits_all, probabilities, loss, dice_loss, entropy_loss, mean_probability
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
                "loss={:.6f} dice={:.6f} entropy={:.6f} confident_fg={:.0f} confident_all={:.0f} prob_mean={:.4f} prob_max={:.4f} v4_shell={:.0f} v4_shell_w={:.4f} v4_schedule={:.3f} trained_tiles={} skipped_tiles={}".format(
                    case_loss / trained_tiles,
                    case_dice / trained_tiles,
                    case_entropy / trained_tiles,
                    case_confident_fg,
                    case_confident_all,
                    case_prob_mean / trained_tiles,
                    case_prob_max,
                    case_v4_shell,
                    case_v4_shell_weight / trained_tiles if case_v4_shell > 0 else 1.0,
                    case_v4_schedule,
                    trained_tiles,
                    skipped_tiles,
                )
            )
        mean_dice, _, _ = validate_and_save_voxtell_masks(
            config,
            predictor,
            val_cases,
            result_dir,
            iteration=epoch + 1,
            embeddings=embeddings,
            baseline_rows=baseline_rows,
        )
        if save_best_checkpoint and mean_dice is not None and float(mean_dice) > best_val_dice:
            best_val_dice = float(mean_dice)
            best_epoch = epoch + 1
            _save_adapted_checkpoint(
                config,
                predictor,
                adapted_model_dir,
                best_checkpoint_path,
                epoch=best_epoch,
                val_dice=best_val_dice,
            )
            print(
                f"Saved best validation checkpoint to {best_checkpoint_path} "
                f"(epoch={best_epoch}, dice={best_val_dice:.6f})"
            )

    adapted_model_dir = Path(adapted_model_dir)
    adapted_model_dir.mkdir(parents=True, exist_ok=True)
    _copy_voxtell_plans(config, adapted_model_dir)
    checkpoint_path = adapted_model_dir / "checkpoint_final.pth"
    torch.save(_checkpoint_payload(predictor, train_cfg, epoch=num_epochs), checkpoint_path)
    predictor.network.eval()
    print(f"Saved adapted VoxTell checkpoint to {checkpoint_path}")
    if save_best_checkpoint:
        print(f"Best validation checkpoint: {best_checkpoint_path} (epoch={best_epoch}, dice={best_val_dice:.6f})")
    return checkpoint_path


def test_voxtell(config, predictor, cases, result_dir, embeddings=None):
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image

    train_cfg = config["train"]
    prompt = train_cfg.get("prompt", "liver")
    liver_label = int(train_cfg.get("liver_label", 5))
    predict_threshold = float(train_cfg.get("predict_threshold", 0.5))
    crop_nonzero = _as_bool(train_cfg.get("crop_to_nonzero", True), True)
    compute_signal_auroc = _as_bool(train_cfg.get("compute_tp_fp_signal_auroc", True), True)
    prototype_encoder_layer = train_cfg.get("prototype_encoder_layer", None)
    use_decoder_intensity_augmentations = _as_bool(
        train_cfg.get(
            "use_decoder_intensity_augmentations",
            train_cfg.get("use_decoder_rotations", False),
        ),
        False,
    )
    reader_writer = _load_voxtell_io()

    result_dir = Path(result_dir)
    pred_dir = result_dir / "adapted_voxtell_pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = result_dir / "metrics.csv"
    signal_report_path = result_dir / "tp_fp_signal_auroc.txt"

    rows = []
    signal_scores = {
        "upl_mean_probability": [],
        "upl_prediction_variance": [],
    }
    compute_visual_prototype_gap = _as_bool(train_cfg.get("compute_visual_prototype_gap", False), False)
    if compute_visual_prototype_gap:
        signal_scores["visual_prototype_gap"] = []
    signal_labels = []
    per_case_signal_rows = []
    per_case_v4_signal_data = []
    v4_lambda_values = train_cfg.get("v4_reliability_lambdas", [0, 0.25, 0.5, 1.0, 2.0])
    v4_shell_widths = train_cfg.get("v4_shell_widths", [2, 3, 5])
    signal_voxel_dir = result_dir / "v4_foreground_voxel_signals"
    if compute_signal_auroc:
        signal_voxel_dir.mkdir(parents=True, exist_ok=True)
    predictor.network.eval()
    embeddings = _embed_prompt(predictor, prompt) if embeddings is None else embeddings.to(predictor.device)
    for index, (image_path, label_path) in enumerate(cases, start=1):
        print(f"[test {index}/{len(cases)}] {image_path.name}")
        image, image_props = reader_writer.read_images([str(image_path)])
        label, _ = reader_writer.read_seg(str(label_path))
        preprocessed_image, bbox, orig_shape = _preprocess_image(predictor, image, crop_nonzero)
        cropped_label = _crop_label_to_bbox(label, bbox)
        gt_liver = np.squeeze(cropped_label == liver_label)
        decoder_probabilities = _sliding_window_decoder_probabilities(
            predictor,
            preprocessed_image,
            embeddings,
            use_intensity_augmentations=use_decoder_intensity_augmentations,
            return_decoder_inputs=False,
        )
        if decoder_probabilities.shape[1:] != gt_liver.shape:
            raise ValueError(
                f"Test probability shape mismatch for {image_path.name}: "
                f"prediction={decoder_probabilities.shape[1:]}, gt={gt_liver.shape}"
            )
        mean_probability = decoder_probabilities.mean(axis=0)
        prediction_variance = decoder_probabilities.var(axis=0)
        prediction = (mean_probability > predict_threshold).astype(np.uint8)
        full_prediction = np.zeros([1, *orig_shape], dtype=np.uint8)
        full_prediction = insert_crop_into_image(full_prediction, prediction[None], bbox)[0].astype(np.uint8)
        gt_liver = label == liver_label
        metrics = _segmentation_metric_dict(full_prediction > 0, gt_liver)

        pred_path = pred_dir / image_path.name
        reader_writer.write_seg(full_prediction, str(pred_path), image_props)
        rows.append(
            {
                "case": image_path.name,
                **metrics,
                "prediction": str(pred_path),
            }
        )
        if compute_signal_auroc:
            cropped_gt_liver = np.squeeze(cropped_label == liver_label)
            pred_foreground = prediction.astype(bool, copy=False)
            tp_fp_labels = cropped_gt_liver[pred_foreground].astype(np.uint8, copy=False)
            case_signals = {
                "upl_mean_probability": mean_probability[pred_foreground],
                "upl_prediction_variance": prediction_variance[pred_foreground],
            }
            np.savez_compressed(
                signal_voxel_dir / f"{image_path.name}.npz",
                mean_probability=case_signals["upl_mean_probability"].astype(np.float32, copy=False),
                prediction_variance=case_signals["upl_prediction_variance"].astype(np.float32, copy=False),
                gt_label=tp_fp_labels.astype(np.uint8, copy=False),
                case_id=np.asarray(image_path.name),
            )
            per_case_v4_signal_data.append(
                {
                    "case": image_path.name,
                    "mean_probability": case_signals["upl_mean_probability"],
                    "prediction_variance": case_signals["upl_prediction_variance"],
                    "labels": tp_fp_labels,
                    "prediction": pred_foreground.copy(),
                    "labels_map": cropped_gt_liver.astype(bool, copy=False),
                }
            )
            if compute_visual_prototype_gap:
                visual_prototype_gap = _sliding_window_visual_prototype_gap(
                    predictor,
                    preprocessed_image,
                    pred_foreground,
                    encoder_layer=prototype_encoder_layer,
                )
                case_signals["visual_prototype_gap"] = visual_prototype_gap[pred_foreground]
            signal_labels.append(tp_fp_labels)
            for signal_name, scores in case_signals.items():
                signal_scores[signal_name].append(np.asarray(scores, dtype=np.float32))
                auc, num_tp, num_fp = _binary_auroc(tp_fp_labels, scores)
                per_case_signal_rows.append(
                    {
                        "case": image_path.name,
                        "signal": signal_name,
                        "auc_tp_higher": auc,
                        "separability_auc": max(auc, 1.0 - auc) if np.isfinite(auc) else float("nan"),
                        "tp_voxels": num_tp,
                        "fp_voxels": num_fp,
                        "mean_tp_score": float(np.mean(scores[tp_fp_labels.astype(bool)]))
                        if num_tp > 0 else float("nan"),
                        "mean_fp_score": float(np.mean(scores[~tp_fp_labels.astype(bool)]))
                        if num_fp > 0 else float("nan"),
                    }
                )

    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_dice = float(np.mean([row["dice"] for row in rows]))
    mean_iou = float(np.mean([row["iou"] for row in rows]))
    print(f"Adapted VoxTell mean Dice={mean_dice:.6f}, mean IoU={mean_iou:.6f}, n={len(rows)}")
    print(f"Saved predictions to {pred_dir}")
    print(f"Saved metrics to {metrics_path}")
    if compute_signal_auroc:
        if per_case_v4_signal_data:
            _write_v4_reliability_reports(
                per_case_v4_signal_data,
                result_dir,
                v4_lambda_values,
                v4_shell_widths,
            )
        with signal_report_path.open("w", encoding="utf-8") as handle:
            handle.write("TP/FP signal AUROC on UPL-predicted foreground voxels\n")
            handle.write("Positive class: TP = predicted foreground and GT foreground\n")
            handle.write("Negative class: FP = predicted foreground and GT background\n")
            handle.write("auc_tp_higher assumes larger signal means more TP-like; separability_auc=max(AUC, 1-AUC).\n\n")
            if signal_labels:
                labels_all = np.concatenate(signal_labels, axis=0)
                handle.write("Global AUROC\n")
                handle.write("signal\tauc_tp_higher\tseparability_auc\ttp_voxels\tfp_voxels\tmean_tp_score\tmean_fp_score\n")
                for signal_name, scores_list in signal_scores.items():
                    scores_all = np.concatenate(scores_list, axis=0) if scores_list else np.asarray([], dtype=np.float32)
                    auc, num_tp, num_fp = _binary_auroc(labels_all, scores_all)
                    tp_mask = labels_all.astype(bool)
                    mean_tp_score = float(np.mean(scores_all[tp_mask])) if num_tp > 0 else float("nan")
                    mean_fp_score = float(np.mean(scores_all[~tp_mask])) if num_fp > 0 else float("nan")
                    handle.write(
                        f"{signal_name}\t{auc:.6f}\t"
                        f"{(max(auc, 1.0 - auc) if np.isfinite(auc) else float('nan')):.6f}\t"
                        f"{num_tp}\t{num_fp}\t{mean_tp_score:.6f}\t{mean_fp_score:.6f}\n"
                    )
                handle.write("\nPer-case AUROC\n")
                handle.write("case\tsignal\tauc_tp_higher\tseparability_auc\ttp_voxels\tfp_voxels\tmean_tp_score\tmean_fp_score\n")
                for row in per_case_signal_rows:
                    handle.write(
                        "{case}\t{signal}\t{auc_tp_higher:.6f}\t{separability_auc:.6f}\t"
                        "{tp_voxels}\t{fp_voxels}\t{mean_tp_score:.6f}\t{mean_fp_score:.6f}\n".format(**row)
                    )
            else:
                handle.write("No predicted foreground voxels were available for AUROC computation.\n")
        print(f"Saved TP/FP signal AUROC report to {signal_report_path}")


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
            preprocessed_image, bbox, _ = _preprocess_image(predictor, image, crop_nonzero)
            prediction = _predict_single_image_with_embeddings(
                predictor,
                image,
                embeddings,
                predict_threshold,
            )[0].astype(np.uint8)
            label_map_prediction = (prediction > 0).astype(np.uint8) * np.uint8(liver_label)
            gt_liver = np.squeeze(label == liver_label)
            metrics = _segmentation_metric_dict(prediction > 0, gt_liver)
            dice = metrics["dice"]
            iou = metrics["iou"]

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

            baseline = baseline_by_case.get(image_path.name)
            baseline_dice = float(baseline["dice"]) if baseline is not None else dice
            baseline_iou = float(baseline["iou"]) if baseline is not None else iou
            dice_delta = dice - baseline_dice
            iou_delta = iou - baseline_iou

            pred_path = pred_root / sequence / image_path.name
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            reader_writer.write_seg(label_map_prediction, str(pred_path), image_props)
            metric_rows.append(
                {
                    "sequence": sequence,
                    "case": image_path.name,
                    "label": liver_label,
                    "prompt": prompt,
                    **metrics,
                    "baseline_dice": baseline_dice,
                    "baseline_iou": baseline_iou,
                    "baseline_miou": baseline_iou,
                    "dice_delta": dice_delta,
                    "iou_delta": iou_delta,
                    "miou_delta": iou_delta,
                    "prediction": str(pred_path),
                }
            )
    finally:
        predictor.network.train(old_training)
        if predictor.device.type == "cuda":
            torch.cuda.empty_cache()

    if not metric_rows:
        return None, None, []
    mean_dice, mean_iou = _write_metric_tables(metric_rows, val_root, prompt, liver_label)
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


def run_voxtell_upl_sfda(
        config,
        test_only=False,
        checkpoint_path=None,
        debug_first=False,
        debug_case_index=0,
        offline_reliability=False,
):
    train_cfg = config["train"]
    data_root = Path(train_cfg.get("data_root", "/mnt/afs2/zy/CT_MRI_DATA_3D"))
    sequence = train_cfg.get("sequence", "P0")
    prompt = train_cfg.get("prompt", "liver")
    exp_name = train_cfg.get("exp_name", "VoxTell_UPL_SFDA_3D")
    split_json = train_cfg.get(
        "split_json",
        "/mnt/afs2/zy/ProtoContra_VoxTell_SFDA/worst_zeroshot_split_p0/worst_zeroshot_split.json",
    )

    cases = _case_paths(data_root, sequence)
    train_cases, test_cases = _split_case_paths(cases, split_json)
    print(
        f"Loaded split from {split_json}: "
        f"train={len(train_cases)}, test={len(test_cases)}, total_available={len(cases)}"
    )
    output_root = Path(train_cfg.get("output_root", "results_TMI_v4"))
    model_root = Path(train_cfg.get("adapted_model_root", "save_model_feta3d_v4"))
    result_dir = output_root / f"{exp_name}_{sequence}_{prompt}"
    adapted_model_dir = model_root / f"{exp_name}_{sequence}_{prompt}"
    sampling_mask_dir = result_dir / "gt_foreground_sampling_masks"
    train_cfg["sampling_mask_dir"] = str(sampling_mask_dir)

    predictor = _make_predictor(config)
    embeddings = _embed_prompt(predictor, prompt)
    if debug_first and checkpoint_path is not None:
        _load_adapted_checkpoint(predictor, checkpoint_path)
    if debug_first:
        debug_first_case(config, predictor, train_cases, result_dir, embeddings, case_index=debug_case_index)
        return
    if offline_reliability:
        print("Running v4 offline reliability evaluation without adaptation.")
    elif test_only:
        checkpoint_path = checkpoint_path or adapted_model_dir / "checkpoint_final.pth"
        _load_adapted_checkpoint(predictor, checkpoint_path)
    else:
        prepare_sampling_masks(config, predictor, train_cases, sampling_mask_dir)
        adapt_voxtell(config, predictor, train_cases, test_cases, adapted_model_dir, result_dir, embeddings)
    if predictor.device.type == "cuda":
        torch.cuda.empty_cache()
    test_voxtell(config, predictor, test_cases, result_dir, embeddings)


def main():
    parser = argparse.ArgumentParser(description="Adapt VoxTell with UPL-SFDA-style uncertainty pseudo labels.")
    parser.add_argument("--config", type=str, default="./config/train3d.cfg", help="Path to the configuration file")
    parser.add_argument("--test-only", action="store_true", help="Skip adaptation and only test an adapted checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="Adapted checkpoint path for --test-only")
    parser.add_argument("--offline-reliability", action="store_true",
                        help="Skip adaptation and evaluate v4 probability/variance reliability signals")
    parser.add_argument("--debug-first-case", action="store_true",
                        help="Save transformed image and decoder outputs for one case")
    parser.add_argument("--debug-case-index", type=int, default=0, help="Case index for --debug-first-case")
    args = parser.parse_args()
    config = parse_config(args.config)

    train_cfg = config["train"]
    exp_name = train_cfg.get("exp_name", "VoxTell_UPL_SFDA_3D")
    sequence = train_cfg.get("sequence", "P0")
    prompt = train_cfg.get("prompt", "liver")
    output_root = Path(train_cfg.get("output_root", "results_TMI_v4"))
    result_dir = output_root / f"{exp_name}_{sequence}_{prompt}"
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
            offline_reliability=args.offline_reliability,
        )
    finally:
        file_handler.close()


if __name__ == "__main__":
    set_random()
    main()

'''
pip install -U "transformers>=4.51.0,<5" "tokenizers>=0.21.0" "huggingface-hub>=0.30.0,<1.0.0" "safetensors" "accelerate" && pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 positional_encodings nnunetv2
'''
