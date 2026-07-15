from __future__ import annotations

import ast
import configparser
import random
from pathlib import Path

import numpy as np
import torch


def _parse_value(value: str):
    value = value.strip()
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def parse_config(config_path: str | Path) -> dict:
    parser = configparser.ConfigParser()
    read_files = parser.read(config_path)
    if not read_files:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return {
        section: {key: _parse_value(value) for key, value in parser.items(section)}
        for section in parser.sections()
    }


def set_random(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_weights(*args, **kwargs):
    return None


def rotate_single_with_label(tensor, k):
    intensity_gammas = (0.7, 1.5, 0.5)
    if k <= 0:
        return tensor
    gamma = intensity_gammas[(int(k) - 1) % len(intensity_gammas)]
    dims = tuple(range(2, tensor.ndim))
    min_val = tensor.amin(dim=dims, keepdim=True)
    max_val = tensor.amax(dim=dims, keepdim=True)
    norm = (tensor - min_val) / (max_val - min_val).clamp_min(1e-6)
    enhanced = norm.clamp(0.0, 1.0).pow(gamma)
    return enhanced * (max_val - min_val) + min_val


class niiDataset:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "niiDataset was not restored in this workspace. "
            "The current 3D VoxTell workflow does not use it."
        )
