"""YAML configuration loader and validator for VERITAS."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


DEFAULT_CONFIG_PATH = Path("configs/veritas_config.yaml")


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_config(
    config_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load YAML configuration and optionally merge calibrated thresholds & runtime overrides."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    calib_path_str = cfg.get("system", {}).get("calibration_file")
    if calib_path_str:
        calib_path = Path(calib_path_str)
        if not calib_path.is_absolute():
            calib_path = path.parent.parent / calib_path_str
        if calib_path.exists():
            with calib_path.open("r", encoding="utf-8") as handle:
                calibrated = json.load(handle)
            cfg = _deep_merge(cfg, calibrated)

    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def compute_breakeven_threshold(lambda_penalty: float) -> float:
    """Compute theoretical break-even error tolerance 1 / (1 + lambda) for risk-sensitive abstention."""
    if lambda_penalty < 0:
        raise ValueError(f"lambda_penalty must be non-negative, got {lambda_penalty}")
    return float(1.0 / (1.0 + lambda_penalty))
