"""Tests for configuration loading, calibration overrides, and typed serialization."""

import json
from pathlib import Path

import pytest
import yaml

from veritas.config import compute_breakeven_threshold, load_config
from veritas.types import AtomicClaim, ControllerResult, RouteType


def test_load_config_merges_calibration_and_overrides(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    calib_file = tmp_path / "calibrated.json"
    calib_file.write_text(json.dumps({"fewl": {"score_threshold": 0.22}}), encoding="utf-8")

    cfg_path = cfg_dir / "veritas_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "system": {"calibration_file": str(calib_file)},
                "fewl": {"score_threshold": 0.08, "knn_k": 5},
                "cad": {"alpha": 0.5},
            }
        ),
        encoding="utf-8",
    )

    loaded = load_config(cfg_path, overrides={"cad": {"alpha": 0.9}})
    assert loaded["fewl"]["score_threshold"] == pytest.approx(0.22)
    assert loaded["fewl"]["knn_k"] == 5
    assert loaded["cad"]["alpha"] == pytest.approx(0.9)


def test_breakeven_threshold_formula() -> None:
    assert compute_breakeven_threshold(0.0) == pytest.approx(1.0)
    assert compute_breakeven_threshold(3.0) == pytest.approx(0.25)
    assert compute_breakeven_threshold(9.0) == pytest.approx(0.10)
    with pytest.raises(ValueError):
        compute_breakeven_threshold(-1.0)


def test_controller_result_serialization() -> None:
    res = ControllerResult(
        query="Test?",
        layer="L4",
        route=RouteType.PARAMETRIC,
        decision="accept",
        final_answer="C",
        draft_answer="C",
        risk_score=0.05,
        threshold=0.25,
        lambda_penalty=3.0,
    )
    payload = res.to_dict()
    assert payload["route"] == "parametric"
    assert payload["final_answer"] == "C"
    assert AtomicClaim(0, "C.", "C.").clean_text == "C."
