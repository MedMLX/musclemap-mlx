"""Publisher configuration, label order and checkpoint inventory contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from musclemap_mlx.config import (
    default_spec,
    expected_parameters,
    load_model_config,
)


def test_inventory_matches_the_published_unet() -> None:
    spec = default_spec()
    inventory = expected_parameters(spec)
    assert len(inventory.shapes) == 46
    assert inventory.shapes["model.0.conv.unit0.conv.weight"] == (64, 1, 3, 3)
    assert inventory.shapes["model.0.residual.weight"] == (64, 1, 3, 3)
    bottom = "model.1.submodule.1.submodule.1.submodule.1.submodule.residual.weight"
    assert inventory.shapes[bottom] == (1024, 512, 1, 1)
    assert inventory.shapes["model.2.0.conv.weight"] == (128, 114, 3, 3)
    assert inventory.deconv_weights == frozenset(
        {
            "model.1.submodule.1.submodule.1.submodule.2.0.conv.weight",
            "model.1.submodule.1.submodule.2.0.conv.weight",
            "model.1.submodule.2.0.conv.weight",
            "model.2.0.conv.weight",
        }
    )


def test_load_model_config_round_trips_default(tmp_path: Path) -> None:
    spec = default_spec()
    payload = {
        "parameters": {
            "roi_size": [256, 256],
            "spatial_window_batch_size": 1,
            "pix_dim": [1, 1, -1],
        },
        "model": {
            "version": 1.4,
            "spatial_dims": 2,
            "in_channels": 1,
            "out_channels": 114,
            "channels": [64, 128, 256, 512, 1024],
            "act": "LeakyReLU",
            "strides": [2, 2, 2, 2],
            "num_res_units": 2,
            "norm": "instance",
        },
        "labels": [
            {
                "value": label.value,
                "region": label.region,
                "anatomy": label.anatomy,
                "side": label.side,
            }
            for label in spec.labels
        ],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_model_config(path)
    assert loaded.class_labels == spec.class_labels
    assert loaded.channels == spec.channels


def test_load_model_config_rejects_renumbered_labels(tmp_path: Path) -> None:
    spec = default_spec()
    payload = {
        "parameters": {
            "roi_size": [256, 256],
            "spatial_window_batch_size": 1,
            "pix_dim": [1, 1, -1],
        },
        "model": {
            "version": 1.4,
            "spatial_dims": 2,
            "in_channels": 1,
            "out_channels": 114,
            "channels": [64, 128, 256, 512, 1024],
            "act": "LeakyReLU",
            "strides": [2, 2, 2, 2],
            "num_res_units": 2,
            "norm": "instance",
        },
        "labels": [
            {
                "value": label.value + 1,
                "region": label.region,
                "anatomy": label.anatomy,
                "side": label.side,
            }
            for label in spec.labels
        ],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=r"anatomical table|ascending|unique"):
        load_model_config(path)
