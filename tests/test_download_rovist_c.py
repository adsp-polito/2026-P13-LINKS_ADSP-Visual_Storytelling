"""data/download_rovist_c.py offline: checksum and checkpoint conversion."""

from __future__ import annotations

import argparse
import importlib.util
import io

import numpy as np
import pytest


def _download_script():
    spec = importlib.util.spec_from_file_location("dl_rovist", "data/download_rovist_c.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_rejects_a_file_with_another_checksum():
    with pytest.raises(ValueError, match="SHA-256"):
        _download_script().check_sha256(b"<html>not the checkpoint</html>")


def test_download_converts_the_checkpoint_layout_without_unsafe_unpickling():
    torch = pytest.importorskip("torch")
    buf = io.BytesIO()
    torch.save(
        {
            "epoch": 4,
            "valid_acc": np.float64(0.91),
            "opt": argparse.Namespace(hidden_dim=4),
            "model": {
                "albert_model.embeddings.position_ids": torch.arange(3)[None],
                "albert_model.pooler.weight": torch.ones(4, 4).t(),
                "linear.weight": torch.zeros(2, 4),
            },
        },
        buf,
    )
    weights, metadata = _download_script().convert(buf.getvalue())
    assert sorted(weights) == ["albert_model.pooler.weight", "linear.weight"]
    assert weights["albert_model.pooler.weight"].is_contiguous()
    assert (metadata["epoch"], metadata["valid_acc"], metadata["hidden_dim"]) == (
        "4",
        "0.9100",
        "4",
    )
