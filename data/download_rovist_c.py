"""Download the RoViST-C sentence-order model and convert it to safetensors.

Source: the checkpoint the RoViST authors link in their demo notebook (Wang, Han & Poon,
"RoViST: Learning Robust Metrics for Visual Storytelling", Findings of NAACL 2022,
https://github.com/usydnlp/rovist): ALBERT-large-v1 fine-tuned for sentence-order prediction on
VIST, epoch 4. The file is a pickled PyTorch checkpoint; it is opened with ``weights_only=True``
and an explicit list of the few non-tensor types it holds, then only the weights are written to
``data/raw/rovist_c/sop_albert_large.safetensors``, so scoring never unpickles anything.

    python data/download_rovist_c.py [--out data/raw/rovist_c/sop_albert_large.safetensors]
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1-ATRk6AQyKGNDZHkqrKkpjiY6jfbK9NS&export=download&confirm=t"
)
DEFAULT_OUT = Path("data/raw/rovist_c/sop_albert_large.safetensors")
EXPECTED_SHA256 = "b17efb61e3ad96474dfcfe9c01d52ea4f609143223cbdcae865942478923681f"
DROPPED_KEYS = ("albert_model.embeddings.position_ids",)


def check_sha256(data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"the downloaded file has SHA-256 {digest}, expected {EXPECTED_SHA256}: "
            "the file changed or Google Drive returned a web page instead"
        )
    return digest


def safe_globals() -> list:
    import numpy as np

    try:
        from numpy._core.multiarray import scalar
    except ImportError:
        from numpy.core.multiarray import scalar
    return [
        argparse.Namespace,
        codecs.encode,
        scalar,
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype("float64")),
    ]


def convert(data: bytes) -> tuple[dict, dict[str, str]]:
    """The checkpoint's weights (contiguous tensors) and a few facts about it as metadata."""
    import torch

    with torch.serialization.safe_globals(safe_globals()):
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    weights = {k: v.contiguous() for k, v in checkpoint["model"].items() if k not in DROPPED_KEYS}
    if "linear.weight" not in weights or not any(k.startswith("albert_model.") for k in weights):
        raise ValueError("not a RoViST-C SOP checkpoint: albert_model.* or linear.* missing")
    metadata = {
        "source": URL,
        "sha256": EXPECTED_SHA256,
        "base_model": "albert-large-v1",
        "epoch": str(checkpoint["epoch"]),
        "valid_acc": f"{float(checkpoint['valid_acc']):.4f}",
        "hidden_dim": str(checkpoint["opt"].hidden_dim),
    }
    return weights, metadata


def main(argv: list[str] | None = None) -> int:
    from safetensors.torch import save_file

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    with urllib.request.urlopen(URL, timeout=300) as response:
        data = response.read()
    check_sha256(data)
    weights, metadata = convert(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    save_file(weights, str(tmp), metadata=metadata)
    tmp.replace(args.out)
    print(
        f"wrote {len(weights)} tensors to {args.out} (validation accuracy {metadata['valid_acc']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
