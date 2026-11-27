"""Offline unit tests. No dataset or pretrained weights are required."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import datasets

# Make `src` importable regardless of how pytest is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (  # noqa: E402
    compute_pos_weight,
    get_dataloaders,
    preprocess_image,
    rgb_loader,
)
from src.model import build_model  # noqa: E402
from src.predict import predict_xray  # noqa: E402


def _make_image(path: Path, mode: str, size=(300, 260)) -> str:
    """Create a random dummy image of the given PIL mode and save it."""
    w, h = size
    if mode == "L":
        arr = np.random.randint(0, 256, (h, w), dtype=np.uint8)
    else:
        arr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr, mode=mode).save(path)
    return str(path)


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_preprocess_image_shape(tmp_path, mode):
    img_path = _make_image(tmp_path / f"dummy_{mode}.jpeg", mode)
    tensor = preprocess_image(img_path)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_rgb_loader_converts_grayscale(tmp_path):
    img_path = _make_image(tmp_path / "gray.png", "L")
    assert rgb_loader(img_path).mode == "RGB"


def test_build_model_forward_pass():
    model = build_model(pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_predict_xray_output(tmp_path, mode):
    img_path = _make_image(tmp_path / f"pred_{mode}.jpeg", mode)
    model = build_model(pretrained=False)
    result = predict_xray(img_path, model, device="cpu")

    assert set(result.keys()) == {"label", "confidence"}
    assert result["label"] in {"NORMAL", "PNEUMONIA"}
    assert isinstance(result["confidence"], float)
    assert 0.0 < result["confidence"] < 1.0


def test_predict_xray_falls_back_to_cpu_when_cuda_requested(tmp_path):
    """Requesting CUDA on a CPU-only machine must not crash."""
    img_path = _make_image(tmp_path / "fallback.jpeg", "L")
    model = build_model(pretrained=False)
    result = predict_xray(img_path, model, device="cuda")
    assert 0.0 < result["confidence"] < 1.0


def test_compute_pos_weight_direction(tmp_path):
    """3 PNEUMONIA vs 1 NORMAL -> pos_weight = n_normal / n_pneumonia = 1/3."""
    normal_dir = tmp_path / "NORMAL"
    pneu_dir = tmp_path / "PNEUMONIA"
    normal_dir.mkdir()
    pneu_dir.mkdir()
    _make_image(normal_dir / "n0.jpeg", "L", size=(32, 32))
    for i in range(3):
        _make_image(pneu_dir / f"p{i}.jpeg", "L", size=(32, 32))

    ds = datasets.ImageFolder(str(tmp_path))
    assert ds.class_to_idx == {"NORMAL": 0, "PNEUMONIA": 1}
    assert compute_pos_weight(ds).item() == pytest.approx(1 / 3)


def test_get_dataloaders_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_dataloaders(str(tmp_path / "does_not_exist"))