"""Single-image inference for the pneumonia detector."""

import argparse
from typing import Dict, Union

import torch
import torch.nn as nn

from src.data_loader import CLASS_NAMES, preprocess_image
from src.model import build_model

_EPS = 1e-6


def _resolve_device(device: str) -> torch.device:
    """Fall back to CPU if CUDA was requested but is unavailable."""
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def load_model(weights_path: str, device: str = "cpu") -> nn.Module:
    """Build the model (without downloading pretrained weights) and load a checkpoint."""
    dev = _resolve_device(device)
    model = build_model(pretrained=False)
    state_dict = torch.load(weights_path, map_location=dev)
    model.load_state_dict(state_dict)
    model.to(dev)
    model.eval()
    return model


def predict_xray(
    image_path: str, model: nn.Module, device: str = "cpu"
) -> Dict[str, Union[str, float]]:
    """Predict whether a chest X-ray shows pneumonia.

    Returns:
        {"label": "PNEUMONIA" or "NORMAL",
         "confidence": probability of the predicted label, strictly in (0, 1)}
    """
    dev = _resolve_device(device)
    model = model.to(dev)
    model.eval()

    tensor = preprocess_image(image_path).to(dev)
    with torch.no_grad():
        logit = model(tensor).reshape(-1)[0]
        prob_pneumonia = torch.sigmoid(logit).item()

    if prob_pneumonia >= 0.5:
        label, confidence = CLASS_NAMES[1], prob_pneumonia
    else:
        label, confidence = CLASS_NAMES[0], 1.0 - prob_pneumonia

    # Guard against float saturation so confidence stays strictly within (0, 1).
    confidence = float(min(max(confidence, _EPS), 1.0 - _EPS))
    return {"label": label, "confidence": confidence}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict pneumonia from a chest X-ray.")
    parser.add_argument("image", type=str, help="Path to the X-ray image.")
    parser.add_argument("--weights", type=str, default="models/pneumonia_mobilenetv2.pth")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.weights, device)
    result = predict_xray(args.image, model, device)
    print(f"{result['label']} (confidence: {result['confidence']:.4f})")


if __name__ == "__main__":
    main()