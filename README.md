# Pneumonia Detection from Chest X-Ray Images

Binary classifier (NORMAL vs. PNEUMONIA) built with PyTorch and a pretrained
MobileNetV2 backbone. The project is modular, device-agnostic (CUDA or CPU),
and ships with offline unit tests and a GitHub Actions CI workflow.

> **Disclaimer:** This is an educational project. It is not a medical device
> and must not be used for clinical diagnosis.

## Project structure

```
.
├── .github/workflows/ci.yml   # CI: installs deps, runs pytest on push to main
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # preprocessing, dataloaders, class weighting
│   ├── model.py               # MobileNetV2 with a single-logit head
│   ├── train.py               # training / evaluation script
│   └── predict.py             # single-image inference
├── tests/test_pipeline.py     # offline tests using synthetic images
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a smaller CPU-only install:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Dataset

Download the Kaggle
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
dataset and extract it so the layout is:

```
data/chest_xray/
├── train/{NORMAL,PNEUMONIA}/
├── val/{NORMAL,PNEUMONIA}/
└── test/{NORMAL,PNEUMONIA}/
```

The `data/` folder is git-ignored.

## Training

```bash
python -m src.train --data-dir data/chest_xray --epochs 5 --batch-size 32
```

Options: `--lr`, `--output`, `--freeze-backbone`, `--seed`.
The best checkpoint (lowest validation loss) is saved to
`models/pneumonia_mobilenetv2.pth` (git-ignored).

## Inference

```bash
python -m src.predict path/to/xray.jpeg --weights models/pneumonia_mobilenetv2.pth
```

Or from Python:

```python
from src.model import build_model
from src.predict import predict_xray

model = build_model(pretrained=False)
# model.load_state_dict(torch.load("models/pneumonia_mobilenetv2.pth", map_location="cpu"))
print(predict_xray("xray.jpeg", model, device="cpu"))
# {"label": "PNEUMONIA", "confidence": 0.93}
```

`confidence` is the probability of the predicted label.

## Key design decisions

- **RGB conversion:** every image is passed through `.convert("RGB")`, since many X-rays are 1-channel grayscale.
- **Preprocessing:** resize to 224x224 and normalize with ImageNet mean/std.
- **Class imbalance:** `BCEWithLogitsLoss(pos_weight=n_normal / n_pneumonia)`. PNEUMONIA is the majority class, so this value is below 1.
- **Device handling:** CUDA is used when available; otherwise everything runs on CPU.

## Testing

```bash
python -m pytest -v
```

Tests generate synthetic images with `tmp_path` and use `build_model(pretrained=False)`, so no dataset, weights, or network access is needed.

## Continuous integration

`.github/workflows/ci.yml` runs the test suite on every push to `main` (and on pull requests) using CPU-only PyTorch.