"""
predict.py — Single-image MC Dropout inference: prints class, confidence, entropy, MI.

Usage:
    conda activate cuda_pt
    python predict.py path/to/image.jpg
"""

# %% Imports
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import entropy
from torchvision import transforms

from dataset import CLASS_NAMES
from model import MCDropoutResNet18, enable_mc_dropout


# %% Config
MODEL_PATH   = "saved_models/best_bnn_crack.pth"
N_MC_SAMPLES = 50
IMAGE_SIZE   = 224


# =============================================================================
# Single-image inference
# =============================================================================

def predict_single(image_path: str, config: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load model ────────────────────────────────────────────────────────────
    checkpoint = torch.load(config["model_path"], map_location=device)
    ckpt_cfg   = checkpoint["config"]

    model = MCDropoutResNet18(
        num_classes = ckpt_cfg["num_classes"],
        hidden_dim  = ckpt_cfg["hidden_dim"],
        dropout_p   = ckpt_cfg["dropout_p"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    enable_mc_dropout(model)    # eval mode + dropout active; BN stays in eval

    # ── Preprocess ────────────────────────────────────────────────────────────
    transform = transforms.Compose([
        transforms.Resize(int(config["image_size"] * 256 / 224)),
        transforms.CenterCrop(config["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    # ── MC Dropout sampling ───────────────────────────────────────────────────
    mc_outputs = []
    with torch.no_grad():
        for _ in range(config["n_mc_samples"]):
            probs = F.softmax(model(tensor), dim=1)
            mc_outputs.append(probs.cpu().numpy())

    mc_outputs  = np.stack(mc_outputs)          # (S, 1, C)
    mean_probs  = mc_outputs.mean(axis=0)[0]    # (C,)
    pred_class  = int(mean_probs.argmax())
    confidence  = float(mean_probs.max())

    pred_entropy = float(entropy(mean_probs))
    exp_entropy  = float(np.mean([entropy(mc_outputs[s, 0]) for s in range(len(mc_outputs))]))
    mi           = pred_entropy - exp_entropy   # BALD

    return dict(
        class_name  = CLASS_NAMES[pred_class],
        confidence  = confidence,
        entropy     = pred_entropy,
        mutual_info = mi,
    )


# %% Entry point
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.jpg")
        sys.exit(1)

    config = dict(
        model_path   = MODEL_PATH,
        n_mc_samples = N_MC_SAMPLES,
        image_size   = IMAGE_SIZE,
    )

    result = predict_single(sys.argv[1], config)

    print(f"Class      : {result['class_name']}")
    print(f"Confidence : {result['confidence']:.4f}")
    print(f"Entropy    : {result['entropy']:.4f}")
    print(f"Mutual Info: {result['mutual_info']:.4f}")
