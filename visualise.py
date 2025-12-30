"""
visualise.py — Uncertainty visualisation for MC Dropout crack classifier.

Usage:
    conda activate cuda_pt
    python visualise.py
"""

# %% Imports
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from dataset import CLASS_NAMES, create_dataloaders
from evaluate import mutual_information, predictive_entropy
from model import MCDropoutResNet18, enable_mc_dropout


# %% Config
DATA_DIR     = "Concrete Crack Images for Classification"
MODEL_PATH   = "saved_models/best_bnn_crack.pth"
OUTPUT_DIR   = "visualisations"

N_MC_SAMPLES = 50
BATCH_SIZE   = 32
NUM_WORKERS  = 4
VAL_SPLIT    = 0.10
TEST_SPLIT   = 0.10
RANDOM_SEED  = 42
IMAGE_SIZE   = 224


# =============================================================================
# Prediction collector
# =============================================================================

def collect_predictions(model: MCDropoutResNet18, loader, device: torch.device, n_mc: int) -> dict:
    enable_mc_dropout(model)    # eval mode + dropout active; BN stays in eval
    inv_norm = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std =[1 / 0.229,       1 / 0.224,       1 / 0.225],
    )

    all_labels     = []
    all_mean_preds = []
    all_mis        = []
    all_images     = []

    for images, labels in tqdm(loader, desc="Collecting predictions"):
        images = images.to(device)
        mc_outputs = []

        with torch.no_grad():
            for _ in range(n_mc):
                probs = F.softmax(model(images), dim=1)
                mc_outputs.append(probs.cpu().numpy())

        mc_outputs = np.stack(mc_outputs)
        all_labels.extend(labels.numpy())
        all_mean_preds.extend(mc_outputs.mean(axis=0))
        all_mis.extend(mutual_information(mc_outputs))
        for img in images:
            all_images.append(inv_norm(img.cpu()))

    return dict(
        labels     = np.array(all_labels),
        mean_preds = np.array(all_mean_preds),
        mis        = np.array(all_mis),
        images     = all_images,
    )


# =============================================================================
# Uncertainty grid
# =============================================================================

def plot_uncertainty_grid(data: dict) -> None:
    labels       = data["labels"]
    mean_preds   = data["mean_preds"]
    mis          = data["mis"]
    images       = data["images"]
    pred_classes = mean_preds.argmax(axis=1)

    correct_idx   = np.where(pred_classes == labels)[0]
    incorrect_idx = np.where(pred_classes != labels)[0]

    # Sort by MI descending so index 0 = most uncertain
    sorted_correct   = correct_idx[np.argsort(-mis[correct_idx])]
    sorted_incorrect = incorrect_idx[np.argsort(-mis[incorrect_idx])]

    def show(ax, idx: int, title: str) -> None:
        img        = images[idx].permute(1, 2, 0).clamp(0, 1).numpy()
        pred_cls   = CLASS_NAMES[pred_classes[idx]]
        true_cls   = CLASS_NAMES[labels[idx]]
        confidence = float(mean_preds[idx].max()) * 100
        ax.imshow(img)
        ax.set_title(
            f"{title}\nTrue: {true_cls} | Pred: {pred_cls} ({confidence:.1f}%)\nMI: {mis[idx]:.4f}",
            fontsize=9,
        )
        ax.axis("off")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    show(axes[0, 0], sorted_correct[-1], "Confident & Correct")    # lowest MI correct
    show(axes[0, 1], sorted_correct[0],  "Uncertain but Correct")  # highest MI correct

    if len(sorted_incorrect) > 0:
        show(axes[0, 2], sorted_incorrect[0], "Uncertain & Incorrect")
    else:
        axes[0, 2].set_title("No incorrect predictions")
        axes[0, 2].axis("off")

    if len(sorted_correct) > 1:
        show(axes[1, 0], sorted_correct[1], "High Uncertainty 1")
    else:
        axes[1, 0].set_title("Not enough correct examples"); axes[1, 0].axis("off")

    if len(sorted_correct) > 2:
        show(axes[1, 1], sorted_correct[2], "High Uncertainty 2")
    else:
        axes[1, 1].set_title("Not enough correct examples"); axes[1, 1].axis("off")

    if len(sorted_incorrect) > 1:
        show(axes[1, 2], sorted_incorrect[1], "High Uncertainty 3")
    else:
        axes[1, 2].set_title("Not enough incorrect examples")
        axes[1, 2].axis("off")

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "uncertainty_grid.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.show()


# %% Entry point
if __name__ == "__main__":

    config = dict(
        data_dir     = DATA_DIR,
        model_path   = MODEL_PATH,
        n_mc_samples = N_MC_SAMPLES,
        batch_size   = BATCH_SIZE,
        num_workers  = NUM_WORKERS,
        val_split    = VAL_SPLIT,
        test_split   = TEST_SPLIT,
        random_seed  = RANDOM_SEED,
        image_size   = IMAGE_SIZE,
    )

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(config["model_path"], map_location=device)
    ckpt_cfg   = checkpoint["config"]

    model = MCDropoutResNet18(
        num_classes = ckpt_cfg["num_classes"],
        hidden_dim  = ckpt_cfg["hidden_dim"],
        dropout_p   = ckpt_cfg["dropout_p"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    _, _, test_loader = create_dataloaders(config)
    data = collect_predictions(model, test_loader, device, config["n_mc_samples"])
    plot_uncertainty_grid(data)
