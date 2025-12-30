"""
evaluate.py — MC Dropout evaluation on the test set with uncertainty metrics.

Usage:
    conda activate cuda_pt
    python evaluate.py
"""

# %% Imports
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import entropy
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from dataset import CLASS_NAMES, create_dataloaders
from model import MCDropoutResNet18, enable_mc_dropout


# %% Config
DATA_DIR     = "Concrete Crack Images for Classification"
MODEL_PATH   = "saved_models/best_bnn_crack.pth"

N_MC_SAMPLES = 50
BATCH_SIZE   = 32
NUM_WORKERS  = 4
VAL_SPLIT    = 0.10
TEST_SPLIT   = 0.10
RANDOM_SEED  = 42
IMAGE_SIZE   = 224     # must match training


# =============================================================================
# Uncertainty helpers
# =============================================================================

def predictive_entropy(mc_outputs: np.ndarray) -> np.ndarray:
    mean_preds = mc_outputs.mean(axis=0)    # (N, C)
    return entropy(mean_preds.T)            # entropy along class axis -> (N,)


def mutual_information(mc_outputs: np.ndarray) -> np.ndarray:
    # BALD: H[y|x] - E_w[H[y|x,w]]
    pred_entropy     = predictive_entropy(mc_outputs)
    expected_entropy = np.mean(entropy(mc_outputs.transpose(0, 2, 1)), axis=0)
    return pred_entropy - expected_entropy


# =============================================================================
# MC Dropout evaluation
# =============================================================================

def evaluate(config: dict) -> dict:

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint ───────────────────────────────────────────────────────
    checkpoint = torch.load(config["model_path"], map_location=device)
    ckpt_cfg   = checkpoint["config"]

    model = MCDropoutResNet18(
        num_classes = ckpt_cfg["num_classes"],
        hidden_dim  = ckpt_cfg["hidden_dim"],
        dropout_p   = ckpt_cfg["dropout_p"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    enable_mc_dropout(model)    # eval mode + dropout active; BN stays in eval

    # ── Dataloader ────────────────────────────────────────────────────────────
    _, _, test_loader = create_dataloaders(config)

    # ── MC Dropout inference ──────────────────────────────────────────────────
    all_labels     = []
    all_mean_preds = []
    all_entropies  = []
    all_mis        = []

    for images, labels in tqdm(test_loader, desc="MC Dropout inference"):
        images = images.to(device)
        mc_outputs = []

        with torch.no_grad():
            for _ in range(config["n_mc_samples"]):
                probs = F.softmax(model(images), dim=1)
                mc_outputs.append(probs.cpu().numpy())

        mc_outputs = np.stack(mc_outputs)           # (S, N, C)
        mean_preds = mc_outputs.mean(axis=0)         # (N, C)

        all_labels.extend(labels.numpy())
        all_mean_preds.extend(mean_preds)
        all_entropies.extend(predictive_entropy(mc_outputs))
        all_mis.extend(mutual_information(mc_outputs))

    # ── Metrics ───────────────────────────────────────────────────────────────
    labels      = np.array(all_labels)
    mean_preds  = np.array(all_mean_preds)
    entropies   = np.array(all_entropies)
    mis         = np.array(all_mis)
    pred_classes = mean_preds.argmax(axis=1)

    results = dict(
        accuracy     = accuracy_score(labels, pred_classes),
        f1           = f1_score(labels, pred_classes, average="macro"),
        precision    = precision_score(labels, pred_classes, average="macro"),
        recall       = recall_score(labels, pred_classes, average="macro"),
        mean_entropy = float(entropies.mean()),
        mean_mi      = float(mis.mean()),
    )

    print("\n=== Test Set Results ===")
    print(f"Accuracy  : {results['accuracy']:.4f}")
    print(f"F1        : {results['f1']:.4f}")
    print(f"Precision : {results['precision']:.4f}")
    print(f"Recall    : {results['recall']:.4f}")
    print(f"Mean Entropy  : {results['mean_entropy']:.4f}")
    print(f"Mean MI (BALD): {results['mean_mi']:.4f}")

    return results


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

    evaluate(config)
