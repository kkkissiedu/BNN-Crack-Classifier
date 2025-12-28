"""
train.py — MCDropoutResNet18 binary crack classification training with TensorBoard logging.

Usage:
    conda activate cuda_pt
    python train.py
"""

# %% Imports
import os
import time
from datetime import datetime

import torch
import torch.backends.cudnn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import create_dataloaders
from model import MCDropoutResNet18, enable_mc_dropout


# %% Config
DATA_DIR          = "Concrete Crack Images for Classification"
SAVE_DIR          = "saved_models"

LEARNING_RATE     = 1e-3
NUM_EPOCHS        = 20
IMAGE_SIZE        = 224
BATCH_SIZE        = 32
NUM_WORKERS       = 4
DROPOUT_P         = 0.5
HIDDEN_DIM        = 256
NUM_CLASSES       = 2

UNFREEZE_EPOCH    = 5      # unfreeze backbone at this epoch; 0 = stay frozen
UNFREEZE_LR_SCALE = 0.1    # backbone LR = LEARNING_RATE * this

VAL_SPLIT         = 0.10
TEST_SPLIT        = 0.10
RANDOM_SEED       = 42

MODEL_NAME        = "mc-dropout-resnet18"


# %% Training function
def train(config: dict) -> MCDropoutResNet18:

    # ── TensorBoard init ──────────────────────────────────────────────────────
    run_dir = f"runs/{config['model_name']}_{datetime.now():%Y%m%d_%H%M%S}"
    writer  = SummaryWriter(run_dir)
    print(f"TensorBoard: {run_dir}")

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark     = False
        torch.backends.cudnn.deterministic = True

    os.makedirs(config["save_dir"], exist_ok=True)

    # ── Dataloaders ───────────────────────────────────────────────────────────
    train_loader, val_loader, _ = create_dataloaders(config)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MCDropoutResNet18(
        num_classes = config["num_classes"],
        hidden_dim  = config["hidden_dim"],
        dropout_p   = config["dropout_p"],
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,}")

    # ── Optimizer / scheduler ─────────────────────────────────────────────────
    # Two param groups from init so CosineAnnealingLR covers both from epoch 0.
    # Backbone starts frozen (zero grads); unfreezing at UNFREEZE_EPOCH enables it.
    optimizer = torch.optim.Adam([
        {"params": model.head.parameters(),     "lr": config["learning_rate"]},
        {"params": model.backbone.parameters(), "lr": config["learning_rate"] * config["unfreeze_lr_scale"]},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["num_epochs"], eta_min=1e-6,
    )
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc   = 0.0
    best_epoch     = 0
    training_start = time.time()

    # ── Epoch loop ────────────────────────────────────────────────────────────
    for epoch in range(config["num_epochs"]):
        epoch_start = time.time()

        # ── Phase-2: unfreeze backbone ────────────────────────────────────────
        if config["unfreeze_epoch"] > 0 and epoch == config["unfreeze_epoch"]:
            model.unfreeze_backbone()
            backbone_lr = config["learning_rate"] * config["unfreeze_lr_scale"]
            print(f"Epoch {epoch+1}: backbone unfrozen (LR={backbone_lr:.2e})")

        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        running_loss             = 0.0
        train_preds, train_true = [], []

        train_pbar = tqdm(
            train_loader,
            desc  = f"Epoch {epoch+1}/{config['num_epochs']} [TRAIN]",
            leave = False,
        )
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            train_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            train_true.extend(labels.cpu().numpy())
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc  = accuracy_score(train_true, train_preds)
        epoch_train_f1   = f1_score(train_true, train_preds, average="macro")

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        running_val_loss       = 0.0
        val_preds, val_true   = [], []

        with torch.no_grad():
            val_pbar = tqdm(
                val_loader,
                desc  = f"Epoch {epoch+1}/{config['num_epochs']} [VAL]",
                leave = False,
            )
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss    = criterion(outputs, labels)
                running_val_loss += loss.item() * images.size(0)
                val_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                val_true.extend(labels.cpu().numpy())
                val_pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_acc  = accuracy_score(val_true, val_preds)
        epoch_val_f1   = f1_score(val_true, val_preds, average="macro")

        scheduler.step()

        # ── Timing + ETA ──────────────────────────────────────────────────────
        epoch_time    = time.time() - epoch_start
        elapsed_total = time.time() - training_start
        epochs_done   = epoch + 1
        eta_seconds   = (elapsed_total / epochs_done) * (config["num_epochs"] - epochs_done)
        eta_h         = int(eta_seconds // 3600)
        eta_m         = int((eta_seconds % 3600) // 60)
        current_lr    = optimizer.param_groups[0]["lr"]

        # ── TensorBoard log ───────────────────────────────────────────────────
        writer.add_scalar("train_loss", epoch_train_loss, epochs_done)
        writer.add_scalar("train_acc",  epoch_train_acc,  epochs_done)
        writer.add_scalar("train_f1",   epoch_train_f1,   epochs_done)
        writer.add_scalar("val_loss",   epoch_val_loss,   epochs_done)
        writer.add_scalar("val_acc",    epoch_val_acc,    epochs_done)
        writer.add_scalar("val_f1",     epoch_val_f1,     epochs_done)
        writer.add_scalar("lr",         current_lr,       epochs_done)

        # ── Print ─────────────────────────────────────────────────────────────
        print(
            f"Epoch {epochs_done:>3}/{config['num_epochs']} | "
            f"Train Loss: {epoch_train_loss:.4f}  Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f}  Acc: {epoch_val_acc:.4f}  F1: {epoch_val_f1:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Epoch: {epoch_time/60:.1f}min | "
            f"ETA: {eta_h}h {eta_m}m"
        )

        # ── Checkpoint on best val accuracy ───────────────────────────────────
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_epoch   = epochs_done
            save_path    = os.path.join(config["save_dir"], "best_bnn_crack.pth")
            torch.save({
                "epoch"               : best_epoch,
                "model_state_dict"    : model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc"        : best_val_acc,
                "config"              : config,
            }, save_path)
            print(f"    ^ New best model  "
                  f"(epoch {best_epoch}, val acc {best_val_acc:.4f})"
                  f"  -> {save_path}")

    # ── End of training ───────────────────────────────────────────────────────
    total_time = time.time() - training_start
    print(f"\n--- Training complete ---")
    print(f"Total time : {total_time/3600:.2f}h")
    print(f"Best model : epoch {best_epoch}, val acc {best_val_acc:.4f}")
    print(f"TensorBoard: run 'tensorboard --logdir runs' to view")

    writer.close()
    return model


# %% Entry point
if __name__ == "__main__":

    config = dict(
        data_dir          = DATA_DIR,
        save_dir          = SAVE_DIR,
        learning_rate     = LEARNING_RATE,
        num_epochs        = NUM_EPOCHS,
        image_size        = IMAGE_SIZE,
        batch_size        = BATCH_SIZE,
        num_workers       = NUM_WORKERS,
        dropout_p         = DROPOUT_P,
        hidden_dim        = HIDDEN_DIM,
        num_classes       = NUM_CLASSES,
        unfreeze_epoch    = UNFREEZE_EPOCH,
        unfreeze_lr_scale = UNFREEZE_LR_SCALE,
        val_split         = VAL_SPLIT,
        test_split        = TEST_SPLIT,
        random_seed       = RANDOM_SEED,
        model_name        = MODEL_NAME,
    )

    train(config)
