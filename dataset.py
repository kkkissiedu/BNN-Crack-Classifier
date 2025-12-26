"""
dataset.py — CrackDataset with stratified 80/10/10 split and DataLoader factory.

Usage:
    conda activate cuda_pt
    python dataset.py
"""

# %% Imports
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# %% Config
DATA_DIR    = "Concrete Crack Images for Classification"
IMAGE_SIZE  = 224
BATCH_SIZE  = 32
NUM_WORKERS = 4
VAL_SPLIT   = 0.10
TEST_SPLIT  = 0.10
RANDOM_SEED = 42

CLASS_NAMES = ["Cracked", "Intact"]


# =============================================================================
# Dataset
# =============================================================================

class CrackDataset(Dataset):
    def __init__(self, image_paths: list, labels: list, transform=None) -> None:
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


# =============================================================================
# Transforms
# =============================================================================

def get_transforms(image_size: int, augment: bool) -> transforms.Compose:
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# =============================================================================
# DataLoader factory
# =============================================================================

def create_dataloaders(config: dict) -> tuple:
    # ── Collect all image paths across original train/ and val/ splits ────────
    data_dir   = Path(config["data_dir"])
    all_paths : list = []
    all_labels: list = []

    for split_dir in ["train", "val"]:
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = data_dir / split_dir / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.glob("*.jpg")):
                all_paths.append(str(img_path))
                all_labels.append(class_idx)

    # ── Stratified 80/10/10 split ─────────────────────────────────────────────
    temp_size = config["val_split"] + config["test_split"]
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        all_paths, all_labels,
        test_size    = temp_size,
        stratify     = all_labels,
        random_state = config["random_seed"],
    )
    relative_test = config["test_split"] / temp_size
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels,
        test_size    = relative_test,
        stratify     = temp_labels,
        random_state = config["random_seed"],
    )

    # ── Build datasets ────────────────────────────────────────────────────────
    train_tf = get_transforms(config["image_size"], augment=True)
    eval_tf  = get_transforms(config["image_size"], augment=False)

    train_dataset = CrackDataset(train_paths, train_labels, transform=train_tf)
    val_dataset   = CrackDataset(val_paths,   val_labels,   transform=eval_tf)
    test_dataset  = CrackDataset(test_paths,  test_labels,  transform=eval_tf)

    loader_kwargs = dict(
        batch_size  = config["batch_size"],
        num_workers = config["num_workers"],
        pin_memory  = True,
    )
    train_loader = DataLoader(train_dataset, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_dataset,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_dataset,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


# %% Entry point
if __name__ == "__main__":

    config = dict(
        data_dir    = DATA_DIR,
        image_size  = IMAGE_SIZE,
        batch_size  = BATCH_SIZE,
        num_workers = NUM_WORKERS,
        val_split   = VAL_SPLIT,
        test_split  = TEST_SPLIT,
        random_seed = RANDOM_SEED,
    )

    train_loader, val_loader, test_loader = create_dataloaders(config)
    n_train = len(train_loader.dataset)
    n_val   = len(val_loader.dataset)
    n_test  = len(test_loader.dataset)
    print(f"Train: {n_train:,} | Val: {n_val:,} | Test: {n_test:,}")
    print(f"Classes: {CLASS_NAMES}")
