# BNN Crack Classifier — Probabilistic Concrete Crack Detection

Binary classification of concrete surface images (Cracked / Intact) using MC Dropout on a ResNet18 backbone, with per-prediction uncertainty quantification via predictive entropy and mutual information.

## Results

| Metric    | Value  |
|-----------|--------|
| Val Acc   | 0.000  |
| Test Acc  | 0.000  |
| Test F1   | 0.000  |
| Precision | 0.000  |
| Recall    | 0.000  |
| Params    | 11.2 M |

*Trained on Concrete Crack Images for Classification. Evaluated on held-out 10% test split.*

## Architecture

ResNet18 backbone pretrained on ImageNet with a two-layer dropout head (512 → 256 → 2). The backbone is frozen for the first `UNFREEZE_EPOCH` epochs, then fine-tuned end-to-end at a reduced learning rate. At inference, `model.train()` is called with the backbone frozen in eval mode, activating dropout for MC sampling. Uncertainty is reported as predictive entropy (total uncertainty) and mutual information / BALD (epistemic uncertainty).

## Setup

```bash
conda activate cuda_pt
pip install -r requirements.txt
```

## Usage

**Train:**
```bash
python train.py
```

**Evaluate (test set, MC Dropout):**
```bash
python evaluate.py
```

**Visualise uncertainty:**
```bash
python visualise.py
```

**Single-image inference:**
```bash
python predict.py path/to/image.jpg
```

## Dataset

```
Concrete Crack Images for Classification/
    train/
        Cracked/    (images)
        Intact/     (images)
    val/
        Cracked/    (images)
        Intact/     (images)
```

The dataloader combines train and val splits, then re-partitions into 80/10/10 train/val/test using stratified sampling. Source: [Concrete Crack Images for Classification — Mendeley Data](https://data.mendeley.com/datasets/5y9wdsg2zt/2).

## Citation

```
@article{zhang2016road,
  title   = {Road crack detection using deep convolutional neural network},
  author  = {Zhang, Lei and Yang, Fan and Zhang, Yimin Daniel and Zhu, Ying Julie},
  journal = {IEEE International Conference on Image Processing},
  year    = {2016},
}
```
