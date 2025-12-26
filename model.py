# %% Imports
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


# =============================================================================
# MC Dropout ResNet18
# =============================================================================

class MCDropoutResNet18(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int, dropout_p: float) -> None:
        super().__init__()
        backbone    = resnet18(weights=ResNet18_Weights.DEFAULT)
        num_ftrs    = backbone.fc.in_features
        backbone.fc = nn.Identity()     # strip original classifier

        # Freeze backbone; head is trained in phase 1
        for param in backbone.parameters():
            param.requires_grad = False

        self.backbone = backbone
        self.head     = nn.Sequential(
            nn.Linear(num_ftrs, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),    # activated selectively via enable_mc_dropout()
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def unfreeze_backbone(self) -> None:
        """Enable backbone gradients for phase-2 fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


# =============================================================================
# MC Dropout helper
# =============================================================================

def enable_mc_dropout(model: MCDropoutResNet18) -> None:
    """Set model to eval (freezes BN) then re-enable Dropout for MC sampling.

    model.train() would corrupt BatchNorm by using batch statistics at inference.
    This activates only Dropout layers while keeping BN in eval mode.
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
