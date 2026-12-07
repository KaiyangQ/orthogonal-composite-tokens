"""
Single-view ResNet-18 vision encoder.
Each view is encoded independently (not concatenated inside encoder).
"""
import torch
import torch.nn as nn
from .networks import get_resnet, replace_bn_with_gn


class SingleViewEncoder(nn.Module):
    """
    Encodes a single camera view across a temporal sequence.

    Input:  (B, T, C, H, W)
    Output: (B, T, feature_dim)   default feature_dim=512
    """

    def __init__(self, model_name: str = 'resnet18',
                 weights: str = 'DEFAULT',
                 feature_dim: int = 512,
                 replace_bn_gn: bool = True):
        super().__init__()
        self.feature_dim = feature_dim

        pre_fc = 512 if model_name in ('resnet18', 'resnet34') else 2048
        self.backbone = get_resnet(name=model_name, weights=weights)
        if replace_bn_gn:
            self.backbone = replace_bn_with_gn(self.backbone)

        self.fc = nn.Linear(pre_fc, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C, H, W)
        Returns:
            (B, T, feature_dim)
        """
        B, T, C, H, W = x.shape
        flat = x.reshape(B * T, C, H, W)
        feat = self.backbone(flat)           # (B*T, pre_fc)
        feat = torch.flatten(feat, 1)
        feat = self.fc(feat)                 # (B*T, feature_dim)
        return feat.reshape(B, T, self.feature_dim)
