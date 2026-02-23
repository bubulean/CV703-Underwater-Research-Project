from __future__ import annotations
from typing import Dict, Any, Tuple
import torch
import torchvision

class DetrTorchvision:
    """
    Thin wrapper around torchvision DETR to expose backbone features for consistency.
    """
    def __init__(self, num_classes: int, pretrained: bool = True):
        # torchvision DETR has 91 COCO classes by default; you should adapt head for your dataset
        self.model = torchvision.models.detection.detr_resnet50(pretrained=pretrained, num_classes=num_classes)

    def to(self, device):
        self.model.to(device)
        return self

    def train(self):
        self.model.train()
        return self

    def eval(self):
        self.model.eval()
        return self

    def parameters(self):
        return self.model.parameters()

    def forward_with_features(self, images: torch.Tensor):
        """
        images: (B,C,H,W)
        Returns:
          outputs: DETR raw outputs (dict)
          feat: backbone feature map tensor for consistency (B, C, H', W')
        """
        # Accessing internal backbone features:
        # torchvision DETR stores backbone in model.backbone
        # backbone returns OrderedDict of feature maps; take the last.
        feats = self.model.backbone(images)
        # feats is OrderedDict, typically {"0": ..., "1": ...} depending on backbone
        # choose last feature
        last_key = list(feats.keys())[-1]
        feat = feats[last_key].tensors if hasattr(feats[last_key], "tensors") else feats[last_key]

        # Full forward (returns losses in training if targets passed)
        outputs = self.model(images)
        return outputs, feat
