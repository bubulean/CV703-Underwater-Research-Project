from __future__ import annotations
from typing import Dict, Tuple, Any
import torch
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode

class Compose:
    def __init__(self, ts):
        self.ts = ts
    def __call__(self, img, target):
        for t in self.ts:
            img, target = t(img, target)
        return img, target

class Resize:
    def __init__(self, size=(640, 640)):
        self.size = size
    def __call__(self, img, target):
        w0, h0 = img.size
        img = F.resize(img, self.size, interpolation=InterpolationMode.BILINEAR)
        w1, h1 = img.size
        sx, sy = w1 / w0, h1 / h0

        boxes = target["boxes"]
        if boxes.numel() > 0:
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
            target["boxes"] = boxes
        return img, target

class ToTensor:
    def __call__(self, img, target):
        return F.to_tensor(img), target  # float32 in [0,1]

class Normalize:
    def __init__(self, mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)):
        self.mean = mean
        self.std = std
    def __call__(self, img, target):
        return F.normalize(img, self.mean, self.std), target

def make_transforms(image_size=(640, 640)):
    return Compose([Resize(image_size), ToTensor(), Normalize()])
