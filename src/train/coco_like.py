from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset
from torchvision.datasets import CocoDetection
from PIL import Image

@dataclass
class CocoSample:
    image: Any
    target: Dict[str, Any]  # boxes, labels, image_id, etc.

class CocoLikeDetection(Dataset):
    """
    Wraps torchvision CocoDetection but returns targets in a more DETR-friendly format.
    """
    def __init__(self, img_root: str, ann_file: str, transforms=None):
        self.ds = CocoDetection(img_root, ann_file)
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Tuple[Any, Dict[str, Any]]:
        img, anns = self.ds[idx]
        image_id = self.ds.ids[idx]

        # Convert annotations to DETR format: boxes in xyxy (absolute), labels
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for a in anns:
            # COCO bbox is [x,y,w,h]
            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(a["category_id"])
            areas.append(a.get("area", w * h))
            iscrowd.append(a.get("iscrowd", 0))

        target = {
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32) if areas else torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64) if iscrowd else torch.zeros((0,), dtype=torch.int64),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target
