from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def tensor_to_rgb(img: torch.Tensor) -> np.ndarray:
    """
    img: (C,H,W) float tensor (ideally in [0,1], may be normalized)
    returns uint8 RGB HxWx3 for plotting
    """
    x = img.detach().cpu()
    if x.shape[0] == 3:
        pass
    else:
        raise ValueError("Expected 3-channel image")

    # If normalized, try to unnormalize heuristically (ImageNet stats)
    if x.min() < 0.0 or x.max() > 1.0:
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
        x = (x * std) + mean

    x = x.clamp(0,1)
    x = (x.permute(1,2,0).numpy() * 255).astype(np.uint8)
    return x

def draw_xyxy(ax, boxes: np.ndarray, labels: Optional[List[str]] = None,
              scores: Optional[np.ndarray] = None, color: str = "lime", lw: int = 2):
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = b
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                 linewidth=lw, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        text = None
        if labels is not None:
            text = labels[i]
        if scores is not None:
            s = float(scores[i])
            text = f"{text} {s:.2f}" if text else f"{s:.2f}"
        if text:
            ax.text(x1, y1, text, fontsize=9, color=color,
                    bbox=dict(facecolor="black", alpha=0.35, pad=1, edgecolor="none"))

def show_image_with_gt(img: torch.Tensor, target: Dict, cat_id_to_name: Optional[Dict[int,str]] = None,
                       title: str = "GT"):
    rgb = tensor_to_rgb(img)
    boxes = target["boxes"].detach().cpu().numpy() if "boxes" in target else np.zeros((0,4))
    labels = target["labels"].detach().cpu().numpy().tolist() if "labels" in target else []

    label_strs = None
    if cat_id_to_name is not None:
        label_strs = [cat_id_to_name.get(int(c), str(c)) for c in labels]
    else:
        label_strs = [str(c) for c in labels]

    fig, ax = plt.subplots(figsize=(8,6))
    ax.imshow(rgb)
    draw_xyxy(ax, boxes, labels=label_strs, color="lime")
    ax.set_title(title)
    ax.axis("off")
    plt.show()

def show_raw_enhanced_pair(raw: torch.Tensor, enh: torch.Tensor, title: str = "Raw vs Enhanced"):
    r = tensor_to_rgb(raw)
    e = tensor_to_rgb(enh)
    fig, axes = plt.subplots(1,2, figsize=(12,5))
    axes[0].imshow(r); axes[0].set_title("Raw"); axes[0].axis("off")
    axes[1].imshow(e); axes[1].set_title("Enhanced"); axes[1].axis("off")
    fig.suptitle(title)
    plt.show()
