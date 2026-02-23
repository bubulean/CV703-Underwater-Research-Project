from __future__ import annotations
import json
import os
from typing import Callable, Dict, List, Any, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.utils.box_ops import xyxy_to_xywh

@torch.no_grad()
def default_predict_fn(model, images: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
    """
    Default: assumes torchvision-style detector output per image:
      [{"boxes": (N,4) xyxy, "scores": (N,), "labels": (N,)}]
    """
    model.eval()
    out = model(images)
    return out

def to_coco_results(
    outputs: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert model outputs + targets into COCO results list[dict].
    """
    results = []
    for out, tgt in zip(outputs, targets):
        image_id = int(tgt["image_id"].item()) if torch.is_tensor(tgt["image_id"]) else int(tgt["image_id"][0])
        boxes = out.get("boxes", torch.zeros((0,4))).detach().cpu()
        scores = out.get("scores", torch.zeros((0,))).detach().cpu()
        labels = out.get("labels", torch.zeros((0,), dtype=torch.long)).detach().cpu()

        if boxes.numel() == 0:
            continue

        # COCO expects xywh
        boxes_xywh = xyxy_to_xywh(boxes).numpy()

        for b, s, c in zip(boxes_xywh, scores.numpy(), labels.numpy()):
            results.append({
                "image_id": image_id,
                "category_id": int(c),
                "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                "score": float(s),
            })
    return results

def evaluate_coco(
    ann_file: str,
    dataloader: DataLoader,
    model,
    predict_fn: Callable = default_predict_fn,
    iou_type: str = "bbox",
    max_images: int | None = None,
    results_json_path: str | None = None,
) -> Dict[str, float]:
    """
    Runs COCOeval and returns summary metrics.
    """
    coco_gt = COCO(ann_file)
    all_results: List[Dict[str, Any]] = []

    seen = 0
    for images, targets in tqdm(dataloader, desc="COCO eval"):
        images = images.to(next(model.parameters()).device) if hasattr(model, "parameters") else images.cuda()
        outputs = predict_fn(model, images)
        all_results.extend(to_coco_results(outputs, targets))
        seen += len(targets)
        if max_images is not None and seen >= max_images:
            break

    if results_json_path:
        os.makedirs(os.path.dirname(results_json_path), exist_ok=True)
        with open(results_json_path, "w") as f:
            json.dump(all_results, f)

    if len(all_results) == 0:
        return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0}

    coco_dt = coco_gt.loadRes(all_results)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # stats: [0]=AP@[.5:.95], [1]=AP@.5, [2]=AP@.75, [3]=AP_small, [4]=AP_medium, [5]=AP_large, ...
    return {
        "mAP": float(coco_eval.stats[0]),
        "AP50": float(coco_eval.stats[1]),
        "AP75": float(coco_eval.stats[2]),
        "AP_small": float(coco_eval.stats[3]),
        "AP_medium": float(coco_eval.stats[4]),
        "AP_large": float(coco_eval.stats[5]),
    }
