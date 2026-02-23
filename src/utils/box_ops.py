from __future__ import annotations
import torch

def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: (...,4) in [x,y,w,h]
    returns: (...,4) in [x1,y1,x2,y2]
    """
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x, y, x + w, y + h], dim=-1)

def xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    boxes: (...,4) in [x1,y1,x2,y2]
    returns: (...,4) in [x,y,w,h]
    """
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([x1, y1, (x2 - x1).clamp_min(0), (y2 - y1).clamp_min(0)], dim=-1)

def box_area_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)

def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    a: (N,4), b: (M,4) in xyxy
    returns IoU: (N,M)
    """
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), device=a.device, dtype=torch.float32)

    area_a = box_area_xyxy(a)  # (N,)
    area_b = box_area_xyxy(b)  # (M,)

    lt = torch.max(a[:, None, :2], b[None, :, :2])  # (N,M,2)
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])  # (N,M,2)
    wh = (rb - lt).clamp_min(0)                     # (N,M,2)
    inter = wh[..., 0] * wh[..., 1]                 # (N,M)

    union = area_a[:, None] + area_b[None, :] - inter + 1e-8
    return inter / union

def nms_xyxy(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.5) -> torch.Tensor:
    """
    Simple NMS for quick debugging (torchvision.ops.nms is preferred if available).
    boxes: (N,4), scores: (N,)
    returns: indices kept
    """
    try:
        from torchvision.ops import nms
        return nms(boxes, scores, iou_thresh)
    except Exception:
        # fallback pure PyTorch
        keep = []
        idx = scores.argsort(descending=True)
        while idx.numel() > 0:
            i = idx[0].item()
            keep.append(i)
            if idx.numel() == 1:
                break
            ious = box_iou_xyxy(boxes[i].unsqueeze(0), boxes[idx[1:]]).squeeze(0)
            idx = idx[1:][ious <= iou_thresh]
        return torch.tensor(keep, device=boxes.device, dtype=torch.long)
