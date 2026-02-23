from __future__ import annotations
import torch
import torch.nn.functional as F

def feature_l2_consistency(f: torch.Tensor, fe: torch.Tensor) -> torch.Tensor:
    """
    Simple L2 consistency on feature maps. Assumes same shape.
    """
    return F.mse_loss(f, fe)

def kl_consistency(p_logit: torch.Tensor, pe_logit: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """
    KL(softmax(p)||softmax(pe)) averaged. Useful if you have aligned logits.
    """
    p = F.log_softmax(p_logit / temp, dim=-1)
    q = F.softmax(pe_logit / temp, dim=-1)
    return F.kl_div(p, q, reduction="batchmean")
