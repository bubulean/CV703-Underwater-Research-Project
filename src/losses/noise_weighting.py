from __future__ import annotations
import torch
import torch.nn.functional as F

def query_entropy(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: (B, Q, C) DETR class logits.
    returns: (B,) average entropy over queries.
    """
    probs = F.softmax(logits, dim=-1).clamp_min(1e-8)
    ent = -(probs * probs.log()).sum(dim=-1)  # (B,Q)
    return ent.mean(dim=-1)  # (B,)

def disagreement_l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    a,b: (B,Q,C) or similar. Returns (B,) mean squared disagreement.
    """
    return ((a - b) ** 2).mean(dim=tuple(range(1, a.dim())))

def weight_from_uncertainty(u: torch.Tensor, mode: str = "exp", alpha: float = 2.0) -> torch.Tensor:
    """
    Convert uncertainty u (B,) into weights w (B,).
    Higher u => lower w.
    """
    u = u.detach()
    if mode == "exp":
        # w = exp(-alpha * u_norm)
        u_norm = (u - u.min()) / (u.max() - u.min() + 1e-8)
        w = torch.exp(-alpha * u_norm)
        return w
    if mode == "linear":
        u_norm = (u - u.min()) / (u.max() - u.min() + 1e-8)
        return (1.0 - u_norm).clamp(0.1, 1.0)
    raise ValueError(f"Unknown mode {mode}")
