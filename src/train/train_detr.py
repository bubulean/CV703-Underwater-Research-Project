from __future__ import annotations
import os
import yaml
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.seed import set_seed
from src.utils.device import get_device
from src.data.coco_like import CocoLikeDetection
from src.data.transforms import make_transforms
from src.enhance.enhancer import Enhancer
from src.models.detr_torchvision import DetrTorchvision
from src.losses.consistency import feature_l2_consistency
from src.losses.noise_weighting import query_entropy, disagreement_l2, weight_from_uncertainty

def collate_fn(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]  # torchvision DETR expects list[dict]
    return images, targets

def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main(cfg_path: str = "configs/detr_train.yaml"):
    cfg = load_cfg(cfg_path)
    set_seed(cfg.get("seed", 42))
    device = get_device()

    # Data
    tfm = make_transforms(tuple(cfg["data"]["image_size"]))
    train_ds = CocoLikeDetection(cfg["data"]["train_img_root"], cfg["data"]["train_ann"], transforms=tfm)
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                              num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn)

    # Model
    model = DetrTorchvision(num_classes=cfg["model"]["num_classes"], pretrained=cfg["model"].get("pretrained", True)).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    enhancer = Enhancer(mode=cfg["enhance"]["mode"])
    lam = cfg["loss"]["lambda_cons"]
    w_mode = cfg["loss"]["weight_mode"]
    alpha = cfg["loss"]["weight_alpha"]

    for epoch in range(cfg["train"]["epochs"]):
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg['train']['epochs']}")
        running = {"sup": 0.0, "cons": 0.0, "total": 0.0}

        for images, targets in pbar:
            images = images.to(device)

            # --- forward raw ---
            out_raw, feat_raw = model.forward_with_features(images)

            # --- enhanced view ---
            images_e = enhancer(images)
            out_e, feat_e = model.forward_with_features(images_e)

            # --- supervised loss (torchvision DETR returns detections by default; to get loss you may need targets) ---
            # Many torchvision detection models compute losses when targets are provided.
            # If your version supports it, do:
            # out_raw = model.model(images, targets)  -> returns dict of losses
            # For scaffold, we approximate a supervised signal by using DETR's built-in loss path.
            try:
                loss_dict = model.model(images, targets)  # type: ignore[attr-defined]
                # sum all detection losses as L_det
                L_det = sum(v for v in loss_dict.values())
                logits = None
            except Exception:
                # Fallback: no supervised loss available in your torchvision version
                # You must adapt this part (e.g., use official DETR training code or a known repo).
                # We'll still allow consistency to run.
                L_det = torch.tensor(0.0, device=device)
                logits = out_raw.get("pred_logits", None)

            # --- noise-aware weight ---
            # If we have logits, compute uncertainty; else default weight=1
            if logits is None:
                logits = out_raw.get("pred_logits", None)

            if logits is not None:
                u_ent = query_entropy(logits)               # (B,)
                # Optionally add disagreement term between raw/enhanced logits
                logits_e = out_e.get("pred_logits", None)
                if logits_e is not None:
                    u_dis = disagreement_l2(logits, logits_e)
                    u = 0.5 * u_ent + 0.5 * u_dis
                else:
                    u = u_ent
                w = weight_from_uncertainty(u, mode=w_mode, alpha=alpha)  # (B,)
                w_mean = w.mean()
            else:
                w_mean = torch.tensor(1.0, device=device)

            L_sup = w_mean * L_det

            # --- consistency loss ---
            # Feature-based consistency (simple starter)
            L_cons = feature_l2_consistency(feat_raw, feat_e)

            loss = L_sup + lam * L_cons

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), max_norm=cfg["train"]["grad_clip"])
            opt.step()

            running["sup"] += float(L_sup.detach().cpu())
            running["cons"] += float(L_cons.detach().cpu())
            running["total"] += float(loss.detach().cpu())

            pbar.set_postfix({
                "L_sup": running["sup"] / (pbar.n + 1),
                "L_cons": running["cons"] / (pbar.n + 1),
                "L": running["total"] / (pbar.n + 1),
            })

        # TODO: save checkpoint
        os.makedirs(cfg["train"]["ckpt_dir"], exist_ok=True)
        ckpt_path = os.path.join(cfg["train"]["ckpt_dir"], f"detr_epoch{epoch+1}.pt")
        torch.save({"epoch": epoch+1, "model": model.model.state_dict(), "opt": opt.state_dict()}, ckpt_path)
        print(f"Saved {ckpt_path}")

if __name__ == "__main__":
    main()
