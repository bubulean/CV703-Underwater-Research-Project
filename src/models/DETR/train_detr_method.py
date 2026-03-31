'''this script passes the raw + enhanced image'''

import os
import json
import argparse
from typing import List, Dict, Any, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image

from transformers import DetrForObjectDetection, DetrImageProcessor

# our modules
from src.enhance.enhancer import Enhancer
from src.losses.consistency import feature_l2_consistency
from src.losses.noise_weighting import weight_from_uncertainty


# -------------------------
# BUG 7 FIX: label sanity utilities (copied from train_detr.py)
# train_detr_method.py was missing these, risking NaN/GIoU crashes
# -------------------------
def labels_are_valid(labels: List[Dict[str, torch.Tensor]]) -> bool:
    for t in labels:
        b = t.get("boxes", None)
        if b is not None and b.numel() > 0:
            if not torch.isfinite(b).all().item():
                return False
            if (b < 0).any().item() or (b > 1).any().item():
                return False
            if (b[:, 2:] <= 0).any().item():
                return False
        c = t.get("class_labels", None)
        if c is not None and c.numel() > 0:
            if not torch.isfinite(c.float()).all().item():
                return False
            if (c < 0).any().item():
                return False
    return True


def sanitize_hf_labels(
    labels: List[Dict[str, torch.Tensor]],
    eps: float = 1e-6,
) -> Tuple[List[Dict[str, torch.Tensor]], bool]:
    out: List[Dict[str, torch.Tensor]] = []
    for t in labels:
        t2 = dict(t)
        b = t2.get("boxes", None)
        if b is not None and b.numel() > 0:
            b = b.clone()
            if not torch.isfinite(b).all():
                return labels, False
            if b.max().item() > 1.5:
                return labels, False
            b = b.clamp(0.0, 1.0)
            b[:, 2] = torch.clamp(b[:, 2], min=eps, max=1.0)
            b[:, 3] = torch.clamp(b[:, 3], min=eps, max=1.0)
            b[:, 0] = b[:, 0].clamp(0.0, 1.0)
            b[:, 1] = b[:, 1].clamp(0.0, 1.0)
            t2["boxes"] = b
        c = t2.get("class_labels", None)
        if c is not None and c.numel() > 0:
            if not torch.isfinite(c.float()).all():
                return labels, False
            if (c < 0).any():
                return labels, False
        out.append(t2)
    return out, True





# -------------------------
# Dataset (COCO -> HF DETR)
# -------------------------
class CocoForHFDetr(Dataset):
    """
    Returns (PIL_image, target_dict) where target_dict is COCO style:
      {"image_id": int, "annotations": [{"bbox":[x,y,w,h], "category_id": int, ...}, ...]}
    Remaps COCO category_id -> contiguous 0..K-1 to match num_labels.
    """
    def __init__(self, img_root: str, ann_file: str):
        self.img_root = img_root
        with open(ann_file, "r") as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.ann_by_img = {}
        for a in coco["annotations"]:
            self.ann_by_img.setdefault(a["image_id"], []).append(a)

        cat_ids = [c["id"] for c in coco.get("categories", [])]
        self.cat_map = {cid: i for i, cid in enumerate(cat_ids)}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        im = self.images[idx]
        img_path = os.path.join(self.img_root, im["file_name"])
        image = Image.open(img_path).convert("RGB")
        W, H = image.size

        anns = []
        for a in self.ann_by_img.get(im["id"], []):
            cid = a["category_id"]
            if cid not in self.cat_map:
                continue

            x, y, w, h = a["bbox"]

            x = float(max(x, 0.0))
            y = float(max(y, 0.0))
            w = float(max(w, 0.0))
            h = float(max(h, 0.0))

            # clamp to bounds
            if x + w > W:
                w = float(max(0.0, W - x))
            if y + h > H:
                h = float(max(0.0, H - y))
            if w == 0.0 or h == 0.0:
                continue

            anns.append({
                "bbox": [x, y, w, h],
                "category_id": int(self.cat_map[cid]),
                "area": float(w * h),
                "iscrowd": int(a.get("iscrowd", 0)),
            })

        target = {"image_id": int(im["id"]), "annotations": anns}
        return image, target


def _pad_pixel_values_and_mask(pixel_values_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    pixel_values_list: list of tensors [3, Hi, Wi] (already normalized by processor)
    Returns:
      pixel_values: [B, 3, Hmax, Wmax]
      pixel_mask:   [B, Hmax, Wmax] with 1 for real pixels, 0 for padding
    """
    b = len(pixel_values_list)
    c = pixel_values_list[0].shape[0]
    h_max = max(t.shape[1] for t in pixel_values_list)
    w_max = max(t.shape[2] for t in pixel_values_list)

    pixel_values = pixel_values_list[0].new_zeros((b, c, h_max, w_max))
    pixel_mask = torch.zeros((b, h_max, w_max), dtype=torch.long)

    for i, t in enumerate(pixel_values_list):
        _, h, w = t.shape
        pixel_values[i, :, :h, :w] = t
        pixel_mask[i, :h, :w] = 1

    return pixel_values, pixel_mask


def make_collate_fn(processor: DetrImageProcessor, enhancer: Enhancer):
    """
    Produces BOTH raw and enhanced batches:
      - raw_pixel_values/raw_pixel_mask + labels
      - enh_pixel_values/enh_pixel_mask (no labels needed; used for consistency/weighting)
    """
    def collate_fn(batch):
        images = [b[0] for b in batch]   # PIL
        targets = [b[1] for b in batch]  # coco targets

        # ---- raw encodings (per-image, no padding kwargs) ----
        raw_enc_list = [
            processor(images=img, annotations=tgt, return_tensors="pt")
            for img, tgt in zip(images, targets)
        ]
        raw_pixel_values_list = [e["pixel_values"].squeeze(0) for e in raw_enc_list]
        raw_pixel_values, raw_pixel_mask = _pad_pixel_values_and_mask(raw_pixel_values_list)
        labels = [e["labels"][0] for e in raw_enc_list]

        # ---- enhanced images (Enhancer expects [0,1] floats, NOT normalized) ----
        # Convert PIL -> float tensor [0,1] using torchvision (avoids deprecated TypedStorage),
        # run enhancer, convert back to PIL, then pass through processor for DETR normalization.
        import torchvision.transforms.functional as TF
        enh_images = []
        for img in images:
            x = TF.to_tensor(img.convert("RGB")).unsqueeze(0)  # [1,3,H,W] in [0,1]
            with torch.no_grad():
                y = enhancer(x).clamp(0.0, 1.0).squeeze(0)    # [3,H,W]
            enh_images.append(TF.to_pil_image(y))

        enh_enc_list = [
            processor(images=img, return_tensors="pt")
            for img in enh_images
        ]
        enh_pixel_values_list = [e["pixel_values"].squeeze(0) for e in enh_enc_list]
        enh_pixel_values, enh_pixel_mask = _pad_pixel_values_and_mask(enh_pixel_values_list)

        return {
            "raw_pixel_values": raw_pixel_values,
            "raw_pixel_mask": raw_pixel_mask,
            "labels": labels,
            "enh_pixel_values": enh_pixel_values,
            "enh_pixel_mask": enh_pixel_mask,
        }

    return collate_fn


# -------------------------
# Helpers (robust backbone feature fetch)
# -------------------------
def backbone_last_feature(model: DetrForObjectDetection, pixel_values: torch.Tensor, pixel_mask: torch.Tensor) -> torch.Tensor:
    """
    Returns a [B,C,H,W] feature map from HF DETR backbone (last stage).

    Handles all known transformers output shapes:
      - transformers <=4.25 : out.feature_maps is a list of Tensors [B,C,H,W]
      - transformers  4.26+ : out is a tuple of (feature_map_list, position_embedding_list)
                              where feature_map_list is a list of [B,C,H,W] Tensors
      - some builds         : out.last_hidden_state is [B, H*W, C] (encoder hidden state)

    Falls back to encoder_last_hidden_state reshaped to [B,C,H,W] when backbone
    output cannot be parsed — this is always available from the full model forward pass.
    """
    backbone = model.model.backbone
    out = backbone(pixel_values, pixel_mask)

    # Pattern 1: named attribute .feature_maps (transformers <= 4.25)
    if hasattr(out, "feature_maps") and out.feature_maps is not None:
        fmaps = out.feature_maps
        if isinstance(fmaps, (list, tuple)) and len(fmaps) > 0:
            f = fmaps[-1]
            if isinstance(f, torch.Tensor) and f.dim() == 4:
                return f

    # Pattern 2: tuple/list of (feature_maps, position_embeddings)
    # Each element is itself a list; feature_maps = out[0]
    if isinstance(out, (list, tuple)) and len(out) >= 1:
        first = out[0]
        # sub-list / sub-tuple of feature tensors
        if isinstance(first, (list, tuple)) and len(first) > 0:
            f = first[-1]
            if isinstance(f, torch.Tensor) and f.dim() == 4:
                return f
        # flat list of tensors (older style)
        if isinstance(first, torch.Tensor) and first.dim() == 4:
            return out[-1] if isinstance(out[-1], torch.Tensor) else first

    # Pattern 3: object with integer-keyed attributes (OrderedDict-like)
    for key in ["0", 0]:
        try:
            val = out[key]
            if isinstance(val, torch.Tensor) and val.dim() == 4:
                # last item in the mapping
                last = list(out.values())[-1] if hasattr(out, "values") else val
                return last if isinstance(last, torch.Tensor) and last.dim() == 4 else val
        except (KeyError, TypeError, IndexError):
            pass

    # Pattern 4: last_hidden_state [B, seq, C] -> reshape to [B, C, H, W]
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        h = out.last_hidden_state  # [B, H*W, C]
        if h.dim() == 3:
            B, L, C = h.shape
            S = int(L ** 0.5)
            if S * S == L:
                return h.permute(0, 2, 1).reshape(B, C, S, S)

    # Ultimate fallback: run full model forward (no labels) and use encoder output.
    # This is always available and avoids the backbone API entirely.
    with torch.no_grad():
        full_out = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
    if hasattr(full_out, "encoder_last_hidden_state") and full_out.encoder_last_hidden_state is not None:
        h = full_out.encoder_last_hidden_state  # [B, H*W, C]
        if h.dim() == 3:
            B, L, C = h.shape
            S = int(L ** 0.5)
            if S * S == L:
                return h.permute(0, 2, 1).reshape(B, C, S, S)
            # Non-square sequence: use as-is transposed [B, C, L]
            return h.permute(0, 2, 1).unsqueeze(-1)

    raise RuntimeError(
        "backbone_last_feature: could not extract feature maps from this transformers version. "
        f"Backbone output type: {type(out)}, attrs: {[a for a in dir(out) if not a.startswith('_')]}"
    )


def labels_to_device(labels: List[Dict[str, torch.Tensor]], device: torch.device) -> List[Dict[str, torch.Tensor]]:
    out = []
    for t in labels:
        out.append({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()})
    return out


# -------------------------
# Train one variant
# -------------------------
def train_one_variant(
    img_root: str,
    ann_train: str,
    num_classes: int,
    out_dir: str,
    variant: str,
    epochs: int,
    batch: int,
    lr: float,
    device: str,
    num_workers: int,
    enhancer_mode: str,
    lambda_cons: float,
    weight_mode: str,
    weight_alpha: float,
    grad_clip: float,
):
    use_cons = variant in ("cons_only", "full")
    use_weighting = variant in ("weight_only", "full")

    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", local_files_only=True)
    enhancer = Enhancer(mode=enhancer_mode)

    ds = CocoForHFDetr(img_root, ann_train)
    dl = DataLoader(
        ds,
        batch_size=batch,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=make_collate_fn(processor, enhancer),
        pin_memory=torch.cuda.is_available(),
    )

    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
        local_files_only=True
    ).to(dev)
    model.train()

    param_dicts = [
    {"params": [p for n, p in model.named_parameters()
                if "backbone" in n and p.requires_grad]},
    {"params": [p for n, p in model.named_parameters()
                if "backbone" not in n and "class_labels_classifier" not in n
                and p.requires_grad], "lr": lr * 10},
    {"params": [p for n, p in model.named_parameters()
                if "class_labels_classifier" in n and p.requires_grad], "lr": lr * 10},
    ]
    opt = torch.optim.AdamW(param_dicts, lr=lr, weight_decay=1e-4)

    os.makedirs(out_dir, exist_ok=True)

    for ep in range(epochs):
        pbar = tqdm(dl, desc=f"{variant} epoch {ep+1}/{epochs}")
        for batch_dict in pbar:
            raw_pixel_values = batch_dict["raw_pixel_values"].to(dev, non_blocking=True)
            raw_pixel_mask = batch_dict["raw_pixel_mask"].to(dev, non_blocking=True)
            enh_pixel_values = batch_dict["enh_pixel_values"].to(dev, non_blocking=True)
            enh_pixel_mask = batch_dict["enh_pixel_mask"].to(dev, non_blocking=True)
            labels = labels_to_device(batch_dict["labels"], dev)

            # ---- DETR supervised loss (raw) ----
        #    outputs = model(pixel_values=raw_pixel_values, pixel_mask=raw_pixel_mask, labels=labels)
        #    L_det = outputs.loss


            # BUG 7 FIX: label sanity check before forward pass
            labels, ok = sanitize_hf_labels(labels)
            if not ok or not labels_are_valid(labels):
                pbar.set_postfix({"skipped": "bad_labels"})
                continue

            # ---- DETR supervised loss (raw) ----
            try:
                outputs = model(pixel_values=raw_pixel_values, pixel_mask=raw_pixel_mask, labels=labels)
                L_det = outputs.loss
            except ValueError:
                pbar.set_postfix({"skipped": "giou_crash"})
                continue

            if not torch.isfinite(L_det).item():
                pbar.set_postfix({"skipped": "nan_loss"})
                continue

            # ---- Consistency + weighting use raw vs enhanced backbone features ----
            L_cons = torch.tensor(0.0, device=dev)
            w_mean = torch.tensor(1.0, device=dev)

            if use_cons or use_weighting:
                # Reuse encoder features already computed in the supervised forward pass
                # instead of re-running the backbone (Bug 8 fix)
                if hasattr(outputs, "encoder_last_hidden_state") and outputs.encoder_last_hidden_state is not None:
                    fr = outputs.encoder_last_hidden_state
                else:
                    fr = backbone_last_feature(model, raw_pixel_values, raw_pixel_mask)

                with torch.no_grad():
                    out_enh = model(pixel_values=enh_pixel_values, pixel_mask=enh_pixel_mask)
                if hasattr(out_enh, "encoder_last_hidden_state") and out_enh.encoder_last_hidden_state is not None:
                    fe = out_enh.encoder_last_hidden_state
                else:
                    fe = backbone_last_feature(model, enh_pixel_values, enh_pixel_mask)

                if use_cons:
                    L_cons = feature_l2_consistency(fr, fe)

                if use_weighting:
                    # per-sample uncertainty proxy from feature difference
                    u = torch.mean((fr - fe) ** 2, dim=(1, 2, 3))  # (B,)
                    w = weight_from_uncertainty(u, mode=weight_mode, alpha=weight_alpha)
                    w_mean = w.mean()

            L_sup = (w_mean * L_det) if use_weighting else L_det
            loss = L_sup + (lambda_cons * L_cons if use_cons else 0.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            opt.step()

            pbar.set_postfix({
                "L_det": float(L_det.detach().cpu()),
                "w": float(w_mean.detach().cpu()),
                "L_cons": float(L_cons.detach().cpu()),
                "loss": float(loss.detach().cpu()),
            })

    # Save full HF format
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)

    # Also save a .pt for convenience
    torch.save(model.state_dict(), os.path.join(out_dir, "pytorch_model_state_dict.pt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--ann_train", required=True)
    ap.add_argument("--num_classes", type=int, required=True)

    ap.add_argument("--out_root", required=True, help="Root folder where variant subfolders will be created")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--enhancer_mode", default="clahe")
    ap.add_argument("--lambda_cons", type=float, default=0.5)
    ap.add_argument("--weight_mode", default="exp")
    ap.add_argument("--weight_alpha", type=float, default=2.0)
    ap.add_argument("--grad_clip", type=float, default=0.1)

    ap.add_argument(
        "--variants",
        default="baseline,cons_only,weight_only,full",
        help="Comma-separated: baseline,cons_only,weight_only,full",
    )

    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    os.makedirs(args.out_root, exist_ok=True)

    for v in variants:
        out_dir = os.path.join(args.out_root, f"detr_method_{v}")
        train_one_variant(
            img_root=args.img_root,
            ann_train=args.ann_train,
            num_classes=args.num_classes,
            out_dir=out_dir,
            variant=v,
            epochs=args.epochs,
            batch=args.batch,
            lr=args.lr,
            device=args.device,
            num_workers=args.num_workers,
            enhancer_mode=args.enhancer_mode,
            lambda_cons=args.lambda_cons,
            weight_mode=args.weight_mode,
            weight_alpha=args.weight_alpha,
            grad_clip=args.grad_clip,
        )

    # write manifest for convenience
    manifest = {v: os.path.join(args.out_root, f"detr_method_{v}") for v in variants}
    with open(os.path.join(args.out_root, "manifest_method.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Saved manifest:", os.path.join(args.out_root, "manifest_method.json"))


if __name__ == "__main__":
    main()