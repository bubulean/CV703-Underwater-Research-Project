'''this script only passes the raw image
we might use it if we have time to compare if passing the raw+enhanced is better than just passing the enhanced image
'''

import os
import argparse
import json
from typing import List, Dict, Any, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torchvision.transforms.functional as TF

from transformers import DetrForObjectDetection, DetrImageProcessor

# ---- our project modules (RQ3 ablations) ----
from src.enhance.enhancer import Enhancer
from src.losses.consistency import feature_l2_consistency
from src.losses.noise_weighting import weight_from_uncertainty


# ----------------------------
# Label / box sanity utilities
# ----------------------------
def labels_are_valid(labels: List[Dict[str, torch.Tensor]]) -> bool:
    # labels: list of dicts with keys like "boxes", "class_labels"
    for t in labels:
        b = t.get("boxes", None)
        if b is not None and b.numel() > 0:
            if not torch.isfinite(b).all().item():
                return False
            # HF DETR expects normalized cx,cy,w,h in [0,1]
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
    """
    Makes HF DETR labels safer:
      - rejects NaN/Inf
      - rejects boxes that look like pixels (max > 1.5)
      - clamps cx,cy,w,h to [0,1] and enforces w,h >= eps
    Returns: (labels_sanitized, ok)
    """
    out: List[Dict[str, torch.Tensor]] = []
    for t in labels:
        t2 = dict(t)
        b = t2.get("boxes", None)

        if b is not None and b.numel() > 0:
            b = b.clone()

            if not torch.isfinite(b).all():
                return labels, False

            # If it looks like pixels (not normalized), skip (can't reliably fix here)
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


# ----------------------------
# COCO dataset for HF DETR
# ----------------------------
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
        self.ann_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for a in coco["annotations"]:
            self.ann_by_img.setdefault(a["image_id"], []).append(a)

        cat_ids = [c["id"] for c in coco.get("categories", [])]
        self.cat_map = {cid: i for i, cid in enumerate(cat_ids)}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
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

            anns.append(
                {
                    "bbox": [x, y, w, h],
                    "category_id": int(self.cat_map[cid]),
                    "area": float(w * h),
                    "iscrowd": int(a.get("iscrowd", 0)),
                }
            )

        target = {"image_id": int(im["id"]), "annotations": anns}
        return image, target


# ----------------------------
# Padding utilities (HF DETR)
# ----------------------------
def _pad_pixel_values_and_mask(pixel_values_list: List[torch.Tensor]):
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


def make_collate_fn(processor: DetrImageProcessor):
    def collate_fn(batch):
        images = [b[0] for b in batch]  # PILs
        targets = [b[1] for b in batch]

        # IMPORTANT: call processor per-image (no padding kwargs)
        enc_list = [
            processor(images=img, annotations=tgt, return_tensors="pt")
            for img, tgt in zip(images, targets)
        ]

        # each enc has pixel_values shape [1,3,H,W] and labels as list-of-dicts length 1
        pixel_values_list = [e["pixel_values"].squeeze(0) for e in enc_list]
        pixel_values, pixel_mask = _pad_pixel_values_and_mask(pixel_values_list)

        # flatten labels
        labels = [e["labels"][0] for e in enc_list]

        return {
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "labels": labels,
            "pil_images": images,  # needed for ablations
        }

    return collate_fn


# ----------------------------
# RQ3 helpers (features + enhancement)
# ----------------------------
def get_features(outputs):
    """
    Prefer encoder features if available; else fallback to logits.
    (Keeps code robust across transformers versions.)
    """
    if hasattr(outputs, "encoder_last_hidden_state") and outputs.encoder_last_hidden_state is not None:
        return outputs.encoder_last_hidden_state
    if hasattr(outputs, "model_output") and hasattr(outputs.model_output, "encoder_last_hidden_state"):
        f = outputs.model_output.encoder_last_hidden_state
        if f is not None:
            return f
    return outputs.logits


def enhance_pil_list(pil_images: List[Image.Image], enhancer: Enhancer) -> List[Image.Image]:
    """
    Runs your enhancer on each PIL image via tensor conversion.
    Assumes enhancer expects floats in [0,1] shaped [B,3,H,W].
    """
    outs: List[Image.Image] = []
    for im in pil_images:
        t = TF.to_tensor(im)  # [3,H,W], float in [0,1]
        t2 = enhancer(t.unsqueeze(0)).squeeze(0)  # [3,H,W]
        t2 = t2.clamp(0, 1)
        outs.append(TF.to_pil_image(t2))
    return outs


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--ann_train", required=True)
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--out", default="checkpoints/detr_hf.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_workers", type=int, default=4)

    # RQ3 ablations
    ap.add_argument("--use_cons", action="store_true")
    ap.add_argument("--use_weighting", action="store_true")
    ap.add_argument("--lambda_cons", type=float, default=0.5)
    ap.add_argument("--weight_mode", type=str, default="exp")
    ap.add_argument("--weight_alpha", type=float, default=2.0)
    ap.add_argument("--enhancer_mode", type=str, default="clahe")

    # HF cache behavior
    ap.add_argument("--local_files_only", action="store_true", help="Load HF weights from local cache only.")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    processor = DetrImageProcessor.from_pretrained(
        "facebook/detr-resnet-50",
        local_files_only=args.local_files_only,
    )

    ds = CocoForHFDetr(args.img_root, args.ann_train)
    dl = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=make_collate_fn(processor),
        pin_memory=torch.cuda.is_available(),
    )

    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=args.num_classes,
        ignore_mismatched_sizes=True,
        local_files_only=args.local_files_only,
    ).to(device)
    model.train()

    param_dicts = [
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" in n and p.requires_grad]},               # lr = args.lr (e.g. 1e-5)
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" not in n and "class_labels_classifier" not in n
                    and p.requires_grad], "lr": args.lr * 10},              # transformer: 1e-4
        {"params": [p for n, p in model.named_parameters()
                    if "class_labels_classifier" in n and p.requires_grad],
        "lr": args.lr * 10},                                               # head: 1e-4
    ]

    # opt = torch.optim.AdamW(param_dicts, lr=1e-5, weight_decay=1e-4)
    opt = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=1e-4)

    enhancer = Enhancer(mode=args.enhancer_mode) if (args.use_cons or args.use_weighting) else None

    skipped = 0
    nan_pred = 0
    bad_labels = 0

    for ep in range(args.epochs):
        pbar = tqdm(dl, desc=f"epoch {ep+1}/{args.epochs}")
        for batch in pbar:
            pixel_values = batch["pixel_values"].to(device)
            pixel_mask = batch["pixel_mask"].to(device)
            labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]

            # basic input sanity
            if pixel_mask.sum().item() == 0:
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue
            if not torch.isfinite(pixel_values).all().item():
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            # label sanity (VERY important)
            labels, ok = sanitize_hf_labels(labels)
            if not ok or (not labels_are_valid(labels)):
                bad_labels += 1
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            # ---- Optional pre-check: forward WITHOUT labels (no loss) ----
            # This helps catch NaN preds early (and avoids GIoU crash path).
        #    with torch.no_grad():
        #        out0 = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        #        if (not torch.isfinite(out0.pred_boxes).all().item()) or (not torch.isfinite(out0.logits).all().item()):
        #            nan_pred += 1
        #            skipped += 1
        #            pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
        #            continue


        # Only do the pre-check after warm-up
            if ep > 0:
                with torch.no_grad():
                    out0 = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
                    if not torch.isfinite(out0.pred_boxes).all() or not torch.isfinite(out0.logits).all():
                        nan_pred += 1; skipped += 1; continue
                

            # ---- DETR supervised loss ----
            try:
                outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
                L_det = outputs.loss
            except ValueError:
                # GIoU crash / NaN crash
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            if not torch.isfinite(L_det).item():
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            L_cons = torch.tensor(0.0, device=device)
            w_mean = torch.tensor(1.0, device=device)

            # ---- RQ3: consistency + weighting via raw/enhanced features ----
            if args.use_cons or args.use_weighting:
                with torch.no_grad():
                    pil_images = batch["pil_images"]
                    pil_images_e = enhance_pil_list(pil_images, enhancer)

                    # processor on enhanced images (no labels needed)
                    enc_e_list = [processor(images=im, return_tensors="pt") for im in pil_images_e]
                    pv_e_list = [e["pixel_values"].squeeze(0) for e in enc_e_list]
                    pixel_values_e, pixel_mask_e = _pad_pixel_values_and_mask(pv_e_list)
                    pixel_values_e = pixel_values_e.to(device)
                    pixel_mask_e = pixel_mask_e.to(device)

                    out_raw = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
                    out_enh = model(pixel_values=pixel_values_e, pixel_mask=pixel_mask_e)

                    fr = get_features(out_raw)
                    fe = get_features(out_enh)

                if args.use_cons:
                    try:
                        L_cons = feature_l2_consistency(fr, fe)
                    except Exception:
                        L_cons = torch.mean((fr - fe) ** 2)

                if args.use_weighting:
                    dims = tuple(range(1, fr.ndim))
                    u = torch.mean((fr - fe) ** 2, dim=dims)  # (B,)
                    w = weight_from_uncertainty(u, mode=args.weight_mode, alpha=args.weight_alpha)
                    w_mean = w.mean()

            # final objective
            L_sup = w_mean * L_det if args.use_weighting else L_det
            loss = L_sup + (args.lambda_cons * L_cons if args.use_cons else 0.0)

            if not torch.isfinite(loss).item():
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            opt.step()

            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "L_det": f"{L_det.item():.4f}",
                    "w": f"{float(w_mean.detach().cpu()):.3f}",
                    "L_cons": f"{float(L_cons.detach().cpu()):.4f}",
                    "skipped": skipped,
                    "nan_pred": nan_pred,
                    "bad_labels": bad_labels,
                }
            )

    print("Total skipped batches:", skipped)
    print("Skipped due to NaN preds:", nan_pred)
    print("Skipped due to bad labels:", bad_labels)

    out_dir = os.path.dirname(args.out)
    if out_dir == "":
        out_dir = "."
    os.makedirs(out_dir, exist_ok=True)

    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    print("Saved HF model+processor to:", out_dir)

    torch.save(model.state_dict(), args.out)
    print("Saved:", args.out)
    print("Total skipped batches:", skipped)


if __name__ == "__main__":
    main()