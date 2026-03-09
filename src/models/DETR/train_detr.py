import os, argparse, json
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import DetrForObjectDetection, DetrImageProcessor

def labels_are_valid(labels):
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


def _pad_pixel_values_and_mask(pixel_values_list: list[torch.Tensor]):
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
        images = [b[0] for b in batch]
        targets = [b[1] for b in batch]

        # IMPORTANT: call processor per-image (no padding kwargs)
        # This keeps it compatible with your transformers version.
        enc_list = [
            processor(images=img, annotations=tgt, return_tensors="pt")
            for img, tgt in zip(images, targets)
        ]

        # each enc has pixel_values shape [1,3,H,W] and labels as list-of-dicts length 1
        pixel_values_list = [e["pixel_values"].squeeze(0) for e in enc_list]
        pixel_values, pixel_mask = _pad_pixel_values_and_mask(pixel_values_list)

        # flatten labels
        labels = [e["labels"][0] for e in enc_list]

        return {"pixel_values": pixel_values, "pixel_mask": pixel_mask, "labels": labels}
    return collate_fn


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
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", local_files_only=True)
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
        local_files_only=True
    ).to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    skipped = 0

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
            if not labels_are_valid(labels):
                bad_labels += 1
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            # ---- Step 1: forward WITHOUT labels (no loss) ----
            with torch.no_grad():
                out = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
                if (not torch.isfinite(out.pred_boxes).all().item()) or (not torch.isfinite(out.logits).all().item()):
                    nan_pred += 1
                    skipped += 1
                    pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                    continue

            # ---- Step 2: forward WITH labels (compute loss) ----
            try:
                outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
                loss = outputs.loss
            except ValueError as e:
                # GIoU crash / NaN crash
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            if not torch.isfinite(loss).item():
                skipped += 1
                pbar.set_postfix({"skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})
                continue

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            opt.step()

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "skipped": skipped, "nan_pred": nan_pred, "bad_labels": bad_labels})

    print("Total skipped batches:", skipped)
    print("Skipped due to NaN preds:", nan_pred)
    print("Skipped due to bad labels:", bad_labels)

    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    print("Saved HF model+processor to:", out_dir)
    torch.save(model.state_dict(), args.out)
    print("Saved:", args.out)
    print("Total skipped batches:", skipped)


if __name__ == "__main__":
    main()