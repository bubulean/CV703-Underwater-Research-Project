#!/usr/bin/env python3
import os
import json
import argparse
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import DetrImageProcessor, DetrForObjectDetection


def load_idx_to_name(out_dir: str):
    p = Path(out_dir) / "idx_to_name.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--gt_coco", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.1)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # Load model+processor from a directory (preferred) OR a .pt state_dict
    if os.path.isdir(args.weights):
        processor = DetrImageProcessor.from_pretrained(args.weights, local_files_only=True)
        model = DetrForObjectDetection.from_pretrained(
            args.weights,
            num_labels=args.num_classes,
            ignore_mismatched_sizes=True,
            local_files_only=True
        ).to(device).eval()
    else:
        # fallback: use base processor/model then load state_dict
        processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", local_files_only=True)
        model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=args.num_classes,
            ignore_mismatched_sizes=True,
            local_files_only=True
        ).to(device).eval()
        sd = torch.load(args.weights, map_location="cpu")
        model.load_state_dict(sd, strict=False)

    coco = COCO(args.gt_coco)
    img_ids = coco.getImgIds()

    results = []
    for img_id in img_ids:
        info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(args.img_root, info["file_name"])
        image = Image.open(img_path).convert("RGB")

        enc = processor(images=image, return_tensors="pt")
        pixel_values = enc["pixel_values"].to(device)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)

        # original image size (H, W)
        target_sizes = torch.tensor([[image.size[1], image.size[0]]], device=device)
        processed = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=args.threshold)[0]

        boxes = processed["boxes"].detach().cpu().tolist()   # xyxy
        scores = processed["scores"].detach().cpu().tolist()
        labels = processed["labels"].detach().cpu().tolist()

        for box, score, lab in zip(boxes, scores, labels):
            x0, y0, x1, y1 = box
            w = max(0.0, x1 - x0)
            h = max(0.0, y1 - y0)
            if w <= 0 or h <= 0:
                continue
            results.append({
                "image_id": int(img_id),
                "category_id": int(lab),   # assumes GT is already remapped to 0..K-1 for shared-class eval
                "bbox": [float(x0), float(y0), float(w), float(h)],
                "score": float(score),
            })

    out_json = os.path.join(args.out_dir, "preds.json")
    with open(out_json, "w") as f:
        json.dump(results, f)

    # Evaluate
    coco_dt = coco.loadRes(out_json) if len(results) > 0 else coco.loadRes([])
    ev = COCOeval(coco, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    # Save metrics
    metrics = {
        "AP@[.5:.95]": float(ev.stats[0]),
        "AP@0.5": float(ev.stats[1]),
        "AP@0.75": float(ev.stats[2]),
        "AR@1": float(ev.stats[6]),
        "AR@10": float(ev.stats[7]),
        "AR@100": float(ev.stats[8]),
        "n_images": int(len(img_ids)),
        "n_preds": int(len(results)),
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", out_json)
    print("Saved:", os.path.join(args.out_dir, "metrics.json"))

    idx_to_name = load_idx_to_name(args.out_dir)
    if idx_to_name:
        print("idx_to_name.json found (labels are human-readable in your notebook).")


if __name__ == "__main__":
    main()