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

# -----------------------------------------------------------------------
# BUG 1 FIX: remap GT category_ids from 1-indexed COCO to 0-indexed
# so they match what the model outputs (model outputs 0..K-1 but
# the raw COCO json has category_ids 1..K).
# This mirrors exactly what eval_yolo_shared_classes.py does with
# its make_shared_gt() function.
# -----------------------------------------------------------------------
def remap_gt_to_zero_indexed(in_json: str, out_json: str) -> str:
    with open(in_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
 
    cats = coco.get("categories", [])
    # Build mapping: original category_id -> new 0-indexed id
    # based on the order they appear in categories[]
    old_to_new = {c["id"]: i for i, c in enumerate(cats)}
 
    # Remap categories list
    new_cats = [{"id": old_to_new[c["id"]], "name": c["name"]} for c in cats]
 
    # Remap annotations
    new_anns = []
    for a in coco.get("annotations", []):
        a2 = dict(a)
        a2["category_id"] = old_to_new[a["category_id"]]
        new_anns.append(a2)
 
    out = dict(coco)
    out["categories"] = new_cats
    out["annotations"] = new_anns
 
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f)
 
    return out_json
# -----------------------------------------------------------------------

# -----------------------------------------------------------------------
# BUG 5 FIX: filter GT and predictions to the 4 shared classes only.
# When evaluating cross-domain (e.g. DETR trained on RUOD-10 classes
# tested on DUO), predictions for non-shared classes pile up as false
# positives and destroy mAP. This mirrors make_shared_gt() in
# eval_yolo_shared_classes.py.
# Pass shared_names=None to skip filtering (in-domain eval).
# -----------------------------------------------------------------------
SHARED = ["holothurian", "echinus", "scallop", "starfish"]
 
def filter_to_shared_classes(in_json: str, out_json: str,
                              shared_names: list = None) -> str:
    if shared_names is None:
        shared_names = SHARED
 
    with open(in_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
 
    # Keep only categories whose name is in shared_names
    id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    kept_cat_ids = {c["id"] for c in coco["categories"] if c["name"] in shared_names}
 
    # Remap kept category ids to 0-indexed in shared_names order
    name_to_new_id = {n: i for i, n in enumerate(shared_names)}
 
    new_cats = [{"id": name_to_new_id[n], "name": n} for n in shared_names]
 
    kept_img_ids = set()
    new_anns = []
    for a in coco.get("annotations", []):
        if a["category_id"] not in kept_cat_ids:
            continue
        a2 = dict(a)
        a2["category_id"] = name_to_new_id[id_to_name[a["category_id"]]]
        new_anns.append(a2)
        kept_img_ids.add(a["image_id"])
 
    new_imgs = [im for im in coco["images"] if im["id"] in kept_img_ids]
 
    out = dict(coco)
    out["images"] = new_imgs
    out["annotations"] = new_anns
    out["categories"] = new_cats
 
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f)
 
    return out_json
# -----------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--gt_coco", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--shared_eval", action="store_true",
                    help="Filter GT and preds to the 4 shared classes only "
                         "(use this for cross-domain evaluation)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- BUG 1 + BUG 5 FIX: prepare GT json ----
    if args.shared_eval:
        # Cross-domain: filter to shared 4 classes AND remap to 0-indexed
        # filter_to_shared_classes handles both in one step
        gt_json = os.path.join(args.out_dir, "gt_shared4.json")
        filter_to_shared_classes(args.gt_coco, gt_json)
        print("[INFO] Shared-class eval: GT filtered to 4 shared classes and remapped to 0-indexed")
    else:
        # In-domain eval: just remap category_ids to 0-indexed
        gt_json = os.path.join(args.out_dir, "gt_remapped.json")
        remap_gt_to_zero_indexed(args.gt_coco, gt_json)
        print("[INFO] In-domain eval: GT remapped to 0-indexed")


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



#    coco = COCO(args.gt_coco)
#    img_ids = coco.getImgIds()
    # BUG 1 FIX: load remapped/filtered GT instead of original
    coco = COCO(gt_json)
    img_ids = coco.getImgIds()

    # BUG 5 FIX: get the valid category ids from the (possibly filtered) GT
    # so we can skip predictions for classes not in the GT
    gt_cat_ids = {c["id"] for c in coco.dataset["categories"]}
 

    results = []
    for img_id in img_ids:
        info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(args.img_root, info["file_name"])
        image = Image.open(img_path).convert("RGB")

        enc = processor(images=image, return_tensors="pt")
        pixel_values = enc["pixel_values"].to(device)

        # BUG 6 FIX: pass pixel_mask at eval to match training behaviour
        pixel_mask = enc.get("pixel_mask")
        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(device)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)

        # original image size (H, W)
        target_sizes = torch.tensor([[image.size[1], image.size[0]]], device=device)
        processed = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=args.threshold)[0]

        boxes = processed["boxes"].detach().cpu().tolist()   # xyxy
        scores = processed["scores"].detach().cpu().tolist()
        labels = processed["labels"].detach().cpu().tolist()

        for box, score, lab in zip(boxes, scores, labels):
            # BUG 5 FIX: skip predictions for classes not present in GT
            # (e.g. classes 4-9 when evaluating RUOD-trained model on DUO)
            if int(lab) not in gt_cat_ids:
                continue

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