import os, json, argparse
from pathlib import Path

def coco_to_yolo_bbox(bbox_xywh, img_w, img_h):
    x, y, w, h = bbox_xywh
    xc = (x + w / 2) / img_w
    yc = (y + h / 2) / img_h
    bw = w / img_w
    bh = h / img_h
    return xc, yc, bw, bh

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="COCO instances_*.json")
    ap.add_argument("--images_dir", required=True, help="folder with images referenced by COCO json")
    ap.add_argument("--out_labels", required=True, help="output labels folder (YOLO txt)")
    ap.add_argument("--id_mode", choices=["contiguous0", "keep"], default="contiguous0",
                    help="contiguous0 remaps COCO category_id to 0..(K-1) in the order of categories[]; keep uses raw ids")
    args = ap.parse_args()

    with open(args.coco, "r") as f:
        coco = json.load(f)

    images = coco["images"]
    anns = coco["annotations"]
    cats = coco.get("categories", [])

    # map category_id -> class_index
    if args.id_mode == "contiguous0":
        # categories order defines mapping (id may be 1-based in COCO)
        cat_ids = [c["id"] for c in cats]
        cat_id_to_idx = {cid: i for i, cid in enumerate(cat_ids)}
    else:
        cat_id_to_idx = None

    anns_by_img = {}
    for a in anns:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    os.makedirs(args.out_labels, exist_ok=True)

    missing_imgs = 0
    written = 0

    for im in images:
        img_id = im["id"]
        fn = im["file_name"]
        w = im["width"]
        h = im["height"]

        img_path = Path(args.images_dir) / fn
        if not img_path.exists():
            # Some COCO files store relative paths; if so, try basename
            img_path = Path(args.images_dir) / Path(fn).name
        if not img_path.exists():
            missing_imgs += 1
            continue

        out_txt = Path(args.out_labels) / (Path(fn).stem + ".txt")

        lines = []
        for a in anns_by_img.get(img_id, []):
            cid = a["category_id"]
            if cat_id_to_idx is None:
                cls = int(cid)
            else:
                if cid not in cat_id_to_idx:
                    continue
                cls = int(cat_id_to_idx[cid])

            xc, yc, bw, bh = coco_to_yolo_bbox(a["bbox"], w, h)
            # clamp (safety)
            xc = min(max(xc, 0.0), 1.0)
            yc = min(max(yc, 0.0), 1.0)
            bw = min(max(bw, 0.0), 1.0)
            bh = min(max(bh, 0.0), 1.0)
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        with open(out_txt, "w") as f:
            f.write("\n".join(lines))
        written += 1

    print(f"[OK] Wrote YOLO labels for {written} images")
    if missing_imgs:
        print(f"[WARN] Missing images referenced in COCO json: {missing_imgs}")

if __name__ == "__main__":
    main()