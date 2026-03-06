import os
import csv
import json
import shutil
import argparse
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def read_ruod_remove_set(exact_csv, near_csv=None, remove_near=False, near_max_hamming=4):
    """Return a set of RUOD image basenames to remove (e.g., '007937.jpg')."""
    to_remove = set()

    def add_from_csv(p, allow_hamming_filter=False):
        if not p or not os.path.exists(p):
            return
        with open(p, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                b_path = row["b_path"]
                h = int(row.get("hamming", "0"))
                if allow_hamming_filter and h > near_max_hamming:
                    continue
                to_remove.add(os.path.basename(b_path))

    add_from_csv(exact_csv, allow_hamming_filter=False)
    if remove_near and near_csv:
        add_from_csv(near_csv, allow_hamming_filter=True)

    return to_remove

def filter_coco_json(in_json, out_json, images_dir, removed_basenames):
    """Filter COCO JSON: drop images whose file_name is in removed_basenames; drop their annotations; reindex ids."""
    with open(in_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    cats = coco.get("categories", [])

    # keep only images not removed AND actually present in images_dir
    kept_images = []
    kept_old_ids = set()
    present = set([p.name for p in Path(images_dir).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

    for im in images:
        fn = im["file_name"]
        if fn in removed_basenames:
            continue
        if fn not in present:
            # skip if the file isn't actually in the folder (prevents broken JSON)
            continue
        kept_images.append(im)
        kept_old_ids.add(im["id"])

    kept_anns = [a for a in anns if a["image_id"] in kept_old_ids]

    # Reindex image ids sequentially
    old_to_new_imgid = {}
    new_images = []
    for new_id, im in enumerate(kept_images, start=1):
        old_to_new_imgid[im["id"]] = new_id
        im2 = dict(im)
        im2["id"] = new_id
        new_images.append(im2)

    # Reindex annotation ids sequentially and remap image_id
    new_anns = []
    for new_aid, a in enumerate(kept_anns, start=1):
        a2 = dict(a)
        a2["id"] = new_aid
        a2["image_id"] = old_to_new_imgid[a["image_id"]]
        new_anns.append(a2)

    out = dict(coco)
    out["images"] = new_images
    out["annotations"] = new_anns
    out["categories"] = cats

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"[OK] Wrote {out_json} | images={len(new_images)} anns={len(new_anns)}")

def copy_filtered_images(src_dir, dst_dir, removed_basenames):
    os.makedirs(dst_dir, exist_ok=True)
    src_paths = [p for p in Path(src_dir).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    kept = 0
    for p in src_paths:
        if p.name in removed_basenames:
            continue
        shutil.copy2(str(p), os.path.join(dst_dir, p.name))
        kept += 1
    print(f"[OK] Copied {kept} images to {dst_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruod_root", required=True, help="e.g., src/data/RUOD")
    ap.add_argument("--exact_csv", required=True, help="reports/..._matches_exact.csv")
    ap.add_argument("--near_csv", default=None, help="reports/..._matches_near.csv")
    ap.add_argument("--remove_near", action="store_true", help="also remove near-duplicates")
    ap.add_argument("--near_thr", type=int, default=4)
    ap.add_argument("--out_root", required=True, help="e.g., src/data/RUOD_filtered")
    args = ap.parse_args()

    ruod_root = Path(args.ruod_root)
    out_root = Path(args.out_root)

    ruod_train_img = ruod_root / "RUOD_pic" / "train"
    ruod_test_img  = ruod_root / "RUOD_pic" / "test"

    ruod_train_json = ruod_root / "RUOD_ANN" / "instances_train.json"
    ruod_test_json  = ruod_root / "RUOD_ANN" / "instances_test.json"

    out_train_img = out_root / "RUOD_pic" / "train"
    out_test_img  = out_root / "RUOD_pic" / "test"

    out_train_json = out_root / "RUOD_ANN" / "instances_train.json"
    out_test_json  = out_root / "RUOD_ANN" / "instances_test.json"

    removed = read_ruod_remove_set(
        exact_csv=args.exact_csv,
        near_csv=args.near_csv,
        remove_near=args.remove_near,
        near_max_hamming=args.near_thr
    )
    print(f"[INFO] RUOD images to remove (by basename): {len(removed)}")

    # Copy filtered images
    copy_filtered_images(str(ruod_train_img), str(out_train_img), removed)
    copy_filtered_images(str(ruod_test_img), str(out_test_img), removed)

    # Filter COCO JSON
    filter_coco_json(str(ruod_train_json), str(out_train_json), str(out_train_img), removed)
    filter_coco_json(str(ruod_test_json), str(out_test_json), str(out_test_img), removed)

    print("[DONE] Created de-leaked RUOD dataset at:", out_root)

if __name__ == "__main__":
    main()