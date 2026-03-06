'''
filters GT to the 4 shared classes

runs YOLO inference on the test images

maps predicted class indices --> class names (from YAML) --> shared 0..3

runs COCOeval
'''
import os, json, argparse
from pathlib import Path
from glob import glob
from PIL import Image
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

SHARED = ["holothurian", "echinus", "scallop", "starfish"]
SHARED_TO_ID = {n:i for i,n in enumerate(SHARED)}

def xyxy_to_xywh(b):
    x1,y1,x2,y2 = b
    return [x1, y1, max(0.0, x2-x1), max(0.0, y2-y1)]

def make_shared_gt(in_coco_json, out_coco_json):
    with open(in_coco_json, "r") as f:
        coco = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    keep_cat_ids = {cid for cid, nm in cat_id_to_name.items() if nm in SHARED}

    # new categories are shared only, 0..3
    new_cats = [{"id": SHARED_TO_ID[n], "name": n} for n in SHARED]

    kept_img_ids = set()
    new_anns = []
    for a in coco["annotations"]:
        if a["category_id"] in keep_cat_ids:
            nm = cat_id_to_name[a["category_id"]]
            a2 = dict(a)
            a2["category_id"] = SHARED_TO_ID[nm]
            new_anns.append(a2)
            kept_img_ids.add(a["image_id"])

    new_imgs = [im for im in coco["images"] if im["id"] in kept_img_ids]
    out = {"images": new_imgs, "annotations": new_anns, "categories": new_cats}
    os.makedirs(os.path.dirname(out_coco_json), exist_ok=True)
    with open(out_coco_json, "w") as f:
        json.dump(out, f)
    return out_coco_json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data_yaml", required=True, help="dataset yaml to map class index->name")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--gt_coco", required=True, help="original COCO test json")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    with open(args.data_yaml, "r") as f:
        dy = yaml.safe_load(f)
    idx_to_name = {int(k): v for k, v in dy["names"].items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_gt = str(out_dir / "gt_shared4.json")
    make_shared_gt(args.gt_coco, shared_gt)

    coco_gt = COCO(shared_gt)
    fn_to_id = {im["file_name"]: im["id"] for im in coco_gt.dataset["images"]}

    model = YOLO(args.weights)

    preds = []
    img_paths = sorted(glob(os.path.join(args.images_dir, "*.*")))
    for p in img_paths:
        fn = os.path.basename(p)
        if fn not in fn_to_id:
            continue  # image not in shared GT
        img = Image.open(p).convert("RGB")
        r = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()

        for b, c, s in zip(xyxy, cls, conf):
            name = idx_to_name.get(int(c), None)
            if name not in SHARED:
                continue
            preds.append({
                "image_id": int(fn_to_id[fn]),
                "category_id": int(SHARED_TO_ID[name]),
                "bbox": [float(x) for x in xyxy_to_xywh(b)],
                "score": float(s),
            })

    pred_path = str(out_dir / "pred_shared4.json")
    with open(pred_path, "w") as f:
        json.dump(preds, f)
    print("[OK] wrote", pred_path, "preds:", len(preds))

    coco_dt = coco_gt.loadRes(preds) if len(preds) else coco_gt.loadRes([])
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()

if __name__ == "__main__":
    main()