import os, json, argparse
from pathlib import Path
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from src.detr.coco_remap_dataset import CocoDetrRemap, collate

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

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--gt_coco", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--num_classes", type=int, required=True, help="num classes of the trained model")
    ap.add_argument("--out_dir", default="results/detr_eval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score_thr", type=float, default=0.05)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    shared_gt = str(out_dir / "gt_shared4.json")
    make_shared_gt(args.gt_coco, shared_gt)
    coco_gt = COCO(shared_gt)

    # We need a dataset that returns images and image_id in the same ids as shared_gt.
    # Easiest: use shared_gt json itself.
    ds = CocoDetrRemap(args.img_root, shared_gt, image_size=640)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=4, collate_fn=collate)

    model = torchvision.models.detection.detr_resnet50(weights=None, num_classes=args.num_classes)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    # We must map model's label indices -> names -> shared ids.
    # For DUO-trained (4 classes), labels 0..3 already correspond to shared (by DUO order).
    # For RUOD-trained (10 classes), we need a name list to map indices. Easiest is to provide it.
    # We'll load a small mapping json: { "idx_to_name": {...} }
    map_path = os.path.join(out_dir, "idx_to_name.json")
    if not os.path.exists(map_path):
        raise FileNotFoundError(
            f"Missing {map_path}. Create it with your model's class index->name mapping."
        )
    with open(map_path, "r") as f:
        idx_to_name = {int(k): v for k, v in json.load(f)["idx_to_name"].items()}

    preds = []
    for imgs, tgts in tqdm(dl, desc="DETR eval"):
        imgs = imgs.to(device)
        outs = model(imgs)  # list of dicts
        for out, tgt in zip(outs, tgts):
            image_id = int(tgt["image_id"].item())
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy()
            for b, s, c in zip(boxes, scores, labels):
                if s < args.score_thr:
                    continue
                name = idx_to_name.get(int(c), None)
                if name not in SHARED:
                    continue
                preds.append({
                    "image_id": image_id,
                    "category_id": SHARED_TO_ID[name],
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