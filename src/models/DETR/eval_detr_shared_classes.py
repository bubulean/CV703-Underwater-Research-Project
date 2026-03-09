import os, json, argparse
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import DetrForObjectDetection, DetrImageProcessor

SHARED = ["holothurian", "echinus", "scallop", "starfish"]
SHARED_TO_ID = {n:i for i,n in enumerate(SHARED)}

def cxcywh_to_xyxy(box):
    cx, cy, w, h = box
    x1 = cx - 0.5*w
    y1 = cy - 0.5*h
    x2 = cx + 0.5*w
    y2 = cy + 0.5*h
    return [x1, y1, x2, y2]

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


class CocoImagesOnly(Dataset):
    def __init__(self, img_root, ann_file):
        self.img_root = img_root
        with open(ann_file, "r") as f:
            coco = json.load(f)
        self.images = coco["images"]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        im = self.images[idx]
        path = os.path.join(self.img_root, im["file_name"])
        image = Image.open(path).convert("RGB")
        return image, int(im["id"])

def collate_pil(batch):
    images = [b[0] for b in batch]
    image_ids = [b[1] for b in batch]
    return images, image_ids

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--gt_coco", required=True)
    ap.add_argument("--weights", required=True)      # your saved state_dict
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--out_dir", default="results/detr_eval_hf")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score_thr", type=float, default=0.05)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # load mapping file you already used: {"idx_to_name": {"0":"...", ...}}
    map_path = out_dir / "idx_to_name.json"
    if not map_path.exists():
        raise FileNotFoundError(f"Missing {map_path}. Put your model index->name mapping there.")
    idx_to_name = {int(k): v for k, v in json.load(open(map_path))["idx_to_name"].items()}

    # use your existing make_shared_gt(...) here to create shared_gt
    shared_gt = str(out_dir / "gt_shared4.json")
    make_shared_gt(args.gt_coco, shared_gt)
    coco_gt = COCO(shared_gt)

    ds = CocoImagesOnly(args.img_root, shared_gt)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=4, collate_fn=collate_pil)

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=args.num_classes,
        ignore_mismatched_sizes=True
    )
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()

    preds = []
    for images, image_ids in tqdm(dl, desc="HF DETR eval"):
        enc = processor(images=images, return_tensors="pt")
        pixel_values = enc["pixel_values"].to(device)
        pixel_mask = enc.get("pixel_mask", None)
        if pixel_mask is not None:
            pixel_mask = pixel_mask.to(device)

        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)

        # post-process into pixel-space boxes
        # target_sizes is (h, w) per image
        target_sizes = torch.tensor([img.size[::-1] for img in images], device=device)  # (h,w)
        results = processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=args.score_thr
        )

        for res, image_id in zip(results, image_ids):
            boxes = res["boxes"].detach().cpu().numpy()    # xyxy in pixels
            scores = res["scores"].detach().cpu().numpy()
            labels = res["labels"].detach().cpu().numpy()  # 0..num_labels-1

            for b, s, c in zip(boxes, scores, labels):
                name = idx_to_name.get(int(c), None)
                if name not in SHARED:
                    continue
                preds.append({
                    "image_id": int(image_id),
                    "category_id": SHARED_TO_ID[name],
                    "bbox": [float(x) for x in xyxy_to_xywh(b)],
                    "score": float(s),
                })

    pred_path = str(out_dir / "pred_shared4.json")
    json.dump(preds, open(pred_path, "w"))
    print("[OK] wrote", pred_path, "preds:", len(preds))

    coco_dt = coco_gt.loadRes(preds) if len(preds) else coco_gt.loadRes([])
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()

if __name__ == "__main__":
    main()