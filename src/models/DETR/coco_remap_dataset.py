import json
import torch
from torchvision.datasets import CocoDetection
import torchvision.transforms.functional as F

class CocoDetrRemap(CocoDetection):
    """
    Loads COCO, remaps category_id to 0..K-1 based on categories[] order in the json.
    Returns img tensor and target dict with 'boxes' in xyxy and 'labels' in contiguous ids.
    """
    def __init__(self, img_root, ann_file, image_size=640):
        super().__init__(img_root, ann_file)
        self.image_size = image_size

        with open(ann_file, "r") as f:
            coco = json.load(f)
        cats = coco.get("categories", [])
        cat_ids = [c["id"] for c in cats]
        self.cat_id_to_contig = {cid: i for i, cid in enumerate(cat_ids)}

    def __getitem__(self, idx):
        img, anns = super().__getitem__(idx)
        img = img.convert("RGB")
        w0, h0 = img.size

        img = F.resize(img, [self.image_size, self.image_size])
        w1, h1 = img.size
        sx, sy = w1 / w0, h1 / h0

        boxes = []
        labels = []
        for a in anns:
            x, y, w, h = a["bbox"]
            x1, y1 = x * sx, y * sy
            x2, y2 = (x + w) * sx, (y + h) * sy
            boxes.append([x1, y1, x2, y2])

            cid = a["category_id"]
            if cid in self.cat_id_to_contig:
                labels.append(self.cat_id_to_contig[cid])

        target = {
            "image_id": torch.tensor([self.ids[idx]], dtype=torch.int64),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0,4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        }
        img = F.to_tensor(img)
        return img, target

def collate(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    tgts = [b[1] for b in batch]
    return imgs, tgts