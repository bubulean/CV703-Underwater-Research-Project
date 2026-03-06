import os, argparse, sys
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from src.models.DETR.coco_remap_dataset import CocoDetrRemap, collate
from transformers import DetrForObjectDetection

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--ann_train", required=True)
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="checkpoints/detr.pt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ds = CocoDetrRemap(args.img_root, args.ann_train, image_size=640)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, collate_fn=collate)
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=args.num_classes,
        ignore_mismatched_sizes=True
    )
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for ep in range(args.epochs):
        pbar = tqdm(dl, desc=f"epoch {ep+1}/{args.epochs}")
        for imgs, tgts in pbar:
            imgs = imgs.to(device)
            tgts = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in tgts]
            loss_dict = model(imgs, tgts)
            loss = sum(loss_dict.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()