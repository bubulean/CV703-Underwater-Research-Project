import cv2
import numpy as np
from ultralytics import YOLO
from src.enhance.enhancer import Enhancer
import torch

def iou_xyxy(a, b):
    # a,b: (4,)
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    union = area_a + area_b - inter + 1e-8
    return inter / union

def main():
    model = YOLO("runs/detect/train/weights/best.pt")
    enhancer = Enhancer(mode="clahe")

    img_path = "some_underwater.jpg"
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img_rgb).permute(2,0,1).float() / 255.0

    xe = enhancer(x).clamp(0,1)
    xe_np = (xe.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)

    # YOLO expects numpy RGB
    r1 = model.predict(img_rgb, imgsz=640, conf=0.25, verbose=False)[0]
    r2 = model.predict(xe_np, imgsz=640, conf=0.25, verbose=False)[0]

    # Very crude “agreement”: average IoU of top-1 boxes if classes match
    if len(r1.boxes) and len(r2.boxes):
        b1 = r1.boxes.xyxy[0].cpu().numpy()
        b2 = r2.boxes.xyxy[0].cpu().numpy()
        agree = iou_xyxy(b1, b2)
        print("Top-1 IoU(raw,enh):", agree)
    else:
        print("No boxes in one of the views.")

if __name__ == "__main__":
    main()
