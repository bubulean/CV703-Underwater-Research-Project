"""
visualise_predictions.py
------------------------
Draw predicted bounding boxes on any image using a trained YOLO or DETR model.

Usage examples
--------------
# YOLO
python visualise_predictions.py \
    --model yolo \
    --weights experiments/results/exp_XYZ/yolo_duo/weights/best.pt \
    --image  path/to/image.jpg \
    --names  holothurian echinus scallop starfish \
    --conf   0.25

# DETR
python visualise_predictions.py \
    --model  detr \
    --weights experiments/results/exp_XYZ/checkpoints/detr_duo_baseline \
    --image  path/to/image.jpg \
    --names  holothurian echinus scallop starfish \
    --conf   0.3

# Show raw vs enhanced side-by-side (adds a second panel with CLAHE applied)
python visualise_predictions.py --model yolo ... --enhanced

# Save instead of showing interactively
python visualise_predictions.py --model yolo ... --save out.png
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


# ── Colour palette — one distinct colour per class index ─────────────────────
PALETTE = [
    "#00FF7F",  # spring green
    "#FF6347",  # tomato
    "#1E90FF",  # dodger blue
    "#FFD700",  # gold
    "#FF69B4",  # hot pink
    "#00CED1",  # dark turquoise
    "#FFA500",  # orange
    "#DA70D6",  # orchid
    "#ADFF2F",  # green-yellow
    "#FF4500",  # orange-red
]

def _colour(idx: int) -> str:
    return PALETTE[idx % len(PALETTE)]


# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_boxes(ax, boxes: np.ndarray, labels: list[str], scores: np.ndarray,
               class_ids: np.ndarray) -> None:
    """
    boxes     : (N, 4) in xyxy pixel coords
    labels    : list of N class-name strings
    scores    : (N,) float confidences
    class_ids : (N,) int class indices (used for colour)
    """
    for box, label, score, cid in zip(boxes, labels, scores, class_ids):
        x1, y1, x2, y2 = box
        colour = _colour(int(cid))
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=colour, facecolor="none"
        )
        ax.add_patch(rect)
        caption = f"{label} {score:.2f}"
        ax.text(
            x1, y1 - 4, caption,
            fontsize=8, color=colour, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.45, pad=1, edgecolor="none"),
        )


def show_image(ax, img: np.ndarray, title: str) -> None:
    ax.imshow(img)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


# ── YOLO inference ────────────────────────────────────────────────────────────
def predict_yolo(weights: str, image: Image.Image, conf: float, names: list[str]):
    from ultralytics import YOLO
    model = YOLO(weights)
    results = model.predict(image, conf=conf, verbose=False)[0]

    if results.boxes is None or len(results.boxes) == 0:
        return np.zeros((0, 4)), [], np.zeros(0), np.zeros(0, dtype=int)

    xyxy      = results.boxes.xyxy.cpu().numpy()
    scores    = results.boxes.conf.cpu().numpy()
    class_ids = results.boxes.cls.cpu().numpy().astype(int)

    # Map index → name: prefer model's own names, fall back to --names arg
    idx_to_name = results.names if results.names else {i: n for i, n in enumerate(names)}
    labels = [idx_to_name.get(int(c), str(c)) for c in class_ids]

    return xyxy, labels, scores, class_ids


# ── DETR inference ────────────────────────────────────────────────────────────
def predict_detr(weights: str, image: Image.Image, conf: float,
                 names: list[str], device: str):
    from transformers import DetrImageProcessor, DetrForObjectDetection

    num_classes = len(names)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    weights_path = Path(weights)
    if weights_path.is_dir():
        processor = DetrImageProcessor.from_pretrained(str(weights_path),
                                                        local_files_only=True)
        model = DetrForObjectDetection.from_pretrained(
            str(weights_path),
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        ).to(dev).eval()
    else:
        # .pt state-dict fallback
        processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        ).to(dev).eval()
        sd = torch.load(str(weights_path), map_location="cpu")
        model.load_state_dict(sd, strict=False)

    enc = processor(images=image, return_tensors="pt")
    pixel_values = enc["pixel_values"].to(dev)
    target_sizes = torch.tensor([[image.size[1], image.size[0]]], device=dev)

    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)

    processed = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=conf
    )[0]

    boxes     = processed["boxes"].cpu().numpy()      # xyxy
    scores    = processed["scores"].cpu().numpy()
    class_ids = processed["labels"].cpu().numpy().astype(int)

    idx_to_name = {i: n for i, n in enumerate(names)}
    labels = [idx_to_name.get(int(c), str(c)) for c in class_ids]

    return boxes, labels, scores, class_ids


# ── Optional enhancement panel ────────────────────────────────────────────────
def apply_clahe(image: Image.Image) -> Image.Image:
    import cv2
    img_np = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab2 = cv2.merge([clahe.apply(l), a, b])
    rgb2 = cv2.cvtColor(cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb2)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Visualise model predictions on a single image.")
    ap.add_argument("--model",   required=True, choices=["yolo", "detr"],
                    help="Which model type to use")
    ap.add_argument("--weights", required=True,
                    help="Path to weights: best.pt for YOLO, directory for DETR")
    ap.add_argument("--image",   required=True, help="Path to input image")
    ap.add_argument("--names",   nargs="+", default=["holothurian", "echinus",
                                                      "scallop", "starfish"],
                    help="Ordered class names (index 0, 1, 2, ...)")
    ap.add_argument("--conf",    type=float, default=0.25,
                    help="Confidence threshold (default 0.25)")
    ap.add_argument("--device",  default="cuda",
                    help="Device for DETR inference (default: cuda)")
    ap.add_argument("--enhanced", action="store_true",
                    help="Show raw vs CLAHE-enhanced side-by-side")
    ap.add_argument("--save",    default=None,
                    help="If given, save figure to this path instead of showing")
    args = ap.parse_args()

    # ── Load image ────────────────────────────────────────────────────────────
    image = Image.open(args.image).convert("RGB")
    img_np = np.array(image)

    # ── Run inference ─────────────────────────────────────────────────────────
    if args.model == "yolo":
        boxes, labels, scores, class_ids = predict_yolo(
            args.weights, image, args.conf, args.names)
    else:
        boxes, labels, scores, class_ids = predict_detr(
            args.weights, image, args.conf, args.names, args.device)

    n_det = len(boxes)
    print(f"Detections: {n_det}")
    for label, score, box in zip(labels, scores, boxes):
        print(f"  {label:20s}  conf={score:.3f}  box={[round(v,1) for v in box]}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    if args.enhanced:
        enh_image = apply_clahe(image)
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        show_image(axes[0], img_np, f"Raw — {n_det} detection(s)")
        draw_boxes(axes[0], boxes, labels, scores, class_ids)
        show_image(axes[1], np.array(enh_image), "CLAHE enhanced (no inference)")
        fig.suptitle(Path(args.image).name, fontsize=12)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(10, 7))
        show_image(ax, img_np, f"{args.model.upper()} — {n_det} detection(s)  "
                               f"(conf ≥ {args.conf})")
        draw_boxes(ax, boxes, labels, scores, class_ids)
        fig.suptitle(Path(args.image).name, fontsize=12)

    # ── Colour legend ─────────────────────────────────────────────────────────
    legend_handles = [
        patches.Patch(color=_colour(i), label=name)
        for i, name in enumerate(args.names)
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=len(args.names), fontsize=9,
               framealpha=0.6, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.06, 1, 1])

    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved to: {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()