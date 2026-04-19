checkpoints/ — all trained model weights

detr_duo/
  Original location: results/exp_20260328_102613/detr_duo
  DETR baseline trained on DUO dataset (30 epochs, facebook/detr-resnet-50)

detr_ruod/
  Original location: results/exp_20260330_110005/detr_ruod
  DETR baseline trained on RUOD dataset (30 epochs, facebook/detr-resnet-50)

yolo_duo/
  Original location: experiments/checkpoints_duo/
  YOLO method ablation checkpoints trained on DUO (with enhanced images)
  Files: yolo_baseline.pt, yolo_cons_only.pt, yolo_weight_only.pt, yolo_full.pt

yolo_ruod/
  Original location: experiments/checkpoints_RUOD/
  YOLO method ablation checkpoints trained on RUOD (with enhanced images)
  Files: yolo_baseline.pt, yolo_cons_only.pt, yolo_weight_only.pt, yolo_full.pt

yolo_duo_no_enhanced/
  Original location: experiments/checkpoints_duo_no_enhanced/
  YOLO method ablation checkpoints trained on DUO (without enhanced images)
  Files: yolo_baseline.pt, yolo_cons_only.pt, yolo_weight_only.pt, yolo_full.pt

pretrained/
  Original location: experiments/weights/
  Pretrained base weights (not fine-tuned): yolov8s.pt, yolo26n.pt
