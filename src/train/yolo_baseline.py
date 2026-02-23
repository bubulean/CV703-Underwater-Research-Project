from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")  # or yolov8s.pt
    model.train(
        data="path/to/your_data.yaml",
        imgsz=640,
        epochs=50,
        batch=16,
        device=0,
        workers=4,
    )

if __name__ == "__main__":
    main()
