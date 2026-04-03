"""
Train YOLOv8n-cls để phân loại rác (12 lớp).
Yêu cầu: pip install ultralytics
Dataset: dataset/train/<class>/ và dataset/val/<class>/
Model lưu tại: runs/classify/garbage_yolo/weights/best.pt
"""
from ultralytics import YOLO

model = YOLO("yolov8n-cls.pt")  # tự download pretrained ImageNet weights

results = model.train(
    data="dataset/",            # chứa train/ và val/ sẵn
    epochs=20,
    imgsz=224,
    batch=16,
    device='cpu',               # dùng CPU (đổi lại device=0 nếu CUDA hoạt động)
    patience=5,                 # dừng sớm nếu không cải thiện
    save=True,
    project="runs/classify",
    name="garbage_yolo",
    workers=4,
    verbose=True,
)

print("\nTrain xong!")
print("Model tốt nhất: runs/classify/garbage_yolo/weights/best.pt")
