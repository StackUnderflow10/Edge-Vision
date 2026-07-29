from ultralytics import YOLO

model = YOLO("yolov8n.pt")

print("Starting INT8 ONNX Quantization...")

model.export(
    format="onnx",
    quantize=8,
    data="coco8.yaml"
)

print("Export complete. Look into your folder for .onnx")