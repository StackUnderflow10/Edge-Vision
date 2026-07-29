from ultralytics import YOLO

model = YOLO("yolov8n.pt")

print("Exporting standard FP32 ONNX model...")

model.export(
    format="onnx"
)

print("Export complete. Look into your folder for .onnx")