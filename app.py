import cv2
import torch
import time 
from ultralytics import YOLO

torch.set_num_threads(1)

model = YOLO("yolov8n_int8.onnx")

cap = cv2.VideoCapture(0)

prev_time = 0

print("Starting video stream. Press q for exit")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    start_time = time.time()

    results = model(frame, stream=True)

    for r in results:
        annotated_frame = r.plot()

    current_time = time.time()
    fps = 1 / (current_time - start_time)

    fps_text = f"FPS: {int(fps)}"
    cv2.putText(
        annotated_frame, 
        fps_text, 
        (20, 50),                  # Position (X, Y)
        cv2.FONT_HERSHEY_SIMPLEX,  # Font style
        1,                         # Font scale
        (0, 255, 0),               # Color (Green in BGR)
        2                          # Thickness
    )
    
    cv2.imshow("Edge AI pipeline - Test Feed", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()