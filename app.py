import cv2
import torch
import time 
import threading
from ultralytics import YOLO

torch.set_num_threads(1)

class WebcamStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.success, self.frame = self.cap.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self
    
    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                break
            self.success, self.frame = self.cap.read()

    def read(self):
        return self.success, self.frame
    
    def stop(self):
        self.stopped = True
        self.cap.release()

model = YOLO("yolov8n.onnx")

vs = WebcamStream(src=0).start()
time.sleep(1.0)

print("Starting Multithreaded Edge AI Pipeline. Press 'q' to exit.")

while True:
    success, frame = vs.read()
    if not success or frame is None:
        break

    start_time = time.time()

    results = model(frame, stream=True)

    for r in results:
        annotated_frame = r.plot()
    
    current_time = time.time()
    fps = 1 / (current_time - start_time)

    cv2.putText(
        annotated_frame,
        f"FPS: {int(fps)} (Threaded)",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Edge AI Pipeline - Multithreaded Feed", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vs.stop()
cv2.destroyAllWindows()