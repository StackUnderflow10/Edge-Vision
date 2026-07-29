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

PROCESS_EVERY_N_FRAMES = 3 #frame dropping config
frame_counter = 0
last_boxes = []

print("Starting Multithreaded Edge AI Pipeline. Press 'q' to exit.")

while True:
    success, frame = vs.read()
    if not success or frame is None:
        break

    start_time = time.time()
    frame_counter += 1

    #AI inference, runs periodically to save CPU power
    if frame_counter % PROCESS_EVERY_N_FRAMES == 0:
        results = model(frame, verbose=False)

        last_boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                last_boxes.append((x1,y1,x2,y2))
    
    annotated_frame = frame.copy()

    for (x1, y1, x2, y2) in last_boxes:
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    current_time = time.time()
    fps = 1 / (current_time - start_time)

    ai_ran = False

    # 2. AI Inference (Only runs periodically)
    if frame_counter % PROCESS_EVERY_N_FRAMES == 0:
        results = model(frame, verbose=False)
        ai_ran = True  # AI executed on this frame
        
        last_boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                last_boxes.append((x1, y1, x2, y2))

    # --- VISUAL VERIFICATION BADGE ---
    # Draw a status circle: GREEN if AI processed, YELLOW if frame was skipped
    status_color = (0, 255, 0) if ai_ran else (0, 255, 255)
    status_text = "AI: RUNNING" if ai_ran else "AI: SKIPPED"
    
    cv2.circle(annotated_frame, (30, 90), 10, status_color, -1)
    cv2.putText(
        annotated_frame, 
        status_text, 
        (50, 95), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.6, 
        status_color, 
        2
    )

    cv2.putText(
        annotated_frame,
        f"System Loop FPS: {int(fps)}",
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