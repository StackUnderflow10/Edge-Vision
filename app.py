import cv2
import torch
import time 
import threading
import asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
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

app = FastAPI(title="Edge AI Video Microservice")

model = YOLO("yolov8n.onnx")

vs = WebcamStream(src=0).start()
time.sleep(1.0)

PROCESS_EVERY_N_FRAMES = 3 #frame dropping config

@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!DOCTYPE html>
    <html>
        <head>
            <title>Edge AI Vision Dashboard</title>
            <style>
                body {
                    background-color: #0f172a;
                    color: #f8fafc;
                    font-family: Arial, sans-serif;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    justify-content: center;
                    min-height: 100vh;
                    margin: 0;
                }
                h1 { margin-bottom: 20px; font-size: 1.6rem; color: #38bdf8; }
                .stream-card {
                    border: 2px solid #334155;
                    border-radius: 12px;
                    overflow: hidden;
                    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
                    background: #1e293b;
                }
                img { display: block; max-width: 100%; height: auto; }
            </style>
        </head>
        <body>
            <h1>Edge AI Stream Dashboard</h1>
            <div class="stream-card">
                <img src="/video_feed" width="640" height="480" />
            </div>
        </body>
    </html>
    """

async def generate_frames():
    frame_counter = 0
    last_boxes = []

    while True:
        success, frame = vs.read()
        if not success or frame is None:
            await asyncio.sleep(0.01)
            continue

        frame_counter += 1

        if frame_counter % PROCESS_EVERY_N_FRAMES == 0:
            results = model(frame, verbose=False)
            last_boxes = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    last_boxes.append((x1, y1, x2, y2))

        annotated_frame = frame.copy()
        
        for (x1, y1, x2, y2) in last_boxes:
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Non-blocking sleep keeps the framerate smooth and frees the main loop
        await asyncio.sleep(0.03)

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")