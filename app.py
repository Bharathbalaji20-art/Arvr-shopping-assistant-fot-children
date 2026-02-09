from flask import Flask, Response, render_template_string
import cv2
from ultralytics import YOLO
import os

# Path to trained weights
weights_path = r"C:\Users\bhara\OneDrive\Desktop\arvr\runs\train\object_detection_arvr\weights\best.pt"


# Toy price dictionary
toy_prices = {
    'teddy': '₹500',
    'ball': '₹150',
    'doll': '₹300',
    # Add all your classes here
}

# Load model
if not os.path.exists(weights_path):
    print(f"Weights not found at {weights_path}. Using YOLOv8n pretrained model.")
    model = YOLO("yolov8n.pt")  # fallback
else:
    model = YOLO(weights_path)

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

app = Flask(__name__)

HTML_TEMPLATE = """
<html>
<head><title>Toy Detection</title></head>
<body>
<h1>Live Toy Detection with Prices</h1>
<img src="{{ url_for('video_feed') }}" width="640" height="480">
</body>
</html>
"""

def gen_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, stream=True)
        annotated_frame = frame.copy()

        for r in results:
            boxes = r.boxes.xyxy
            class_ids = r.boxes.cls
            class_names = r.names

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                class_id = int(class_ids[i])
                label = class_names[class_id]
                price = toy_prices.get(label, 'N/A')

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(annotated_frame, f"{label}: {price}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
