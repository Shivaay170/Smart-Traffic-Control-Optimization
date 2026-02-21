from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLO
import base64

app = Flask(__name__)
CORS(app)

# Load YOLO model
model = YOLO("yolov8n.pt")

@app.route("/detect", methods=["POST"])
def detect():
    data = request.json
    frame_base64 = data["frame"]

    # base64 → image
    img_bytes = base64.b64decode(frame_base64)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(frame)[0]

    detections = []
    count = 0

    for box in results.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]

        if label in ["car", "bus", "truck", "motorcycle"]:
            count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                "label": label,
                "confidence": float(box.conf[0]),
                "box": [x1, y1, x2, y2]
            })

    return jsonify({
        "count": count,
        "detections": detections
    })

if __name__ == "__main__":
    app.run(debug=True)
