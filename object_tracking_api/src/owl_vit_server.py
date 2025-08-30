# owlvit_server.py
from flask import Flask, request, jsonify
from nanosam.utils.owlvit import OwlVit
from PIL import Image
import cv2
import threading
import io
import numpy as np
import time
from PIL import ImageDraw

app = Flask(__name__)

MODEL_DIRECTORY_PATH = 'object_tracking_api/models'
detector = OwlVit(threshold=0.1)
lock = threading.Lock()  # To ensure thread-safe access

def bbox_to_corners(bbox):
    x0, y0, x1, y1 = bbox
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({"success": False, "message": "No image uploaded"}), 400

    file = request.files['image']
    image = Image.open(io.BytesIO(file.read())).convert("RGB")
    prompt = request.form.get("prompt", "Stationary or Vibrating Football")

    detections = detector.predict(image, texts=[prompt])
    if not detections:
        return jsonify({"success": False, "message": "No detections found"}), 200

    top_det = max(detections, key=lambda d: d["score"])
    corners = bbox_to_corners(top_det["bbox"])
    
    # Draw bounding box on the image
    draw = ImageDraw.Draw(image)
    # Close the box loop by appending the first point at the end
    polygon = [tuple(pt) for pt in corners] + [tuple(corners[0])]
    draw.line(polygon, fill="red", width=3)

    # Optional: save the result
    image.save("received_frame_with_bbox.jpg")
    return jsonify({"success": True, "corners": corners})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5005)
