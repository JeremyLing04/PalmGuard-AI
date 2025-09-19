from flask import Flask, render_template, Response, request, jsonify
import cv2
import airsim
import time
import numpy as np
import pandas as pd
from ultralytics import YOLO

app = Flask(__name__)

client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(False)
client.armDisarm(True)

model = YOLO(r"C:\Users\User\Oil Palm Disease Detection\runs\detect\oilpalm-model-m-rd-b-8-e-3003-finetuned-unfrozen3\weights\best.pt")

# Data for table
saved_detections = []

def get_image_and_gps():
    raw_image = client.simGetImage("down", airsim.ImageType.Scene)
    if raw_image is None:
        return None, None
    img1d = np.frombuffer(raw_image, dtype=np.uint8)
    img = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
    gps = client.getGpsData().gnss.geo_point
    gps_info = {
        "lat": gps.latitude,
        "lon": gps.longitude,
        "alt": gps.altitude
    }
    return img, gps_info

def detect_and_annotate(img):
    results = model.predict(source=img, conf=0.25, save=False, stream=False)
    boxes = results[0].boxes
    detections = []
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy()[0])
        conf = float(box.conf.cpu().numpy()[0])
        selected = x1 <= cx <= x2 and y1 <= cy <= y2
        color = (0, 255, 0) if selected else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{conf*100:.1f}%", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        detections.append({
            "id": i+1,
            "bbox": [x1, y1, x2, y2],
            "confidence": conf,
            "selected": selected
        })
    return img, detections

def gen_frames():
    while True:
        img, gps = get_image_and_gps()
        if img is None:
            continue
        annotated_img, detections = detect_and_annotate(img)
        ret, buffer = cv2.imencode('.jpg', annotated_img)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html', data=saved_detections)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/record', methods=['POST'])
def record():
    img, gps = get_image_and_gps()
    if img is None:
        return jsonify({'status': 'fail', 'message': 'No image'})
    _, detections = detect_and_annotate(img)
    selected = next((d for d in detections if d['selected']), None)
    if selected:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        row = [
            str(selected["id"]),
            f"{gps['lat']:.6f}",
            f"{gps['lon']:.6f}",
            f"{selected['confidence']*100:.1f}%",
            timestamp
        ]
        saved_detections.append(row)
        return jsonify({'status': 'success', 'row': row})
    else:
        return jsonify({'status': 'fail', 'message': 'No detection in center'})

@app.route('/export')
def export():
    df = pd.DataFrame(saved_detections, columns=["ID", "Latitude", "Longitude", "Infection Score", "Timestamp"])
    df.to_csv("infected_trees.csv", index=False)
    return jsonify({'status': 'exported'})

@app.route('/get_detection_data')
def get_detection_data():
    img, gps = get_image_and_gps()
    if img is None:
        return jsonify({'detections': [], 'gps': None})
    _, detections = detect_and_annotate(img)
    return jsonify({
        'detections': detections,
        'gps': gps
    })

if __name__ == '__main__':
    app.run(debug=True)