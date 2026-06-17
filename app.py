from flask import Flask, render_template, Response, jsonify, request
from camera import VideoCamera
import pandas as pd
import os

import threading

app = Flask(__name__)
video_camera = None
camera_lock = threading.Lock()

def get_camera():
    global video_camera
    with camera_lock:
        if video_camera is None:
            video_camera = VideoCamera()
    return video_camera

@app.route('/')
def index():
    return render_template('index.html')

import time

def gen(camera):
    while True:
        frame = camera.get_frame()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
        else:
            time.sleep(0.1)

import json

@app.route('/video_feed')
def video_feed():
    return Response(gen(get_camera()),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/setup')
def setup():
    return render_template('setup.html')

@app.route('/api/get_periods')
def get_periods():
    if not os.path.exists('periods.json'):
        return jsonify([])
    with open('periods.json', 'r') as f:
        periods = json.load(f)
    return jsonify(periods)

@app.route('/api/save_periods', methods=['POST'])
def save_periods():
    data = request.json
    with open('periods.json', 'w') as f:
        json.dump(data, f)
    # Reload camera periods
    get_camera().load_periods()
    return jsonify({'success': True})

@app.route('/api/logs')
def get_logs():
    if not os.path.exists('attendance.csv'):
        return jsonify([])
    df = pd.read_csv('attendance.csv')
    # Fill NaN values with empty strings so JSON serialization doesn't fail
    df = df.fillna('')
    return jsonify(df.to_dict(orient='records'))

@app.route('/api/status')
def status():
    camera = get_camera()
    return jsonify({
        'unknown_face_detected': camera.unknown_face_detected
    })

@app.route('/api/add_face', methods=['POST'])
def add_face():
    data = request.json
    name = data.get('name')
    if name:
        get_camera().add_new_face(name)
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Name is required'}), 400

@app.route('/api/discard_face', methods=['POST'])
def discard_face():
    get_camera().discard_unknown_face()
    return jsonify({'success': True})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
