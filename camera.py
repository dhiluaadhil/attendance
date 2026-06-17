import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
from datetime import datetime
import threading
import time
import json

DATASET_PATH = 'dataset'
ATTENDANCE_FILE = 'attendance.csv'
DURATION_THRESHOLD = 2.0  # seconds
COOLDOWN_MINUTES = 1

class VideoCamera(object):
    def __init__(self):
        self.video = None
        self.known_face_encodings = []
        self.known_face_names = []
        self.face_visible_since = {}
        
        self.unknown_face_detected = False
        self.unknown_face_encoding = None
        self.unknown_face_image = None
        
        self.lock = threading.RLock()
        
        self.load_known_faces()
        
        self.periods = []
        self.load_periods()
        
        self.latest_frame = None
        self.current_faces = []
        self.running = True
        self.recognition_thread = threading.Thread(target=self._process_faces_thread)
        self.recognition_thread.daemon = True
        self.recognition_thread.start()

    def __del__(self):
        self.running = False
        if self.video is not None:
            self.video.release()

    def load_known_faces(self):
        if not os.path.exists(DATASET_PATH):
            os.makedirs(DATASET_PATH)
            
        encodings = []
        names = []
        for filename in os.listdir(DATASET_PATH):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(DATASET_PATH, filename)
                name = os.path.splitext(filename)[0]
                try:
                    image = face_recognition.load_image_file(filepath)
                    face_enc = face_recognition.face_encodings(image)
                    if face_enc:
                        encodings.append(face_enc[0])
                        names.append(name)
                except Exception as e:
                    print(f"Error loading {filepath}: {e}")
                    
        with self.lock:
            self.known_face_encodings = encodings
            self.known_face_names = names

    def load_periods(self):
        with self.lock:
            if os.path.exists('periods.json'):
                try:
                    with open('periods.json', 'r') as f:
                        self.periods = json.load(f)
                except:
                    self.periods = []
            else:
                self.periods = []

    def get_current_period(self):
        now_time = datetime.now().strftime('%H:%M')
        with self.lock:
            for p in self.periods:
                # Expecting start and end in "HH:MM" 24-hour format
                start = p.get('start', '')
                end = p.get('end', '')
                if start <= now_time <= end:
                    return p.get('name', 'Unknown Period')
        return None

    def mark_attendance(self, name):
        period_name = self.get_current_period()
        if not period_name:
            return False

        if not os.path.exists(ATTENDANCE_FILE):
            df = pd.DataFrame(columns=['Name', 'Date', 'Period', 'Entry Time', 'Exit Time'])
            df.to_csv(ATTENDANCE_FILE, index=False)
            
        df = pd.read_csv(ATTENDANCE_FILE)
        
        now = datetime.now()
        date_str = now.strftime('%Y-%m-%d')
        time_str = now.strftime('%H:%M:%S')
        
        # Check if record exists for today and this period
        mask = (df['Name'] == name) & (df['Date'] == date_str) & (df['Period'] == period_name)
        today_records = df[mask]
        
        if today_records.empty:
            # Mark Entry
            new_record = pd.DataFrame([{
                'Name': name,
                'Date': date_str,
                'Period': period_name,
                'Entry Time': time_str,
                'Exit Time': ''
            }])
            df = pd.concat([df, new_record], ignore_index=True)
            df.to_csv(ATTENDANCE_FILE, index=False)
            print(f"Entry marked for {name} in {period_name} at {time_str}.")
            return True
        else:
            # Check for Exit
            idx = today_records.index[0]
            entry_time_str = df.at[idx, 'Entry Time']
            exit_time_str = df.at[idx, 'Exit Time']
            
            if pd.isna(exit_time_str) or str(exit_time_str).strip() == '':
                # Need to calculate cooldown
                entry_time = datetime.strptime(f"{date_str} {entry_time_str}", '%Y-%m-%d %H:%M:%S')
                diff_minutes = (now - entry_time).total_seconds() / 60.0
                
                if diff_minutes >= COOLDOWN_MINUTES:
                    df.at[idx, 'Exit Time'] = time_str
                    df.to_csv(ATTENDANCE_FILE, index=False)
                    print(f"Exit marked for {name} in {period_name} at {time_str}.")
                    return True
                else:
                    # In cooldown, do nothing
                    return False
            else:
                # Already exited
                return False

    def _process_faces_thread(self):
        while self.running:
            frame_to_process = None
            with self.lock:
                if self.latest_frame is not None:
                    frame_to_process = self.latest_frame.copy()
            
            if frame_to_process is None:
                time.sleep(0.05)
                continue
                
            small_frame = cv2.resize(frame_to_process, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])
            
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            current_faces_update = []
            current_names_in_frame = []
            
            with self.lock:
                for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4
                    
                    matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
                    name = "Unknown"
                    
                    if self.known_face_encodings:
                        face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = self.known_face_names[best_match_index]
                            
                    if name == "Unknown" and not self.unknown_face_detected:
                        padding = 50
                        h, w = frame_to_process.shape[:2]
                        crop_top = max(0, top - padding)
                        crop_bottom = min(h, bottom + padding)
                        crop_left = max(0, left - padding)
                        crop_right = min(w, right + padding)
                        face_image = frame_to_process[crop_top:crop_bottom, crop_left:crop_right]
                        
                        self.unknown_face_detected = True
                        self.unknown_face_encoding = face_encoding
                        self.unknown_face_image = face_image
                        
                    if name != "Unknown":
                        current_names_in_frame.append(name)
                        
                    current_faces_update.append({
                        'name': name,
                        'top': top,
                        'right': right,
                        'bottom': bottom,
                        'left': left
                    })

                self.current_faces = current_faces_update

                now = datetime.now()
                for name in current_names_in_frame:
                    if name not in self.face_visible_since:
                        self.face_visible_since[name] = now
                    else:
                        duration = (now - self.face_visible_since[name]).total_seconds()
                        if duration >= DURATION_THRESHOLD:
                            # mark_attendance handles the logic
                            marked = self.mark_attendance(name)
                            if marked:
                                # Reset duration so it doesn't spam mark_attendance
                                self.face_visible_since[name] = now
                            
                names_to_remove = [name for name in self.face_visible_since if name not in current_names_in_frame]
                for name in names_to_remove:
                    del self.face_visible_since[name]
                    
            time.sleep(0.01)

    def get_frame(self):
        if self.video is None:
            self.video = cv2.VideoCapture(1)
            
        success, frame = self.video.read()
        if not success:
            print("Failed to read from camera. Is it connected?")
            return None
            
        with self.lock:
            self.latest_frame = frame.copy()
            faces_to_draw = list(self.current_faces)
            
        for face_info in faces_to_draw:
            top = face_info['top']
            right = face_info['right']
            bottom = face_info['bottom']
            left = face_info['left']
            name = face_info['name']
            
            color = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
            
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()

    def add_new_face(self, name):
        with self.lock:
            if self.unknown_face_detected and self.unknown_face_image is not None:
                filepath = os.path.join(DATASET_PATH, f"{name}.jpg")
                cv2.imwrite(filepath, self.unknown_face_image)
                print(f"Saved new face as {filepath}")
                
                self.known_face_encodings.append(self.unknown_face_encoding)
                self.known_face_names.append(name)
                
            self.unknown_face_detected = False
            self.unknown_face_encoding = None
            self.unknown_face_image = None
            
    def discard_unknown_face(self):
        with self.lock:
            self.unknown_face_detected = False
            self.unknown_face_encoding = None
            self.unknown_face_image = None
