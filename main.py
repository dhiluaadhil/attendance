import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
from datetime import datetime
import tkinter as tk
from tkinter import simpledialog, messagebox

# Settings
DATASET_PATH = 'dataset'
ATTENDANCE_FILE = 'attendance.csv'
DURATION_THRESHOLD = 2.0  # seconds

quit_button_rect = (20, 20, 120, 70) # (x1, y1, x2, y2)
quit_requested = False

def click_event(event, x, y, flags, param):
    global quit_requested
    if event == cv2.EVENT_LBUTTONDOWN:
        x1, y1, x2, y2 = quit_button_rect
        if x1 <= x <= x2 and y1 <= y <= y2:
            quit_requested = True


def get_known_faces():
    known_face_encodings = []
    known_face_names = []
    
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)
        
    for filename in os.listdir(DATASET_PATH):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            filepath = os.path.join(DATASET_PATH, filename)
            name = os.path.splitext(filename)[0]
            try:
                image = face_recognition.load_image_file(filepath)
                # Ensure at least one face is found
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    encoding = encodings[0]
                    known_face_encodings.append(encoding)
                    known_face_names.append(name)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
                
    return known_face_encodings, known_face_names

def mark_attendance(name, duration):
    # Ensure CSV exists
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Duration (s)'])
        df.to_csv(ATTENDANCE_FILE, index=False)
        
    df = pd.read_csv(ATTENDANCE_FILE)
    
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    # Check if already marked today
    today_records = df[(df['Name'] == name) & (df['Date'] == date_str)]
    if not today_records.empty:
        # Already marked today
        return False
        
    new_record = pd.DataFrame([{
        'Name': name,
        'Date': date_str,
        'Time': time_str,
        'Duration (s)': round(duration, 2)
    }])
    
    df = pd.concat([df, new_record], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)
    print(f"Attendance marked for {name} at {time_str}.")
    return True

def ask_for_name():
    # Hide the main tkinter window
    root = tk.Tk()
    root.withdraw()
    
    # Ask if they want to save
    result = messagebox.askyesno("New Face Detected", "Unrecognized face detected. Do you want to save it to the attendance list?")
    if result:
        name = simpledialog.askstring("Input", "Enter the name of the new person:", parent=root)
        root.destroy()
        return name
    else:
        root.destroy()
        return None

def main():
    global quit_requested
    quit_requested = False

    print("Loading known faces...")
    known_face_encodings, known_face_names = get_known_faces()
    print(f"Loaded {len(known_face_names)} faces.")
    
    # Use index 1 to grab the secondary camera (Smart Connect) instead of the laptop webcam
    video_capture = cv2.VideoCapture(1)
    
    cv2.namedWindow('Video')
    cv2.setMouseCallback('Video', click_event)
    
    # Dictionary to track how long a face has been continuously visible
    # { "Name": first_seen_datetime }
    face_visible_since = {}
    
    # Initialize variables for frame skipping
    frame_count = 0
    face_locations = []
    face_encodings = []
    current_names_in_frame = []
    
    print("Starting video feed...")
    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame.")
            break
        # Only process every 4th frame of video to save time
        if frame_count % 4 == 0:
            # Resize frame of video to 1/4 size for faster face recognition processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            
            # Convert the image from BGR color to RGB color
            rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])
            
            # Find all the faces and face encodings in the current frame of video
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            current_names_in_frame = []
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # Scale back up face locations since the frame we detected in was scaled to 1/4 size
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                name = "Unknown"
                
                # Use the known face with the smallest distance to the new face
                if known_face_encodings:
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]
                        
                if name == "Unknown":
                    # Handle unknown face
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.imshow('Video', frame)
                    cv2.waitKey(1)
                    
                    print("Unknown face detected. Pausing for input...")
                    new_name = ask_for_name()
                    
                    if new_name:
                        # Save the face image
                        filepath = os.path.join(DATASET_PATH, f"{new_name}.jpg")
                        padding = 50
                        h, w = frame.shape[:2]
                        crop_top = max(0, top - padding)
                        crop_bottom = min(h, bottom + padding)
                        crop_left = max(0, left - padding)
                        crop_right = min(w, right + padding)
                        face_image = frame[crop_top:crop_bottom, crop_left:crop_right]
                        
                        cv2.imwrite(filepath, face_image)
                        print(f"Saved new face as {filepath}")
                        
                        # Update encodings
                        known_face_encodings.append(face_encoding)
                        known_face_names.append(new_name)
                        name = new_name
                    else:
                        pass
                
                if name != "Unknown":
                    current_names_in_frame.append((name, top, right, bottom, left))
                    
        frame_count += 1
        
        # Display the results from the current or last processed frame
        names_this_frame = []
        for name, top, right, bottom, left in current_names_in_frame:
            names_this_frame.append(name)
            # Draw a box around the face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            
            # Draw a label with a name below the face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
        
        # Track durations for attendance
        now = datetime.now()
        for name in names_this_frame:
            if name not in face_visible_since:
                face_visible_since[name] = now
            else:
                # Check duration
                duration = (now - face_visible_since[name]).total_seconds()
                if duration >= DURATION_THRESHOLD:
                    # Try to mark attendance
                    marked = mark_attendance(name, duration)
                    if marked:
                        # Draw some indication on screen?
                        print(f"Successfully recorded attendance for {name}.")
                        
        # Remove faces that are no longer in frame to reset their duration
        names_to_remove = []
        for name in face_visible_since:
            if name not in names_this_frame:
                names_to_remove.append(name)
        for name in names_to_remove:
            del face_visible_since[name]
            
        # Draw Quit Button
        bx1, by1, bx2, by2 = quit_button_rect
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), -1)
        cv2.putText(frame, 'QUIT', (bx1 + 15, by1 + 32), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
            
        cv2.imshow('Video', frame)
        
        # Hit 'q' on the keyboard to quit!
        if cv2.waitKey(1) & 0xFF == ord('q') or quit_requested:
            break
            
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
