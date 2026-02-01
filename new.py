import os
import cv2
import threading
import torch
import firebase_admin
from firebase_admin import credentials, storage
from datetime import datetime
from ultralytics import YOLO

# Firebase setup
cred = credentials.Certificate('cred.json')  # Your Firebase service account key
firebase_admin.initialize_app(cred, {
    'storageBucket': 'rpd2-89523.appspot.com'  # Replace with your actual Firebase bucket
})

# Load YOLO model
MODEL_PATH = "best.pt"  # Path to your trained YOLOv8 model
model = YOLO(MODEL_PATH)

# Webcam parameters
FRAME_SKIP = 10  # Process every nth frame
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Real-world reference
KNOWN_OBJECT_SIZE_METERS = 1  # Real size of calibration object (e.g. 1 meter)
KNOWN_OBJECT_PIXELS = 100     # Pixel width of calibration object in image
scale_factor = KNOWN_OBJECT_SIZE_METERS / KNOWN_OBJECT_PIXELS  # meters per pixel

# Output folder
output_folder = os.path.join(os.getcwd(), "pothole_frames")
os.makedirs(output_folder, exist_ok=True)

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

frame_count = 0
current_frame = None
lock = threading.Lock()

# Thread to constantly read frames
def read_frames():
    global current_frame
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            with lock:
                current_frame = frame

# Start frame reader
thread = threading.Thread(target=read_frames, daemon=True)
thread.start()

# Upload to Firebase
def upload_to_firebase(image_path):
    bucket = storage.bucket()
    blob = bucket.blob(f"potholes/{os.path.basename(image_path)}")
    blob.upload_from_filename(image_path)
    print(f"Image uploaded: {image_path}")
    os.remove(image_path)

# Main loop
try:
    while True:
        with lock:
            if current_frame is None:
                continue
            frame = current_frame.copy()

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue

        # Run detection on full-res frame
        results = model(frame)
        detection_made = False

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]

                if class_name.lower() != "pothole":
                    continue  # Only detect potholes

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width_pixels = x2 - x1
                height_pixels = y2 - y1

                width_meters = width_pixels * scale_factor
                height_meters = height_pixels * scale_factor

                # Draw box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Pothole: {width_meters:.2f}m x {height_meters:.2f}m"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Save and upload
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"{timestamp}.jpg"
                file_path = os.path.join(output_folder, filename)
                cv2.imwrite(file_path, frame)
                upload_to_firebase(file_path)

                detection_made = True

        # Optional display for debugging (can be removed in production)
        if detection_made:
            cv2.imshow("Pothole Detection", frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error: {e}")

finally:
    cap.release()
    cv2.destroyAllWindows()
