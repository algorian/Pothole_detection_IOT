import os
import torch
import cv2
import threading
import firebase_admin
from firebase_admin import credentials, storage
from datetime import datetime
from ultralytics import YOLO

# Firebase setup
cred = credentials.Certificate('cred.json')  # Replace with your Firebase JSON key
firebase_admin.initialize_app(cred, {'storageBucket': 'rpd2-89523.appspot.com'})  # Replace with your Firebase bucket

# Load YOLOv11 model
MODEL_PATH = "best.pt"  # Change this if needed
model = YOLO(MODEL_PATH)

# Webcam parameters
FRAME_SKIP = 10  # Process every nth frame
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Known object size for scale (e.g., a 1-meter object)
KNOWN_OBJECT_SIZE_METERS = 1  # Adjust this based on your calibration object
KNOWN_OBJECT_PIXELS = 100  # The bounding box width in pixels of the known object

# Calculate scale factor (real-world units per pixel)
scale_factor = KNOWN_OBJECT_SIZE_METERS / KNOWN_OBJECT_PIXELS

# Folder for saving frames
output_folder = os.path.join(os.getcwd(), "pothole_frames")

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Initialize video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# Check if webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

frame_count = 0  # Counter for frame skipping
current_frame = None
lock = threading.Lock()

def read_frames():
    global current_frame
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            with lock:
                current_frame = frame

# Start frame capture thread
thread = threading.Thread(target=read_frames, daemon=True)
thread.start()

# Function to upload image to Firebase Storage
def upload_to_firebase(image_path):
    bucket = storage.bucket()
    blob = bucket.blob(f"potholes/{os.path.basename(image_path)}")
    blob.upload_from_filename(image_path)
    print(f"Image uploaded to Firebase: {image_path}")
    os.remove(image_path)  # Delete the file after uploading

try:
    while True:
        with lock:
            if current_frame is None:
                continue
            frame = current_frame.copy()

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue  # Skip frames for efficiency

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (320, 240))

        # Run YOLO inference
        results = model(small_frame)

        # Flag to track if any detection is made
        detection_made = False

        # Process and save detections
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
                
                # Calculate width and height of the bounding box in pixels
                width_pixels = x2 - x1
                height_pixels = y2 - y1
                
                # Convert to real-world dimensions (meters)
                width_meters = width_pixels * scale_factor
                height_meters = height_pixels * scale_factor

                # Draw green border around the pothole
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Add text for dimensions and label
                label = f"Pothole: {width_meters:.2f}m x {height_meters:.2f}m"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Save the processed frame with a timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"{timestamp}.jpg"
                file_path = os.path.join(output_folder, filename)
                cv2.imwrite(file_path, frame)  # Save the processed frame as an image

                # Upload the saved image to Firebase Storage
                upload_to_firebase(file_path)
                
                # Mark that a detection was made
                detection_made = True

        # If no detection was made, do not print anything
        if not detection_made:
            continue

        # Optional: You can still wait for 'q' key press to break the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error: {e}")

finally:
    cap.release()
    cv2.destroyAllWindows()
