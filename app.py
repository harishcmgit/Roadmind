from flask import Flask, request, render_template, redirect, url_for, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
from collections import Counter
import os

app = Flask(__name__, template_folder='.', static_folder='static')

# Load the YOLOv8 model
model = YOLO('yolov8n.pt')  # Use your own trained model if needed

# Directories for storing uploaded and processed images
UPLOAD_FOLDER = 'static/uploads'
PROCESSED_FOLDER = 'static/processed'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Function to detect and annotate objects in images
def detect_and_annotate(image_path, model, confidence_threshold=0.5):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = model(img)
    vehicle_counts = Counter()
    annotated_img = img.copy()

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            cls = int(box.cls[0])
            label = model.names[cls]

            if conf >= confidence_threshold:
                vehicle_counts[label] += 1
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_img, f"{label} ({conf:.2f})",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    return annotated_img, vehicle_counts

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/uploadfile')
def upload_page():
    return render_template('uploadfile.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Save uploaded file
    input_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(input_path)

    # Process the image
    annotated_img, vehicle_counts = detect_and_annotate(input_path, model)

    # Save the annotated image
    output_filename = f"output_{file.filename}"
    output_path = os.path.join(PROCESSED_FOLDER, output_filename)
    cv2.imwrite(output_path, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))

    # Prepare results
    total_objects = sum(vehicle_counts.values())
    total_vehicles = sum(1 for label in vehicle_counts if label != 'person')
    total_pedestrians = vehicle_counts.get('person', 0)
    traffic_state = "Less Dense" if total_vehicles < 5 else "Dense"


    results = {
        'image_url': f"/{output_path}",
        'objects': [{'id': f"Object {i+1}", 'category': label} for i, (label, _) in enumerate(vehicle_counts.items())],
        'total_pedestrians': total_pedestrians,
        'total_vehicles': total_vehicles,
        'total_objects': total_objects,
        'traffic_state': traffic_state
    }
    return render_template('results.html', **results)

    '''return jsonify({
        'redirect_url': url_for('results_page', filename=output_filename),
        'image_url': f"/static/processed/{output_filename}".replace('\\', '/'),
        'total_pedestrians': total_pedestrians,
        'total_vehicles': total_vehicles,
        'total_objects': total_objects,
        'traffic_state': traffic_state
    })

@app.route('/results/<filename>')
def results_page(filename):
    image_url = f"/static/processed/{filename}".replace('\\', '/')
    return render_template('results.html', image_url=image_url)'
'''


if __name__ == '__main__':
    app.run(debug=True)