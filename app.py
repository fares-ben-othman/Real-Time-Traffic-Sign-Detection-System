from flask import Flask, render_template, request, jsonify, url_for
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)

# Define static folder for uploaded images
UPLOAD_FOLDER = './static/images/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load your object detection model
model = load_model("modeli_50.h5")

# Define preprocessing functions
def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def equalize(img):
    return cv2.equalizeHist(img)

def preprocessing(img):
    img = grayscale(img)
    img = equalize(img)
    img = img / 255  # Normalize
    return img

# Class names mapping
def getClassName(classNo):
    classes = {
        0: 'Speed Limit 20 km/h',
        1: 'Speed Limit 30 km/h',
        2: 'Speed Limit 50 km/h',
        3: 'Speed Limit 60 km/h',
        4: 'Speed Limit 70 km/h',
        5: 'Speed Limit 80 km/h',
        6: 'End of Speed Limit 80 km/h',
        7: 'Speed Limit 100 km/h',
        8: 'Speed Limit 120 km/h',
        9: 'No passing',
        10: 'No passing for vechiles over 3.5 metric tons',
        11: 'Right-of-way at the next intersection',
        12: 'Priority road',
        13: 'Yield',
        14: 'Stop',
        15: 'No vechiles',
        16: 'Vechiles over 3.5 metric tons prohibited',
        17: 'No entry',
        18: 'General caution',
        19: 'Dangerous curve to the left',
        20: 'Dangerous curve to the right',
        21: 'Double curve',
        22: 'Bumpy road',
        23: 'Slippery road',
        24: 'Road narrows on the right',
        25: 'Road work',
        26: 'Traffic signals',
        27: 'Pedestrians',
        28: 'Children crossing',
        29: 'Bicycles crossing',
        30: 'Beware of ice/snow',
        31: 'Wild animals crossing',
        32: 'End of all speed and passing limits',
        33: 'Turn right ahead',
        34: 'Turn left ahead',
        35: 'Ahead only',
        36: 'Go straight or right',
        37: 'Go straight or left',
        38: 'Keep right',
        39: 'Keep left',
        40: 'Roundabout mandatory',
        41: 'End of no passing',
        42: 'End of no passing by vechiles over 3.5 metric tons'
    }
    return classes.get(classNo, 'Unknown')
def start_detection():
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    # Font for displaying text
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    threshold = 0.8  # Set your threshold for prediction confidence
    
    while True:
        # Read image from webcam
        success, imgOrignal = cap.read()
        if not success:
            break
        
        # Process image
        img = cv2.resize(imgOrignal, (32, 32))
        img = preprocessing(img)
        img = img.reshape(1, 32, 32, 1)
        
        # Predict image
        predictions = model.predict(img)
        classIndex = np.argmax(predictions)
        probabilityValue = np.amax(predictions)
        
        if probabilityValue > threshold:
            className = getClassName(classIndex)
            cv2.putText(imgOrignal, f"CLASS: {className}", (20, 35), font, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(imgOrignal, f"PROBABILITY: {round(probabilityValue * 100, 2)}%", (20, 75), font, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("Result", imgOrignal)
        
        # Check for key press to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
# Route for index page
@app.route('/')
def index():
    return render_template('index.html')

# Route for starting webcam detection
@app.route('/start_model', methods=['POST'])
def start_model():
    message = start_detection()
    if isinstance(message, str):
        return jsonify({'error': message}), 400
    return render_template('index.html')

# Route for image upload and prediction
@app.route('/upload_image', methods=['POST'])
def upload_image():
    # Ensure an image file is in the request
    if 'imagefile' not in request.files:
        return render_template('index.html', prediction="No file in request"), 400
    
    imagefile = request.files['imagefile']
    if imagefile.filename == '':
        return render_template('index.html', prediction="No file selected"), 400
    
    # Secure the filename and save the image
    filename = secure_filename(imagefile.filename)
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    imagefile.save(image_path)
    
    # Read and preprocess the image
    img = cv2.imread(image_path)
    if img is None:
        return render_template('index.html', prediction="Invalid image"), 400
    
    img_resized = cv2.resize(img, (32, 32))
    img_preprocessed = preprocessing(img_resized)
    img_reshaped = img_preprocessed.reshape(1, 32, 32, 1)
    
    # Predict the class
    predictions = model.predict(img_reshaped)
    classIndex = np.argmax(predictions)
    probabilityValue = np.amax(predictions)
    
    # Get class name and probability
    className = getClassName(classIndex)
    probability = probabilityValue * 100
    
    # Prediction result
    prediction_result = f"{className} ({probability:.2f}%)"
    
    # Get the URL for the uploaded image
    image_url = url_for('static', filename=f"images/{filename}")
    
    # Render the index page with the prediction and image URL
    return render_template('index.html', image_url=image_url, prediction=prediction_result)

if __name__ == '__main__':
    app.run(debug=True)

