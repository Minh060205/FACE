from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import io
from PIL import Image
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Update this path if you put the model somewhere else
MODEL_PATH = "./models/face_ann_model.h5"

# Labels must match the order you used when training
PEOPLE = ["chipu", "sontungmtp", "hieuthuhai"]

# load model once on startup
model = load_model(MODEL_PATH)

def preprocess_image(file_stream, img_size=(64, 64)):
    # Read file bytes into OpenCV image (grayscale)
    image = Image.open(io.BytesIO(file_stream.read())).convert('L')
    image = image.resize(img_size)
    img_arr = np.asarray(image).astype('float32') / 255.0
    img_flat = img_arr.flatten()
    # Model expects shape (1, features)
    return np.expand_dims(img_flat, axis=0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        x = preprocess_image(file)
        preds = model.predict(x)
        prob = preds[0]
        top_idx = int(np.argmax(prob))
        label = PEOPLE[top_idx]
        probs = {PEOPLE[i]: float(prob[i]) for i in range(len(PEOPLE))}
        return jsonify({'label': label, 'probs': probs})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
