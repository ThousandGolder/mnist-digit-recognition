# mnist-digit-recognition/app/app.py
"""
MNIST Digit Recognition Web Application
Simplified version with all fixes
"""
import os
import sys
import time
import numpy as np
import tensorflow as tf
import cv2
import base64
import io
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global variable for model
model = None

def load_model():
    """Load model with proper error handling"""
    global model
    if model is None:
        try:
            print("⏳ Loading CNN model...")
            
            # Try multiple possible paths
            possible_paths = [
                'models/cnn_final_model.keras',           # Relative to project root
                os.path.join('models', 'cnn_final_model.keras'),  # Absolute
                'cnn_final_model.keras',                  # Current directory
            ]
            
            model_loaded = False
            for model_path in possible_paths:
                if os.path.exists(model_path):
                    print(f"🔍 Found model at: {model_path}")
                    model = tf.keras.models.load_model(model_path)
                    print(f"✅ Model loaded successfully!")
                    
                    # Warm up the model
                    print("🔥 Warming up model...")
                    dummy_input = np.random.random((1, 28, 28, 1)).astype('float32')
                    model.predict(dummy_input, batch_size=1, verbose=0)
                    print("✅ Model warmed up!")
                    
                    model_loaded = True
                    break
            
            if not model_loaded:
                print("⚠️  No model file found. Using mock predictions.")
                model = None
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("⚠️  Falling back to mock predictions")
            model = None
    
    return model

def preprocess_image(image_data):
    """Process base64 image data for model prediction"""
    try:
        # Decode base64 image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image = np.array(image.convert('L'))
        
        # Resize to 28x28
        image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Invert colors (white digit on black background)
        image = 255 - image
        
        # Normalize to [0, 1]
        image = image.astype('float32') / 255.0
        
        # Add batch and channel dimensions
        image = image.reshape(1, 28, 28, 1)
        
        return image
        
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def mock_prediction():
    """Generate realistic mock predictions"""
    # Simulate processing
    time.sleep(0.1)
    
    # Create realistic probabilities
    true_digit = np.random.randint(0, 10)
    probs = np.random.rand(10) * 0.2
    probs[true_digit] = np.random.uniform(0.7, 0.95)
    probs = probs / probs.sum()  # Normalize
    
    return probs

# ===== ROUTES =====

@app.route('/favicon.ico')
def favicon():
    """Fix favicon error - return no content"""
    return '', 204

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle digit prediction"""
    start_time = time.time()
    
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image data received'
            })
        
        # Preprocess the image
        processed_image = preprocess_image(data['image'])
        
        if processed_image is None:
            return jsonify({
                'success': False,
                'error': 'Failed to process image'
            })
        
        # Make prediction
        if model is not None:
            predictions = model.predict(processed_image, batch_size=1, verbose=0)
            using_mock = False
        else:
            # Use mock predictions
            predictions = mock_prediction()
            using_mock = True
        
        predicted_digit = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_digit] * 100)
        
        # Get top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        top_3_confidences = (predictions[0][top_3_indices] * 100).tolist()
        
        total_time = time.time() - start_time
        
        return jsonify({
            'success': True,
            'prediction': predicted_digit,
            'confidence': round(confidence, 2),
            'top_predictions': [
                {'digit': int(top_3_indices[0]), 'confidence': round(top_3_confidences[0], 2)},
                {'digit': int(top_3_indices[1]), 'confidence': round(top_3_confidences[1], 2)},
                {'digit': int(top_3_indices[2]), 'confidence': round(top_3_confidences[2], 2)}
            ],
            'processing_time': round(total_time, 3),
            'message': f'Predicted: {predicted_digit} ({confidence:.2f}% confidence)',
            'using_mock': using_mock
        })
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/test', methods=['GET'])
def test():
    """Test endpoint"""
    return jsonify({
        'status': 'Server is running',
        'model_loaded': model is not None,
        'timestamp': time.time()
    })

@app.route('/clear', methods=['POST'])
def clear_canvas():
    """Clear canvas endpoint"""
    return jsonify({'success': True, 'message': 'Canvas cleared'})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 MNIST Digit Recognition Web Application")
    print("="*60)
    
    # Try to load model
    load_model()
    
    if model is None:
        print("⚠️  Using MOCK predictions (no model file found)")
        print("ℹ️  To use real predictions, create a model file:")
        print("   1. Run: python create_model.py")
        print("   2. Restart this server")
    else:
        print("✅ Real model loaded successfully!")
    
    print(f"🌐 Running on: http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, host='127.0.0.1', port=5000)