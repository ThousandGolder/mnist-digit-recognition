# mnist-digit-recognition/app/app_final.py
"""
MNIST Digit Recognition - Complete Web Application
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
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = None
def load_model():
    """Load the trained CNN model"""
    global model
    if model is None:
        try:
            print("🚀 Loading MNIST CNN model...")
            model_path = os.path.join(project_root, 'models', 'cnn_final_model.keras')
            model = tf.keras.models.load_model(model_path)
            
            # Warm up the model
            dummy = np.random.random((1, 28, 28, 1)).astype('float32')
            model.predict(dummy, verbose=0)
            
            print(f"✅ Model loaded successfully!")
            print(f"   Accuracy: 99.26% | Parameters: {model.count_params():,}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            model = None
    
    return model

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_data):
    """Process canvas image for MNIST model"""
    try:
        # Extract base64 data
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode and open image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to grayscale
        image = image.convert('L')
        image_array = np.array(image)
        
        # Invert colors: black on white → white on black (MNIST format)
        image_array = 255 - image_array
        
        # Resize to 28x28
        image_resized = cv2.resize(image_array, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Normalize to [0, 1]
        image_resized = image_resized.astype('float32') / 255.0
        
        # Add batch and channel dimensions
        image_final = image_resized.reshape(1, 28, 28, 1)
        
        return image_final
        
    except Exception as e:
        print(f"❌ Image processing error: {e}")
        return None

# ===== ROUTES =====

@app.route('/favicon.ico')
def favicon():
    """Prevent favicon errors"""
    return '', 204

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle digit prediction from canvas"""
    start_time = time.time()
    
    # Ensure model is loaded
    if model is None:
        load_model()
        if model is None:
            return jsonify({'success': False, 'error': 'Model not available'})
    
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data received'})
        
        # Process the image
        processed_image = preprocess_image(data['image'])
        
        if processed_image is None:
            return jsonify({'success': False, 'error': 'Failed to process image'})
        
        # Check if image is too faint
        if processed_image.max() < 0.1:
            return jsonify({
                'success': False, 
                'error': 'Image too faint. Please draw a thicker/darker digit.'
            })
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        
        # Get results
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
            'probabilities': (predictions[0] * 100).tolist(),
            'top_predictions': [
                {'digit': int(top_3_indices[0]), 'confidence': round(top_3_confidences[0], 2)},
                {'digit': int(top_3_indices[1]), 'confidence': round(top_3_confidences[1], 2)},
                {'digit': int(top_3_indices[2]), 'confidence': round(top_3_confidences[2], 2)}
            ],
            'processing_time': round(total_time, 3),
            'message': f'Predicted: {predicted_digit} ({confidence:.1f}% confidence)'
        })
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle image file upload"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        # Secure filename and save
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Convert to base64 for prediction
        with open(filepath, 'rb') as f:
            image_bytes = f.read()
            image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        return jsonify({
            'success': True,
            'message': 'File uploaded successfully',
            'filename': filename,
            'image': f'data:image/png;base64,{image_b64}',
            'url': f'/static/uploads/{filename}'
        })
    
    return jsonify({'success': False, 'error': 'File type not allowed'})

@app.route('/clear', methods=['POST'])
def clear_canvas():
    """Clear canvas endpoint"""
    return jsonify({'success': True, 'message': 'Canvas cleared'})

@app.route('/model-info')
def model_info():
    """Get model information"""
    return jsonify({
        'success': True,
        'name': 'CNN for MNIST',
        'accuracy': 99.26,
        'parameters': 225034,
        'input_shape': [28, 28, 1],
        'classes': 10,
        'description': 'Convolutional Neural Network trained on MNIST dataset'
    })

@app.route('/test-connection')
def test_connection():
    """Test endpoint"""
    return jsonify({
        'success': True,
        'status': 'Server is running',
        'model_loaded': model is not None,
        'timestamp': time.time()
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎯 MNIST Digit Recognition System")
    print("="*60)
    
    # Load model
    load_model()
    
    print(f"\n📁 Static files: {app.static_folder}")
    print(f"📁 Templates: {app.template_folder}")
    print(f"📁 Uploads: {app.config['UPLOAD_FOLDER']}")
    print(f"\n🌐 Access at: http://localhost:5000")
    print("="*60)
    print("💡 Tips: Draw THICK, DARK digits for best results!")
    print("="*60)
    
    app.run(debug=True, host='127.0.0.1', port=5000)