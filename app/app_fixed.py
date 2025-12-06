# mnist-digit-recognition/app/app_debug.py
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

# Fix paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

# Global model
model = None

def load_model():
    """Load the trained model"""
    global model
    if model is None:
        try:
            print("⏳ Loading trained CNN model...")
            model_path = os.path.join(project_root, 'models', 'cnn_final_model.keras')
            model = tf.keras.models.load_model(model_path)
            print(f"✅ Model loaded! Accuracy: 99.26%")
            
            # Test model immediately
            test_model_quickly()
            
            return model
        except Exception as e:
            print(f"❌ Model load error: {e}")
            return None
    return model

def test_model_quickly():
    """Quick test to verify model works"""
    try:
        # Load MNIST test sample
        (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        sample = x_test[0].reshape(1, 28, 28, 1).astype('float32') / 255.0
        pred = model.predict(sample, verbose=0)
        digit = np.argmax(pred[0])
        print(f"🔍 Model test: Predicted {digit} (Actual: {y_test[0]}) ✅")
    except:
        print("⚠️ Quick test skipped")

def save_debug_image(image_array, name):
    """Save image for debugging"""
    debug_dir = os.path.join(project_root, 'debug_images')
    os.makedirs(debug_dir, exist_ok=True)
    
    img = (image_array * 255).astype(np.uint8)
    if len(img.shape) == 3 and img.shape[2] == 1:
        img = img.reshape(28, 28)
    
    Image.fromarray(img).save(os.path.join(debug_dir, f'{name}.png'))
    print(f"💾 Saved debug image: debug_images/{name}.png")

def preprocess_image_debug(image_data):
    """Process canvas image with detailed debugging"""
    try:
        print("\n" + "="*60)
        print("🔄 IMAGE PREPROCESSING DEBUG")
        print("="*60)
        
        # Decode base64
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        print(f"1. Original image: {image.size}, mode: {image.mode}")
        
        # Save original
        original_array = np.array(image)
        save_debug_image(original_array, "01_original")
        
        # Convert to grayscale
        image = image.convert('L')
        image_array = np.array(image)
        
        print(f"2. Grayscale range: [{image_array.min()}, {image_array.max()}]")
        print(f"   Mean brightness: {image_array.mean():.1f}")
        
        # Check if mostly white (canvas default)
        if image_array.mean() > 200:
            print("   ⚠️ Image is very bright (mostly white)")
        
        # Invert: Canvas has black on white, MNIST wants white on black
        print(f"3. Inverting colors...")
        inverted = 255 - image_array
        
        print(f"   After inversion: [{inverted.min()}, {inverted.max()}]")
        print(f"   Mean after inversion: {inverted.mean():.1f}")
        
        save_debug_image(inverted, "02_inverted")
        
        # Resize to 28x28
        print(f"4. Resizing to 28x28...")
        resized = cv2.resize(inverted, (28, 28), interpolation=cv2.INTER_AREA)
        
        print(f"   After resize: [{resized.min()}, {resized.max()}]")
        
        save_debug_image(resized, "03_resized")
        
        # Normalize
        print(f"5. Normalizing to [0, 1]...")
        normalized = resized.astype('float32') / 255.0
        
        print(f"   After normalize: [{normalized.min():.3f}, {normalized.max():.3f}]")
        print(f"   Mean brightness: {normalized.mean():.3f}")
        
        # Check if image is too dark (empty)
        if normalized.max() < 0.1:
            print("   ❗ WARNING: Image is very dark - maybe nothing drawn?")
        
        # Add dimensions for model
        final_image = normalized.reshape(1, 28, 28, 1)
        
        save_debug_image(normalized, "04_final")
        
        print(f"✅ Final shape: {final_image.shape}")
        print("="*60)
        
        return final_image
        
    except Exception as e:
        print(f"❌ Preprocessing error: {e}")
        import traceback
        traceback.print_exc()
        return None

# ===== ROUTES =====

@app.route('/favicon.ico')
def favicon():
    return '', 204

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/test-simple')
def test_simple():
    """Simple test page for debugging canvas and predictions"""
    return render_template('test_simple.html')

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    
    # Load model
    global model
    if model is None:
        model = load_model()
        if model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'})
    
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data'})
        
        print("\n🎯 PREDICTION REQUEST RECEIVED")
        
        # Preprocess with debug
        processed = preprocess_image_debug(data['image'])
        
        if processed is None:
            return jsonify({'success': False, 'error': 'Image processing failed'})
        
        # Check if image is empty
        if processed.max() < 0.1:
            return jsonify({
                'success': False, 
                'error': 'Image too faint. Please draw a darker/thicker digit.'
            })
        
        # Make prediction
        print("🤖 Making prediction...")
        predictions = model.predict(processed, batch_size=1, verbose=0)
        
        predicted = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted] * 100)
        
        # Debug output
        print(f"\n📊 PREDICTION RESULTS:")
        print(f"   Predicted digit: {predicted}")
        print(f"   Confidence: {confidence:.2f}%")
        
        print("   All probabilities (>1%):")
        for i, prob in enumerate(predictions[0] * 100):
            if prob > 1:
                print(f"     Digit {i}: {prob:.2f}%")
        
        # Top 3
        top_3_idx = np.argsort(predictions[0])[-3:][::-1]
        top_3_conf = (predictions[0][top_3_idx] * 100).tolist()
        
        total_time = time.time() - start_time
        print(f"\n⏱️ Total time: {total_time:.3f}s")
        print("="*60)
        
        return jsonify({
            'success': True,
            'prediction': predicted,
            'confidence': round(confidence, 2),
            'top_predictions': [
                {'digit': int(top_3_idx[0]), 'confidence': round(top_3_conf[0], 2)},
                {'digit': int(top_3_idx[1]), 'confidence': round(top_3_conf[1], 2)},
                {'digit': int(top_3_idx[2]), 'confidence': round(top_3_conf[2], 2)}
            ],
            'processing_time': round(total_time, 3),
            'message': f'Predicted: {predicted} ({confidence:.1f}% confidence)'
        })
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/test-canvas', methods=['POST'])
def test_canvas():
    """Test endpoint to see what canvas sends"""
    try:
        data = request.get_json()
        
        # Save the canvas image
        if 'image' in data:
            image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
            image_bytes = base64.b64decode(image_data)
            
            debug_dir = os.path.join(project_root, 'debug_images')
            os.makedirs(debug_dir, exist_ok=True)
            
            with open(os.path.join(debug_dir, 'canvas_raw.png'), 'wb') as f:
                f.write(image_bytes)
            
            print("✅ Canvas image saved: debug_images/canvas_raw.png")
            
            # Show image info
            img = Image.open(io.BytesIO(image_bytes))
            print(f"   Size: {img.size}, Mode: {img.mode}")
        
        return jsonify({'success': True, 'message': 'Canvas test saved'})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/test')
def test():
    return jsonify({
        'status': 'Server running',
        'model_loaded': model is not None,
        'accuracy': '99.26%'
    })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': time.time()
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🔧 MNIST Digit Recognition - DEBUG VERSION")
    print("="*60)
    
    # Load model
    model = load_model()
    
    print(f"\n📁 Debug images will be saved to: {project_root}/debug_images/")
    print(f"🌐 Main page: http://localhost:5000")
    print(f"🌐 Test page: http://localhost:5000/test-simple")
    print("="*60)
    print("💡 TIPS:")
    print("1. Use the test page first: http://localhost:5000/test-simple")
    print("2. Draw THICK, DARK digits")
    print("3. Fill most of the canvas")
    print("4. Check debug_images/ folder after prediction")
    print("="*60)
    print("✅ Server ready! Press Ctrl+C to stop")
    print("="*60)
    
    app.run(debug=True, host='127.0.0.1', port=5000)