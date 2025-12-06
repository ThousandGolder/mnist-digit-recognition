# mnist-digit-recognition/run_test.py
import os
import sys

# Add current directory to path
sys.path.insert(0, os.getcwd())

print("Testing imports...")

try:
    import tensorflow as tf
    print("✅ TensorFlow:", tf.__version__)
except ImportError as e:
    print("❌ TensorFlow not installed:", e)
    sys.exit(1)

try:
    import flask
    print("✅ Flask:", flask.__version__)
except ImportError as e:
    print("❌ Flask not installed:", e)
    sys.exit(1)

try:
    import numpy as np
    print("✅ NumPy:", np.__version__)
except ImportError as e:
    print("❌ NumPy not installed:", e)
    sys.exit(1)

print("\nTesting model file...")
model_path = os.path.join('models', 'cnn_final_model.keras')
if os.path.exists(model_path):
    print(f"✅ Model found: {model_path}")
    print(f"   Size: {os.path.getsize(model_path):,} bytes")
else:
    print(f"❌ Model not found at: {model_path}")

print("\nTesting templates...")
template_path = os.path.join('app', 'templates', 'index.html')
if os.path.exists(template_path):
    print(f"✅ Template found: {template_path}")
else:
    print(f"❌ Template not found at: {template_path}")

print("\n" + "="*60)
print("To run the app:")
print("cd /d/Iv\\ Years/Machine\\ Learning/project/mnist-digit-recognition")
print("python app/app_fixed.py")
print("="*60)