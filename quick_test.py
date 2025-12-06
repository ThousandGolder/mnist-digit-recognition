# mnist-digit-recognition/quick_test.py
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw

# Load the trained model
model = tf.keras.models.load_model('models/cnn_final_model.keras')

# Create a simple test digit (0)
img = Image.new('L', (28, 28), color=0)  # Black background
draw = ImageDraw.Draw(img)
draw.ellipse([4, 4, 24, 24], outline=255, width=3)  # White circle (digit 0)

# Convert to array
img_array = np.array(img).astype('float32') / 255.0
img_array = img_array.reshape(1, 28, 28, 1)

# Predict
pred = model.predict(img_array, verbose=0)
digit = np.argmax(pred[0])
confidence = pred[0][digit] * 100

print(f"✅ Model test: Should predict 0")
print(f"   Predicted: {digit} with {confidence:.1f}% confidence")
print(f"   All probabilities: {[f'{p*100:.1f}%' for p in pred[0]]}")

# Test with random MNIST samples
print("\n✅ Testing with real MNIST samples:")
(x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
for i in range(5):
    sample = x_train[i].reshape(1, 28, 28, 1).astype('float32') / 255.0
    pred = model.predict(sample, verbose=0)
    digit = np.argmax(pred[0])
    print(f"   Sample {i}: Actual={y_train[i]}, Predicted={digit} {'✅' if digit == y_train[i] else '❌'}")