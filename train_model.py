# mnist-digit-recognition/train_model.py
import tensorflow as tf
import numpy as np
import time
from tensorflow import keras
import os

print("Loading MNIST dataset...")
# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

# Preprocess the data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

print("\nCreating CNN model...")
# Create a CNN model for MNIST
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(f"Model parameters: {model.count_params():,}")

# Train the model
print("\n" + "="*60)
print("Training the model...")
print("="*60)

start_time = time.time()

history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

training_time = time.time() - start_time
print(f"\nTraining completed in {training_time:.1f} seconds")

# Evaluate the model
print("\nEvaluating on test set...")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Save the trained model
os.makedirs('models', exist_ok=True)
model.save('models/cnn_final_model.keras')
print(f"\n✅ Model saved to: models/cnn_final_model.keras")

# Save training history
import pandas as pd
history_df = pd.DataFrame(history.history)
history_df.to_csv('models/training_history.csv', index=False)
print("📊 Training history saved")

# Make some test predictions
print("\nSample predictions:")
sample_images = x_test[:5]
predictions = model.predict(sample_images)

for i in range(5):
    predicted = np.argmax(predictions[i])
    actual = y_test[i]
    confidence = predictions[i][predicted] * 100
    correct = "✅" if predicted == actual else "❌"
    print(f"  Sample {i+1}: Predicted {predicted} ({confidence:.1f}%) | Actual: {actual} {correct}")