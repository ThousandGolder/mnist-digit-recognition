# mnist-digit-recognition/test_image_processing.py
import numpy as np
import cv2
from PIL import Image, ImageDraw
import io
import base64
import matplotlib.pyplot as plt

def create_digit_image(digit, save_path='test_digit.png'):
    """Create a clean test digit image"""
    img = Image.new('RGB', (280, 280), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw a digit in the center
    # Simple representation of each digit
    if digit == 0:
        draw.ellipse([80, 80, 200, 200], outline='black', width=20)
    elif digit == 1:
        draw.line([140, 80, 140, 200], fill='black', width=20)
        draw.line([120, 200, 160, 200], fill='black', width=10)
    elif digit == 2:
        draw.arc([80, 80, 200, 140], 0, 180, fill='black', width=20)
        draw.line([80, 140, 200, 200], fill='black', width=20)
        draw.line([80, 200, 200, 200], fill='black', width=20)
    elif digit == 3:
        draw.arc([80, 80, 200, 140], 0, 180, fill='black', width=20)
        draw.arc([80, 140, 200, 200], 180, 360, fill='black', width=20)
    elif digit == 4:
        draw.line([140, 80, 80, 160], fill='black', width=20)
        draw.line([140, 80, 140, 200], fill='black', width=20)
        draw.line([80, 160, 200, 160], fill='black', width=20)
    elif digit == 5:
        draw.line([200, 80, 80, 80], fill='black', width=20)
        draw.line([80, 80, 80, 140], fill='black', width=20)
        draw.arc([80, 140, 200, 200], 180, 360, fill='black', width=20)
    elif digit == 6:
        draw.ellipse([80, 140, 200, 200], outline='black', width=20)
        draw.line([140, 140, 80, 200], fill='black', width=20)
    elif digit == 7:
        draw.line([80, 80, 200, 80], fill='black', width=20)
        draw.line([200, 80, 120, 200], fill='black', width=20)
    elif digit == 8:
        draw.ellipse([80, 80, 200, 140], outline='black', width=20)
        draw.ellipse([80, 140, 200, 200], outline='black', width=20)
    elif digit == 9:
        draw.ellipse([80, 80, 200, 140], outline='black', width=20)
        draw.line([200, 140, 200, 200], fill='black', width=20)
        draw.line([80, 140, 200, 140], fill='black', width=20)
    
    # Save and convert to base64 (like canvas would)
    img.save(save_path)
    
    # Convert to base64
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    return f"data:image/png;base64,{img_str}", img

def preprocess_for_flask(image_data):
    """Same as Flask preprocessing"""
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    
    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert('L')
    
    image_array = np.array(image)
    print(f"Original: [{image_array.min()}, {image_array.max()}]")
    
    # Invert
    image_array = 255 - image_array
    
    # Resize
    image_resized = cv2.resize(image_array, (28, 28), interpolation=cv2.INTER_AREA)
    print(f"After resize: [{image_resized.min()}, {image_resized.max()}]")
    
    # Normalize
    image_resized = image_resized.astype('float32') / 255.0
    print(f"After normalize: [{image_resized.min():.3f}, {image_resized.max():.3f}]")
    
    return image_resized.reshape(1, 28, 28, 1)

# Test all digits
print("Testing image processing for all digits...")
for digit in range(10):
    print(f"\n--- Digit {digit} ---")
    
    # Create test image
    base64_img, pil_img = create_digit_image(digit, f'test_{digit}.png')
    
    # Process it
    processed = preprocess_for_flask(base64_img)
    
    # Show the 28x28 version
    small_img = (processed[0, :, :, 0] * 255).astype(np.uint8)
    
    print(f"Processed shape: {processed.shape}")
    print(f"Mean pixel value: {processed.mean():.3f}")
    print(f"Max pixel value: {processed.max():.3f}")
    
    # Save the 28x28 version
    Image.fromarray(small_img).save(f'test_{digit}_28x28.png')
    
print("\n✅ Test images saved. Check test_0.png, test_0_28x28.png, etc.")

# Show what the model sees
print("\nVisualizing what the model sees for digit 0:")
test_img = preprocess_for_flask(create_digit_image(0)[0])
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow((test_img[0, :, :, 0] * 255).astype(np.uint8), cmap='gray')
plt.title('What model sees (28x28)')
plt.axis('off')
plt.show()