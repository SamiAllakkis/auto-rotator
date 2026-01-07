import os
from PIL import Image
import numpy as np
import cv2
import onnxruntime as ort
import requests

# Paths
input_folder = "input_images"
output_folder = "output_images"
os.makedirs(output_folder, exist_ok=True)

# Download ONNX model if missing
model_url = "https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/resolve/main/orientation_model_v2_0.9882.onnx"
model_path = "orientation_model_v2_0.9882.onnx"

if not os.path.exists(model_path):
    print("Downloading ONNX model...")
    r = requests.get(model_url, stream=True)
    with open(model_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Model downloaded.")

# Load ONNX model
session = ort.InferenceSession(model_path)

# Preprocessing helper
def preprocess(image):
    image = image.resize((384, 384))  # model expects 384x384
    img_array = np.array(image).astype(np.float32) / 255.0
    img_array = img_array.transpose(2, 0, 1)  # HWC -> CHW
    img_array = np.expand_dims(img_array, axis=0)  # add batch
    return img_array

# Process all images
for filename in os.listdir(input_folder):
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
        continue

    input_path = os.path.join(input_folder, filename)
    image = Image.open(input_path).convert("RGB")
    input_array = preprocess(image)

    # ONNX inference
    inputs = {session.get_inputs()[0].name: input_array}
    outputs = session.run(None, inputs)
    pred = np.argmax(outputs[0])
    rotation = pred * 90

    if rotation == 0:
        print(f"{filename}: upright, no rotation needed ✅")
        continue

    # Rotate image using OpenCV
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    rotate_code = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE
    }[rotation]
    img_cv_rotated = cv2.rotate(img_cv, rotate_code)

    # Save rotated image
    output_path = os.path.join(output_folder, filename)
    cv2.imwrite(output_path, img_cv_rotated)
    print(f"{filename}: rotated {rotation}°, saved to output_images 🔄")
