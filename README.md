# 🧭 Image Orientation Detection & Auto-Rotator

Automatically detects whether an image is rotated (0°, 90°, 180°, 270°) and rotates it back to upright **only if needed**.  
Designed for **car / parking-lot images** where EXIF data or visible lines are unreliable.

---

## ⚙️ How it works

1. A pretrained **deep learning model** predicts image orientation  
2. Upright images are skipped  
3. Rotated images are corrected and saved  

Runs fully headless (terminal only).

---

## 🤖 Model

- Deep Image Orientation Detection (ONNX)
- Accuracy: ~98.8%
- Input size: 384×384
- Classes: 0°, 90°, 180°, 270°
- Source: Hugging Face

---

## 📁 Folder structure
```bash
├── orientation_detection.py
├── README.md
├── input_images/
│ └── images_here.webp 
└── output_images/
└── rotated_images_only/
```

---

## 🖼️ Supported formats

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`
- `.webp`

---

## 📦 Installation

```bash
pip install numpy pillow opencv-python onnxruntime requests
```

## ▶️ Usage

```bash
python3 orientation_detection.py
