import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, models

import cv2
from PIL import Image
from flask import Flask, request, jsonify
from ultralytics import YOLO

# ======================================================
# PATHS
# ======================================================
YOLO_MODEL_PATH = r"D:\Mini_project\AquaSight\.venv\yolooBB\yolo_outputs\fish_species_obb\weights\best.pt"
FRESHNESS_MODEL_PATH = r"D:\Mini_project\AquaSight\.venv\runs\exp_20251203_182206\best_model.pth"

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
CROP_DIR = BASE_DIR / "crops"
ANNOTATED_DIR = BASE_DIR / "annotated"

UPLOAD_DIR.mkdir(exist_ok=True)
CROP_DIR.mkdir(exist_ok=True)
ANNOTATED_DIR.mkdir(exist_ok=True)

# ======================================================
# DEVICE
# ======================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ======================================================
# LOAD YOLO MODEL
# ======================================================
yolo_model = YOLO(YOLO_MODEL_PATH)
print("YOLO model loaded")

# ======================================================
# LOAD FRESHNESS MODEL
# ======================================================
NUM_CLASSES = 4

fresh_model = models.resnet18(weights=None)
fresh_model.fc = nn.Linear(fresh_model.fc.in_features, NUM_CLASSES)

fresh_model.load_state_dict(torch.load(FRESHNESS_MODEL_PATH, map_location=DEVICE))
fresh_model.to(DEVICE)
fresh_model.eval()

CLASS_NAMES = [
    "Fresh_Eyes",
    "Fresh_Gills",
    "Nonfresh_Eyes",
    "Nonfresh_Gills"
]

YOLO_CLASS_NAMES = [
    "Coin",
    "Catla",
    "Keluthi",
    "Mirugal",
    "Pasaa",
    "Rohu",
    "Eye",
    "Fresh_Eye",
    "Non_Fresh_Eye"
]

print("Freshness model loaded")

# ======================================================
# FRESHNESS CLASSIFICATION
# ======================================================
def classify_crop(img_cv):
    img_cv = cv2.resize(img_cv, (224, 224), interpolation=cv2.INTER_LANCZOS4)

    lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    img_cv = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    kernel = [[0, -1, 0],
              [-1, 5, -1],
              [0, -1, 0]]
    kernel = torch.tensor(kernel, dtype=torch.float32).numpy()
    img_cv = cv2.filter2D(img_cv, -1, kernel)

    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = fresh_model(img_tensor)
        probs = torch.softmax(output, dim=1)
        cls_idx = torch.argmax(probs).item()

    raw_label = CLASS_NAMES[cls_idx]
    confidence = float(probs[0][cls_idx])

    final_label = "Fresh" if raw_label.startswith("Fresh") else "Non-Fresh"

    return final_label, confidence

# ======================================================
# DETECT SPECIES + EYE
# ======================================================
def detect_objects(image):
    results = yolo_model.predict(image, task="obb", conf=0.1)[0]

    if results.obb is None:
        return None, None, None

    best_eye = None
    best_eye_conf = 0

    best_species = None
    best_species_conf = 0

    for obb in results.obb:
        cls_id = int(obb.cls[0])
        conf = float(obb.conf[0])

        x1, y1, x2, y2 = map(int, obb.xyxy[0])

        # Eye
        if cls_id == 6 and conf > best_eye_conf:
            best_eye = (x1, y1, x2, y2)
            best_eye_conf = conf

        # Species
        if cls_id in [1, 2, 3, 4, 5] and conf > best_species_conf:
            best_species = cls_id
            best_species_conf = conf

    return best_eye, best_eye_conf, best_species

# ======================================================
# FLASK APP
# ======================================================
app = Flask(__name__)

@app.route("/")
def home():
    return jsonify({"status": "AquaSight API running"})

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    img_path = UPLOAD_DIR / file.filename
    file.save(img_path)

    img = cv2.imread(str(img_path))

    eye_box, eye_conf, species_id = detect_objects(img)

    if eye_box is None:
        return jsonify({"error": "No eye detected"}), 400

    species_name = YOLO_CLASS_NAMES[species_id] if species_id is not None else "Unknown"

    x1, y1, x2, y2 = eye_box

    annotated = img.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)

    annotated_path = ANNOTATED_DIR / f"annotated_{file.filename}"
    cv2.imwrite(str(annotated_path), annotated)

    crop = img[y1:y2, x1:x2]
    crop_path = CROP_DIR / f"eye_{file.filename}"
    cv2.imwrite(str(crop_path), crop)

    freshness, conf = classify_crop(crop)

    return jsonify({
        "species": species_name,
        "freshness": freshness,
        "freshness_confidence": round(conf, 4),
        "eye_confidence": round(eye_conf, 4),
        "crop_path": str(crop_path),
        "annotated_path": str(annotated_path)
    })

if __name__ == "__main__":
    app.run(debug=True)