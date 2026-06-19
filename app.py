import gdown
import os
from flask import Flask, request, jsonify, render_template
import torch
import numpy as np
from PIL import Image
import io
import base64
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

app = Flask(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "final_model.pth"

if not os.path.exists(MODEL_PATH):
    print("📥 Downloading model from Google Drive...")
    gdown.download(
        "https://drive.google.com/uc?id=1NtnCFfe-qX3jdDjufmYZDttg2GnDwLnW",
        MODEL_PATH,
        quiet=False
    )
    print("✅ Model downloaded!")

def build_model():
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b3",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    return model

model = build_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(),
    ToTensorV2()
])

def predict(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)
    aug = transform(image=image_np)
    image_tensor = aug["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image_tensor)
        mask = torch.sigmoid(output).squeeze().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8) * 255

    mask_img = Image.fromarray(mask)
    buffered = io.BytesIO()
    mask_img.save(buffered, format="PNG")
    mask_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return mask_b64

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_route():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    image_bytes = file.read()
    mask_b64 = predict(image_bytes)
    return jsonify({"mask": mask_b64})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
