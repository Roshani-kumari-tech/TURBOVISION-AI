
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import io
import base64
import numpy as np
from datetime import datetime


# ==========================================
# 1. APPLICATION SETUP
# ==========================================

app = FastAPI(title="TURBOVISION AI - Advanced Inspection System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")

CLASS_NAMES = ["Normal", "Dent", "Nick", "Scratch", "Corrosion"]


# ==========================================
# 2. CNN CLASSIFICATION MODEL
# ==========================================

class BladeCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(8192, 256)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, 5)

    def forward(self, x):

        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))

        x = self.conv3(x)
        x = torch.relu(self.bn3(x))
        x = self.pool(x)

        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)

        return self.fc2(x)


# ==========================================
# 3. U-NET SEGMENTATION MODEL
# ==========================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class BladeUNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.pool = nn.MaxPool2d(2, 2)

        self.enc1 = DoubleConv(3, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)

        self.bottleneck = DoubleConv(64, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)

        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.output(d1)


# ==========================================
# 4. LOAD TRAINED CHECKPOINTS
# ==========================================

def load_checkpoint(path, model):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    state = checkpoint.get("model_state_dict", checkpoint)

    model.load_state_dict(state)
    model.eval()

    return model


cnn_model = load_checkpoint(
    "models/best_cnn.pth",
    BladeCNN().to(device)
)

unet_model = load_checkpoint(
    "models/best_unet.pth",
    BladeUNet().to(device)
)


# ==========================================
# 5. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


# ==========================================
# 6. GRAD-CAM GENERATION
# ==========================================

def generate_gradcam(input_tensor, predicted_index):

    cnn_model.zero_grad(set_to_none=True)

    activation = {}

    def save_activation(module, input_data, output):
        activation["features"] = output

    handle = cnn_model.conv3.register_forward_hook(
        save_activation
    )

    x = input_tensor.clone().detach().requires_grad_(True)

    output = cnn_model(x)

    features = activation["features"]
    features.retain_grad()

    score = output[0, predicted_index]
    score.backward()

    gradients = features.grad
    if gradients is None:
        handle.remove()
        raise RuntimeError("Grad-CAM gradients unavailable")

    weights = gradients.mean(dim=(2, 3), keepdim=True)

    cam = (weights * features).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(64, 64),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0].detach().cpu().numpy()

    cam = cam - cam.min()

    if cam.max() > 0:
        cam = cam / cam.max()

    handle.remove()

    return cam


# ==========================================
# 7. IMAGE ENCODING
# ==========================================

def encode_image(array):

    array = np.clip(array, 0, 255).astype(np.uint8)

    image = Image.fromarray(array)

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# ==========================================
# 8. SEGMENTATION AND OVERLAY
# ==========================================

def create_visual_outputs(original_image, mask, cam):

    original = original_image.resize((64, 64))

    original_array = np.asarray(original).astype(np.float32)

    binary_mask = mask > 0.5

    mask_image = (
        binary_mask.astype(np.uint8) * 255
    )

    # Red overlay for predicted segmentation
    overlay = original_array.copy()

    overlay[binary_mask] = (
        0.55 * overlay[binary_mask]
        + 0.45 * np.array([255, 30, 30])
    )

    # Grad-CAM heatmap using a simple red-yellow mapping
    heatmap = np.zeros((64, 64, 3), dtype=np.float32)

    heatmap[:, :, 0] = cam * 255
    heatmap[:, :, 1] = np.clip(cam * 2, 0, 1) * 180

    cam_overlay = (
        0.55 * original_array
        + 0.45 * heatmap
    )

    return {
        "original_image": encode_image(original_array),
        "segmentation_mask": encode_image(
            np.stack([mask_image] * 3, axis=-1)
        ),
        "defect_overlay": encode_image(overlay),
        "gradcam_heatmap": encode_image(cam_overlay)
    }


# ==========================================
# 9. PROTOTYPE SEVERITY ASSESSMENT
# ==========================================

def assess_severity(defect, area_percentage):

    if defect == "Normal":
        return {
            "level": "No defect classified",
            "affected_area_percentage": round(area_percentage, 2),
            "assessment_type": "Prototype"
        }

    if area_percentage < 5:
        level = "Low"
    elif area_percentage < 15:
        level = "Medium"
    else:
        level = "High"

    return {
        "level": level,
        "affected_area_percentage": round(area_percentage, 2),
        "assessment_type": "Prototype heuristic - not an engineering standard"
    }


# ==========================================
# 10. HEALTH ASSESSMENT
# ==========================================

def assess_health(defect, severity):

    if defect == "Normal":
        condition = "No defect classified by CNN"
        priority = "Routine monitoring"

    elif severity == "High":
        condition = "Potential significant defect"
        priority = "Prompt engineering inspection"

    elif severity == "Medium":
        condition = "Potential moderate defect"
        priority = "Further inspection recommended"

    else:
        condition = "Potential minor defect"
        priority = "Monitor and verify"

    return {
        "condition": condition,
        "inspection_priority": priority,
        "health_score": None,
        "note": (
            "A validated blade health score requires "
            "engineering criteria and operating data."
        )
    }


# ==========================================
# 11. MAINTENANCE RECOMMENDATIONS
# ==========================================

def maintenance_advice(defect, severity):

    if defect == "Normal":
        return [
            "No defect was classified in the uploaded image.",
            "Continue the approved inspection schedule.",
            "Verify the blade under appropriate inspection conditions."
        ]

    if severity == "High":
        return [
            "Arrange prompt inspection by a qualified engineer.",
            "Verify defect dimensions and structural integrity.",
            "Follow the equipment manufacturer's maintenance procedure."
        ]

    if severity == "Medium":
        return [
            "Arrange detailed visual inspection.",
            "Compare with previous inspection images if available.",
            "Monitor the suspected defect during scheduled inspection."
        ]

    return [
        "Review the suspected defect with an inspector.",
        "Record the image and inspection date.",
        "Continue monitoring under the approved maintenance schedule."
    ]


# ==========================================
# 12. IN-MEMORY INSPECTION HISTORY
# ==========================================

inspection_history = []


# ==========================================
# 13. API ROUTES
# ==========================================

@app.get("/")
def home():

    return {
        "project": "TURBOVISION AI",
        "status": "Running",
        "models": ["CNN", "U-Net"]
    }


@app.get("/model-status")
def model_status():

    return {
        "cnn": "Loaded successfully",
        "unet": "Loaded successfully",
        "device": str(device)
    }


@app.get("/history")
def get_history():

    return {
        "total_inspections": len(inspection_history),
        "inspections": inspection_history
    }


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    contents = await file.read()

    try:
        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    input_tensor = transform(image).unsqueeze(0).to(device)

    # CNN classification
    with torch.no_grad():

        outputs = cnn_model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    predicted_index = int(torch.argmax(probabilities))

    defect = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    ) * 100

    all_probabilities = {
        CLASS_NAMES[i]: round(
            float(probabilities[i]) * 100, 2
        )
        for i in range(5)
    }

    # U-Net segmentation
    with torch.no_grad():

        mask_logits = unet_model(input_tensor)

        mask_probability = torch.sigmoid(mask_logits)[0, 0]

    mask = mask_probability.cpu().numpy()

    # For normal predictions, don't report a defect area.
    area_percentage = (
        float(np.mean(mask > 0.5) * 100)
        if defect != "Normal"
        else 0.0
    )

    # Grad-CAM
    cam = generate_gradcam(
        input_tensor,
        predicted_index
    )

    visuals = create_visual_outputs(
        image,
        mask,
        cam
    )

    severity = assess_severity(
        defect,
        area_percentage
    )

    health = assess_health(
        defect,
        severity["level"]
    )

    recommendations = maintenance_advice(
        defect,
        severity["level"]
    )

    inspection_id = len(inspection_history) + 1

    inspection_time = datetime.now().isoformat(
        timespec="seconds"
    )

    record = {
        "inspection_id": inspection_id,
        "filename": file.filename,
        "predicted_defect": defect,
        "confidence": round(confidence, 2),
        "inspection_time": inspection_time
    }

    inspection_history.append(record)

    # Keep latest 100 records
    if len(inspection_history) > 100:
        inspection_history.pop(0)

    return {
        "inspection_id": inspection_id,
        "filename": file.filename,
        "inspection_time": inspection_time,

        "predicted_defect": defect,
        "confidence": round(confidence, 2),
        "all_class_probabilities": all_probabilities,

        "segmentation": {
            "model": "U-Net",
            "affected_area_percentage": round(
                area_percentage, 2
            ),
            "note": (
                "Predicted mask requires validation against "
                "ground-truth masks."
            )
        },

        "severity_assessment": severity,
        "blade_health_assessment": health,

        "maintenance_recommendations": recommendations,

        "predictive_maintenance": {
            "remaining_useful_life": None,
            "failure_probability": None,
            "next_inspection_date": None,
            "status": "Operating-history data required"
        },

        "visualizations": visuals,

        "report_data": {
            "project": "TURBOVISION AI",
            "inspection_id": inspection_id,
            "defect": defect,
            "confidence": round(confidence, 2),
            "severity": severity["level"]
        },

        "limitations": [
            "BladeSynth training data is aero-engine blade imagery.",
            "Steam turbine predictions are experimental and unvalidated.",
            "Severity thresholds are prototype heuristics.",
            "A single image cannot establish exact remaining useful life."
        ]
    }
