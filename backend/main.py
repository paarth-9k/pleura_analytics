import os
import io
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import cv2
import uvicorn

# =====================================================================
# 1. ARCHITECTURE DEFINITIONS (Exact match for Kaggle Weights)
# =====================================================================

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        # bias=False matches the saved PyTorch state_dict
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = torch.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

class AttentionResNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=None)
        self.features = nn.Sequential(*list(base.children())[:-2])
        self.attention = SEBlock(2048)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        # Updated dimensionality to match [256, 2048] from the Kaggle logs
        self.fc = nn.Sequential(
            nn.Dropout(0.5),         
            nn.Linear(2048, 256),    
            nn.ReLU(),               
            nn.Dropout(0.5),         
            nn.Linear(256, 2)        
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.attention(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class DoubleConv(nn.Module):
    """(Convolution => BatchNorm => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        # Contracting Path (Encoder)
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        # Expansive Path (Decoder)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(512, 256) 
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)
        
        # Final output layer
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        
        # Decoder with skip connections
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1) 
        x = self.conv_up1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1) 
        x = self.conv_up2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x1], dim=1) 
        x = self.conv_up3(x)
        
        logits = self.outc(x)
        return torch.sigmoid(logits)

# =====================================================================
# 2. APPLICATION SETUP & MODEL LOADING
# =====================================================================

app = FastAPI(title="NeuroVision Multi-Layer Engine", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cpu")

classifier_model = AttentionResNet().to(device)
unet_model = UNet().to(device)
yolo_model = None

print("🔄 Loading complete triad pipeline into memory...")
try:
    classifier_model.load_state_dict(torch.load(os.path.join(BASE_DIR, "models", "attention_classifier.pt"), map_location=device))
    classifier_model.eval()
    print("✅ Layer 1/3 Loaded: Attention Classifier")

    yolo_model = YOLO(os.path.join(BASE_DIR, "models", "yolo_pneumonia.pt"))
    print("✅ Layer 2/3 Loaded: YOLOv8 Object Detector")

    unet_model.load_state_dict(torch.load(os.path.join(BASE_DIR, "models", "unet_pneumonia.pt"), map_location=device))
    unet_model.eval()
    print("✅ Layer 3/3 Loaded: U-Net Segmenter")
except Exception as e:
    print(f"❌ Initialization Error: {e}")

classifier_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# =====================================================================
# 3. ENDPOINTS
# =====================================================================

@app.get("/")
async def health_check():
    return {"status": "operational", "pipeline": ["AttentionResNet50", "YOLOv8", "U-Net"]}

@app.post("/api/v1/predict/xray")
async def analyze_xray(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        pil_img_rgb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_w, orig_h = pil_img_rgb.size

        # STEP 1: CLASSIFICATION
        input_tensor = classifier_transform(pil_img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            classifier_outputs = classifier_model(input_tensor)
            probabilities = torch.softmax(classifier_outputs, dim=1)[0]
            confidence_score = float(probabilities[1]) * 100 
            
        classification_result = "Pneumonia Detected" if confidence_score >= 50.0 else "Normal"

        yolo_boxes = []
        segmentation_mask_coordinates = []

        # STEP 2 & 3: DETECTION & SEGMENTATION
        if classification_result == "Pneumonia Detected" and yolo_model is not None:
            
            # YOLOv8
            # Run YOLOv8
            yolo_results = yolo_model(pil_img_rgb, verbose=False)
            for result in yolo_results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    
                    # 1. Filter out low-confidence guesses
                    if conf > 0.45:  # Require at least 45% confidence
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        
                        # 2. Filter out "lazy" boxes that cover more than 80% of the entire image
                        box_area = (x2 - x1) * (y2 - y1)
                        img_area = orig_w * orig_h
                        
                        if (box_area / img_area) < 0.80:
                            yolo_boxes.append({
                                "xmin": round(x1, 2), "ymin": round(y1, 2),
                                "xmax": round(x2, 2), "ymax": round(y2, 2),
                                "conf": round(conf * 100, 2)
                            })

            # U-Net Segmentation
            gray_img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
            resized_gray = cv2.resize(gray_img, (256, 256))
            unet_input = torch.tensor(resized_gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device) / 255.0
            
            with torch.no_grad():
                mask_prediction = unet_model(unet_input).squeeze().cpu().numpy()
            
            binary_mask = (mask_prediction > 0.5).astype(np.uint8) * 255
            binary_mask_resized = cv2.resize(binary_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(binary_mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                polygon = [ {"x": int(point[0][0]), "y": int(point[0][1])} for point in contour ]
                if len(polygon) > 2:  
                    segmentation_mask_coordinates.append(polygon)

        return {
            "filename": file.filename,
            "pipeline_status": "complete",
            "classification": {
                "result": classification_result,
                "pneumonia_probability": round(confidence_score, 2)
            },
            "object_detection": {
                "count": len(yolo_boxes),
                "boxes": yolo_boxes
            },
            "segmentation": {
                "detected_regions": len(segmentation_mask_coordinates),
                "polygons": segmentation_mask_coordinates
            }
        }

    except Exception as e:
        return {"status": "error", "message": f"Inference pipeline failed: {str(e)}"}

if __name__ == "__main__":
    # Port changed to 8080 to bypass the [Errno 98] zombie process
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)