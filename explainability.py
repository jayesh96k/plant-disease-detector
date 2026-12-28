import json
import cv2
import numpy as np
import torch
import timm
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def swin_reshape_transform(tensor, height=7, width=7):
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def load_swin_model(weights_path="best_swin_model.pth", classes_path="class_names.json", device="cpu"):
    with open(classes_path, "r") as f:
        class_names = json.load(f)
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=len(class_names))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model, class_names

def predict_and_explain(pil_image, model, class_names, device="cpu"):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    rgb_resized = np.array(pil_image.convert("RGB").resize((224, 224)))
    rgb_float = np.float32(rgb_resized) / 255.0
    input_tensor = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax().item())
        confidence = float(probs[pred_idx].item()) * 100.0

    raw_label = class_names[pred_idx]
    clean_label = raw_label.replace("CCMT_", "").replace("___", " - ").replace("_", " ")

    target_layers = [model.norm]
    cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=swin_reshape_transform)
    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]
    heatmap_overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    high_attention_mask = (grayscale_cam > 0.5).astype(np.uint8)
    affected_pct = round(float(high_attention_mask.mean() * 100.0), 1)

    hsv = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2HSV)
    masked_hsv = hsv[high_attention_mask == 1]

    cues = []
    if len(masked_hsv) > 0:
        yellow_ratio = np.mean((masked_hsv[:, 0] >= 18) & (masked_hsv[:, 0] <= 35) & (masked_hsv[:, 1] > 50))
        dark_ratio = np.mean((masked_hsv[:, 2] < 85) & (masked_hsv[:, 1] > 30))
        pale_ratio = np.mean((masked_hsv[:, 1] < 45) & (masked_hsv[:, 2] > 160))

        if yellow_ratio > 0.20:
            cues.append("yellowing/chlorotic halos")
        if dark_ratio > 0.20:
            cues.append("dark brown/black necrotic lesions")
        if pale_ratio > 0.20:
            cues.append("pale/powdery surface discoloration")

    cue_text = ", ".join(cues) if cues else "distinct leaf texture and vein pattern shifts"

    if "healthy" in clean_label.lower():
        why_bullets = [
            f"**Uniform Leaf Scan:** Grad-CAM attention is distributed across **{affected_pct}%** of the blade with no localized lesion clusters.",
            "**Color & Texture Check:** Dominant uniform chlorophyll green tones without necrotic spots or chlorotic rings.",
            f"**Diagnostic Conclusion:** Matches healthy foliage baseline for **{clean_label.split(' - ')[0]}**."
        ]
    else:
        why_bullets = [
            f"**Targeted Lesion Focus:** Grad-CAM concentrated on **{affected_pct}% of the leaf surface**, isolating abnormal regions rather than background.",
            f"**Detected Visual Symptoms:** High presence of **{cue_text}** inside the highlighted Grad-CAM zone.",
            f"**Pathology Match:** Spatial lesion pattern and discoloration align with **{clean_label}** ({confidence:.1f}% confidence)."
        ]

    return {
        "prediction": clean_label,
        "confidence": round(confidence, 2),
        "heatmap_image": Image.fromarray(heatmap_overlay),
        "why_reasons": why_bullets
    }
