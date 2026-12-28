import json
import os
import gdown
import numpy as np
import torch
import timm
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES_PATH = os.path.join(HERE, "class_names.json")
MODEL_PATH = os.path.join(HERE, "model.pth")

# Paste ONLY the ID between /d/ and /view from your Google Drive share link
GDRIVE_FILE_ID = "1TKjEGYlwjhx4q3DIpqslgjLvEsuO2T3s"

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _swin_reshape_transform(tensor, height=7, width=7):
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)


def _ensure_weights():
    """Download model.pth from Google Drive once if not present locally."""
    if not os.path.exists(MODEL_PATH) and GDRIVE_FILE_ID != "PASTE_YOUR_GOOGLE_DRIVE_FILE_ID_HERE":
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)


def load_model(weights_bytes=None):
    """Load class names + Swin-Tiny model. Called by app.py via get_model()."""
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError("class_names.json not found in repo.")

    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=len(class_names),
    )

    state_dict = None
    if weights_bytes is not None:
        import io
        state_dict = torch.load(io.BytesIO(weights_bytes), map_location="cpu")
    else:
        _ensure_weights()
        if os.path.exists(MODEL_PATH):
            state_dict = torch.load(MODEL_PATH, map_location="cpu")

    if state_dict is None:
        return None  # Triggers demo mode gracefully in app.py

    model.load_state_dict(state_dict)
    model.eval()
    return {"model": model, "class_names": class_names}


def analyze(bundle, image: Image.Image, topk=5):
    """Return {'top': [(label, prob), ...], 'heatmap': 2D float array 0..1, 'demo': bool}."""
    if bundle is None:
        # Fallback demo output so the UI never crashes without weights
        return {
            "top": [("Tomato___Early_blight", 0.72), ("Tomato___Late_blight", 0.18), ("Tomato___healthy", 0.10)][:topk],
            "heatmap": np.zeros((224, 224), dtype=np.float32),
            "demo": True,
        }

    model = bundle["model"]
    class_names = bundle["class_names"]

    input_tensor = _TRANSFORM(image.convert("RGB")).unsqueeze(0)

    # 1. Forward pass for top-k predictions
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, k=min(topk, len(class_names)))

    top = [(class_names[int(i)].replace("CCMT_", ""), float(p)) for p, i in zip(top_probs, top_idxs)]
    pred_idx = int(top_idxs[0])

    # 2. Grad-CAM heatmap (2D array in [0, 1] — app.py handles jet coloring & overlay)
    cam = GradCAM(
        model=model,
        target_layers=[model.norm],
        reshape_transform=_swin_reshape_transform,
    )
    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]

    return {
        "top": top,
        "heatmap": np.clip(grayscale_cam.astype(np.float32), 0.0, 1.0),
        "demo": False,
    }
