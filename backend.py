import io
import json
import os
import urllib.request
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

MODEL_URL = "https://huggingface.co/BlitzMachine/swin-plant-disease/resolve/main/best_swin_model.pth"

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _swin_reshape_transform(tensor, height=7, width=7):
    if tensor.ndim == 4:
        # Newer timm outputs (B, H, W, C) -> convert to (B, C, H, W)
        return tensor.permute(0, 3, 1, 2)
    # Older timm outputs (B, H*W, C) -> reshape to (B, H, W, C) then (B, C, H, W)
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


def _ensure_weights():
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1_000_000:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1_000_000:
            raise RuntimeError("Downloaded file is missing or too small (<1 MB). Check MODEL_URL.")


def load_model(weights_bytes=None):
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(f"class_names.json not found at {CLASSES_PATH}")

    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=len(class_names),
    )

    if weights_bytes is not None:
        state_dict = torch.load(io.BytesIO(weights_bytes), map_location="cpu")
    else:
        _ensure_weights()
        state_dict = torch.load(MODEL_PATH, map_location="cpu")

    model.load_state_dict(state_dict)
    model.eval()
    return {"model": model, "class_names": class_names}


def analyze(bundle, image: Image.Image, topk=5):
    model = bundle["model"]
    class_names = bundle["class_names"]

    input_tensor = _TRANSFORM(image.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, k=min(topk, len(class_names)))

    top = [(class_names[int(i)].replace("CCMT_", ""), float(p)) for p, i in zip(top_probs, top_idxs)]
    pred_idx = int(top_idxs[0])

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
