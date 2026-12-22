import hashlib
import numpy as np
from PIL import Image

CLASSES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Apple___Apple_scab",
    "Apple___healthy",
    "Grape___Black_rot",
    "Corn_(maize)___Common_rust_",
]


def load_model(weights_bytes):
    """Demo mode: returns None so the app runs without model.pth."""
    return None


def _fake_heatmap(image: Image.Image, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = 14, 14
    yy, xx = np.mgrid[0:h, 0:w]
    cy = rng.uniform(3.5, h - 3.5)
    cx = rng.uniform(3.5, w - 3.5)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 3.2**2))
    noise = rng.uniform(0.0, 0.2, size=(h, w))
    heat = blob + noise
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return heat.astype(np.float32)


def analyze(model, image: Image.Image, topk: int = 5) -> dict:
    """Returns simulated predictions + heatmap for testing the UI."""
    buf = image.resize((224, 224)).tobytes()
    digest = hashlib.sha256(buf).digest()
    seed = int.from_bytes(digest[:4], "little")

    rng = np.random.default_rng(seed)
    scores = rng.dirichlet(np.ones(len(CLASSES)) * 0.6)
    order = np.argsort(scores)[::-1][:topk]
    top = [(CLASSES[i], float(scores[i])) for i in order]

    return {
        "top": top,
        "heatmap": _fake_heatmap(image, seed),
        "demo": True,
    }
