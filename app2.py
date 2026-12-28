"""
Plant Disease Detector - Streamlit frontend
Run:  python -m streamlit run app2.py
"""
#Program done GG
import hashlib
import html
import io
import json
import os
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import backend

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, "model.pth")  # put trained weights here (optional)

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿",
                   layout="wide", initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------
# Styling (neon theme, works on phones)
# ----------------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1150px;}

/* ---------- neon wallpaper ---------- */
.stApp {
  background:
    radial-gradient(circle at 10% 8%,  rgba(0,255,170,.30), transparent 38%),
    radial-gradient(circle at 90% 12%, rgba(255,0,200,.28), transparent 40%),
    radial-gradient(circle at 72% 90%, rgba(0,160,255,.30), transparent 42%),
    radial-gradient(circle at 6% 86%,  rgba(140,70,255,.28), transparent 40%),
    #070b1a;
  background-attachment: fixed;
  color: #eafff4;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: rgba(8,14,32,.80); backdrop-filter: blur(10px);
  border-right: 1px solid rgba(0,255,190,.28);}
h1, h2, h3 {text-shadow: 0 0 14px rgba(0,255,190,.35);}

/* ---------- buttons in shades (gradient + glow) ---------- */
.stButton > button, .stDownloadButton > button,
[data-testid="stFileUploader"] button, [data-testid="stCameraInputButton"],
button[kind="secondary"], button[kind="primary"] {
  background: linear-gradient(135deg,#00c98d 0%,#00a3ff 55%,#8a4dff 100%) !important;
  color: #fff !important; border: 0 !important; border-radius: 12px !important;
  font-weight: 600 !important; box-shadow: 0 0 14px rgba(0,190,255,.45);
  transition: transform .15s, box-shadow .15s, filter .15s;
}
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFileUploader"] button:hover, [data-testid="stCameraInputButton"]:hover,
button[kind="secondary"]:hover, button[kind="primary"]:hover {
  transform: translateY(-2px); filter: brightness(1.12);
  box-shadow: 0 0 26px rgba(0,255,200,.75);
}
button[data-baseweb="tab"][aria-selected="true"] {color: #00ffc3 !important;}
div[data-baseweb="tab-highlight"] {background: linear-gradient(90deg,#00ffc3,#00a3ff,#b66bff) !important;}
.stProgress > div > div > div > div {background: linear-gradient(90deg,#00ffc3,#00a3ff,#b66bff) !important;}

.hero {padding: 1.5rem 1.8rem; border-radius: 20px; margin-bottom: 1.2rem; color: #fff;
       background: linear-gradient(135deg,#00a86b 0%,#0077ff 55%,#7a3cff 100%);
       box-shadow: 0 0 30px rgba(0,200,255,.40);}
.hero h1 {margin: 0; font-size: 2rem; color: #fff; padding: 0;}
.hero p  {margin: .35rem 0 0; opacity: .93;}
.card {padding: 1rem 1.2rem; border-radius: 16px;
       border: 1px solid rgba(0,255,200,.30); background: rgba(255,255,255,.06);
       box-shadow: 0 0 18px rgba(0,255,200,.12); backdrop-filter: blur(6px);}
.step {text-align: center; height: 100%;}
.step .num {font-size: 1.8rem;}
.verdict {border-left: 6px solid; margin-bottom: .8rem;}
.verdict.ok   {border-color: #2e7d32; background: rgba(46,125,50,.12);}
.verdict.bad  {border-color: #c62828; background: rgba(198,40,40,.12);}
.verdict.warn {border-color: #ef6c00; background: rgba(239,108,0,.12);}
.verdict h2 {margin: .2rem 0 0; padding: 0; font-size: 1.6rem;}
.muted {opacity: .7; font-size: .9rem;}
.pill {display: inline-block; padding: .12rem .7rem; border-radius: 999px;
       font-size: .78rem; font-weight: 700; color: #fff;}
.pill.ok {background: #2e7d32;} .pill.bad {background: #c62828;} .pill.warn {background: #ef6c00;}
.bar-row {margin: .45rem 0;}
.bar-top {display: flex; justify-content: space-between; font-size: .92rem;}
.bar-bg {height: 9px; border-radius: 8px; background: rgba(128,128,128,.25);}
.bar-fg {height: 9px; border-radius: 8px; background: linear-gradient(90deg,#00ffc3,#00a3ff,#b66bff);
          box-shadow: 0 0 10px rgba(0,255,200,.6);}
@media (max-width: 640px) {
  .hero h1 {font-size: 1.45rem;} .hero {padding: 1.1rem 1.2rem;}
  .verdict h2 {font-size: 1.3rem;}
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
ADVICE = {
    "healthy": "The leaf looks healthy. Keep watering at the base, give it good sunlight and "
               "airflow, and check regularly for early spots.",
    "blight": "Remove infected leaves, avoid overhead watering, space plants for airflow and "
              "consider a suitable fungicide.",
    "rust": "Remove affected leaves, keep foliage dry and use a rust-targeted fungicide if it spreads.",
    "mildew": "Improve airflow, reduce humidity and apply sulfur or a recommended fungicide.",
    "spot": "Remove spotted leaves, avoid splashing water on foliage and rotate crops next season.",
    "virus": "Viral diseases have no cure. Remove and destroy infected plants and control insects "
             "such as whiteflies and aphids.",
    "rot": "Prune infected parts, clear fallen debris and apply a protective fungicide.",
    "mite": "Spray with water, neem oil or insecticidal soap and avoid letting plants dry out.",
}
GENERIC = "Isolate the plant to stop spread and confirm with a local agriculture expert."
TIPS = ["Photograph **one leaf** close up, filling most of the frame.",
        "Use **daylight**, no flash, and avoid harsh shadows.",
        "A **plain background** (hand, paper, soil) works best.",
        "Keep the leaf **in focus** and the phone steady."]


def advice_for(label):
    low = label.lower()
    return next((t for k, t in ADVICE.items() if k in low), GENERIC)


def pretty(label):
    plant, _, disease = label.partition("___")
    return plant.replace("_", " ").strip(), (disease or label).replace("_", " ").strip()


def jet(v):
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def heat_layers(base: Image.Image, heat, alpha):
    """Return (heatmap_img, overlay_img) at the size of `base`."""
    h = Image.fromarray(np.uint8(255 * np.clip(heat, 0, 1))).resize(base.size, Image.BILINEAR)
    h = np.asarray(h).astype(np.float32) / 255.0
    colored = jet(h)
    rgb = np.asarray(base).astype(np.float32) / 255.0
    overlay = np.clip((1 - alpha) * rgb + alpha * colored, 0, 1)
    return Image.fromarray(np.uint8(255 * colored)), Image.fromarray(np.uint8(255 * overlay))


def render_bars(top):
    out = ""
    for label, p in top:
        plant, dis = pretty(label)
        out += (f'<div class="bar-row"><div class="bar-top"><span>{html.escape(plant)} - '
                f'{html.escape(dis)}</span><b>{p * 100:.1f}%</b></div>'
                f'<div class="bar-bg"><div class="bar-fg" style="width:{p * 100:.1f}%"></div></div></div>')
    st.markdown(out, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_model(weights):
    return backend.load_model(weights)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("⚙️ Settings")
    weights = None
    if os.path.exists(WEIGHTS_PATH):
        with open(WEIGHTS_PATH, "rb") as f:
            weights = f.read()
    else:
        up_w = st.file_uploader("Trained weights (.pth)", type=["pth", "pt"])
        weights = up_w.getvalue() if up_w else None

    model = None
    try:
        model = get_model(weights)
    except Exception as e:
        st.error(f"Could not load model: {e}")

    if model is not None:
        st.success("Model loaded", icon="✅")
    else:
        st.info("Demo mode: results are simulated until a trained model is loaded.", icon="🧪")

    topk = st.slider("Predictions to show", 1, 5, 3)
    threshold = st.slider("Warn if confidence below", 0.3, 0.95, 0.6, 0.05)

    st.divider()
    st.subheader("🕘 Recent scans")
    if not st.session_state.history:
        st.caption("Nothing yet.")
    for item in st.session_state.history[:5]:
        c1, c2 = st.columns([1, 2])
        c1.image(item["thumb"], use_container_width=True)
        c2.markdown(f"**{item['disease']}**  \n{item['plant']} · {item['conf']:.0f}%  \n"
                    f"<span class='muted'>{item['time']}</span>", unsafe_allow_html=True)
    if st.session_state.history and st.button("Clear history"):
        st.session_state.history = []
        st.rerun()

# ----------------------------------------------------------------------------
# Header + capture
# ----------------------------------------------------------------------------
st.markdown("""<div class="hero"><h1>🌿 Plant Disease Detector</h1>
<p>Snap a leaf. Get a diagnosis, see what the AI looked at, and learn what to do next.</p></div>""",
            unsafe_allow_html=True)

st.subheader("1 · Capture a leaf")
tab_cam, tab_up = st.tabs(["📷 Use camera", "🖼️ Upload photo"])
raw = None
with tab_cam:
    shot = st.camera_input("Take a photo of the leaf", label_visibility="collapsed")
    if shot:
        raw = shot.getvalue()
with tab_up:
    up = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"],
                          label_visibility="collapsed")
    if up:
        raw = up.getvalue()

with st.expander("📸 Tips for a good photo"):
    st.markdown("\n".join(f"- {t}" for t in TIPS))

if raw is None:
    st.markdown("### How it works")
    c1, c2, c3 = st.columns(3)
    for col, (n, t, d) in zip((c1, c2, c3), [
        ("📷", "Capture", "Take a photo or upload one."),
        ("🧠", "Analyse", "A Swin Transformer classifies the disease."),
        ("🔍", "Understand", "Grad-CAM highlights the affected area."),
    ]):
        col.markdown(f'<div class="card step"><div class="num">{n}</div><b>{t}</b>'
                     f'<div class="muted">{d}</div></div>', unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------------------
# Analyse (cached per image so sliders don't re-run the model)
# ----------------------------------------------------------------------------
image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
image.thumbnail((1024, 1024))
key = hashlib.md5(raw).hexdigest()

if st.session_state.get("key") != key:
    with st.spinner("Analysing leaf..."):
        st.session_state.res = backend.analyze(model, image, topk=5)
    st.session_state.key = key
    label0, conf0 = st.session_state.res["top"][0]
    pl, ds = pretty(label0)
    thumb = image.copy()
    thumb.thumbnail((120, 120))
    st.session_state.history.insert(0, {"thumb": thumb, "plant": pl, "disease": ds,
                                        "conf": conf0 * 100,
                                        "time": datetime.now().strftime("%H:%M")})

res = st.session_state.res
top = res["top"][:topk]
label, conf = top[0]
plant, disease = pretty(label)
healthy = "healthy" in label.lower()
if conf < threshold:
    cls, status, icon = "warn", "Uncertain", "❓"
elif healthy:
    cls, status, icon = "ok", "Healthy", "✅"
else:
    cls, status, icon = "bad", "Disease detected", "🦠"

# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
st.subheader("2 · Result")
if res["demo"]:
    st.caption("🧪 Demo mode: these results are simulated, not from a trained model.")

left, right = st.columns([1, 1.2], gap="large")
with left:
    st.image(image, use_container_width=True)
with right:
    st.markdown(f'<div class="card verdict {cls}"><span class="pill {cls}">{status}</span>'
                f'<div class="muted" style="margin-top:.5rem">{html.escape(plant)}</div>'
                f'<h2>{icon} {html.escape(disease)}</h2></div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric("Confidence", f"{conf * 100:.1f}%")
    m2.metric("Plant", plant)
    st.progress(float(conf))
    if cls == "warn":
        st.warning("The model is not confident. Retake the photo closer, in better light, "
                   "or try another leaf.")

t_pred, t_cam, t_care, t_rep = st.tabs(["📊 Predictions", "🔍 Grad-CAM", "💊 What to do", "📄 Report"])

with t_pred:
    render_bars(top)

with t_cam:
    st.caption("Warm colours (red/yellow) show the areas that influenced the prediction most.")
    c_a, c_b = st.columns([2, 1])
    view = c_a.radio("View", ["Overlay", "Heatmap", "Side by side"], horizontal=True,
                     label_visibility="collapsed")
    alpha = c_b.slider("Strength", 0.1, 0.9, 0.5, 0.05)
    if res["heatmap"] is None:
        st.info("No heatmap available.")
    else:
        heat_img, overlay_img = heat_layers(image, res["heatmap"], alpha)
        if view == "Overlay":
            st.image(overlay_img, use_container_width=True)
        elif view == "Heatmap":
            st.image(heat_img, use_container_width=True)
        else:
            s1, s2, s3 = st.columns(3)
            s1.image(image, caption="Original", use_container_width=True)
            s2.image(heat_img, caption="Heatmap", use_container_width=True)
            s3.image(overlay_img, caption="Overlay", use_container_width=True)
        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")
        st.download_button("⬇️ Save Grad-CAM image", buf.getvalue(), "gradcam.png", "image/png")

with t_care:
    st.markdown(f"**{icon} {disease}**")
    st.write(advice_for(label))
    st.caption("This tool is an aid, not a substitute for expert diagnosis.")

with t_rep:
    report = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "plant": plant, "prediction": disease, "confidence": round(conf, 4),
        "top_predictions": [{"class": l, "confidence": round(p, 4)} for l, p in top],
        "advice": advice_for(label), "demo_mode": res["demo"],
    }
    st.json(report)
    st.download_button("⬇️ Download report (JSON)", json.dumps(report, indent=2),
                       "plant_report.json", "application/json")

st.divider()
st.caption("Swin Transformer + Grad-CAM · EDI project")
