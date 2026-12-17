
import streamlit as st
from huggingface_hub import hf_hub_download
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.densenet import preprocess_input

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Cactus Fruit AI",
    page_icon="🌵",
    layout="wide",
    initial_sidebar_state="expanded"
)

CLASSES = [
    "Cactus fruit 1",
    "Cactus fruit green 1",
    "Cactus fruit red 1"
]

MODEL_REPO_ID = "sszawwr/cactus-fruit-densenet201"
MODEL_FILENAME = "best_cactus_densenet201_balanced.keras"

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #090c09;
    --card: #151b15;
    --card2: #20291e;
    --lime: #c5ff45;
    --green: #8ee65b;
    --muted: #9ba697;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%, #283b1c 0%, transparent 35%),
        #090c09;
    color: #f5f8ef;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding: 2.5rem 3rem 4rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f5f8ef !important;
    letter-spacing: -1px;
}

p, label {
    color: #c2cbbd !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #101610;
    border-right: 1px solid #303b2b;
}

[data-testid="stSidebar"] * {
    color: #edf3e9;
    font-family: 'DM Sans', sans-serif;
}

/* HERO */
.hero {
    background: linear-gradient(125deg, #1c2b1b, #30451f);
    border: 1px solid #617c37;
    border-radius: 25px;
    padding: 38px;
    margin-bottom: 35px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 15px 45px #0005;
}

.hero:after {
    content: "✳";
    position: absolute;
    right: 45px;
    top: 5px;
    font-size: 130px;
    color: #c5ff45;
    opacity: .12;
}

.hero h1 {
    font-size: 50px;
    font-weight: 800;
    color: #c5ff45 !important;
    margin: 12px 0;
}

.hero p {
    color: #d4e2cb !important;
}

.eyebrow {
    color: #c5ff45 !important;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

/* CARDS */
.panel {
    background: linear-gradient(145deg, #192219, #111711);
    border: 1px solid #364632;
    border-radius: 20px;
    padding: 23px;
    margin-bottom: 18px;
}

.result {
    background: linear-gradient(135deg, #263b1e, #17271a);
    border: 1px solid #8dbb45;
    border-radius: 20px;
    padding: 25px;
    margin: 15px 0;
}

.result-name {
    color: #c5ff45;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 27px;
    font-weight: 700;
}

/* UPLOAD */
[data-testid="stFileUploader"] {
    background: #151e15;
    border: 1px dashed #a2d64b;
    border-radius: 18px;
    padding: 18px;
}

[data-testid="stFileUploader"] section {
    background: #202a1e;
    border-radius: 12px;
}

/* METRICS */
[data-testid="stMetric"] {
    background: #192219;
    border: 1px solid #394b32;
    border-radius: 17px;
    padding: 17px;
}

[data-testid="stMetricValue"] {
    color: #c5ff45 !important;
    font-family: 'Space Grotesk', sans-serif;
}

/* BUTTON */
.stButton button {
    background: #c5ff45;
    color: #10170c !important;
    border: none;
    border-radius: 12px;
    padding: 12px 22px;
    font-weight: 800;
    transition: .2s;
}

.stButton button:hover {
    background: #e0ff9c;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px #c5ff4533;
}

/* PROGRESS */
[data-testid="stProgressBar"] > div > div {
    background: #c5ff45;
}

[data-testid="stImage"] img {
    border-radius: 17px;
}

hr {
    border-color: #303b2b;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model"
    )
    return tf.keras.models.load_model(model_path)

try:
    model = load_model()
    model_ready = True
except Exception as error:
    model_ready = False
    st.error(f"Model gagal dimuat: {error}")

# ==========================================
# SIDEBAR
# ==========================================
# Handle Dashboard button navigation before creating the radio widget.
if "menu_radio" not in st.session_state:
    st.session_state["menu_radio"] = "🏠 Dashboard"

if st.session_state.pop("navigate_to_classification", False):
    st.session_state["menu_radio"] = "🔬 Classification"

with st.sidebar:
    st.markdown("# 🌵 CACTUS AI")
    st.caption("INTELLIGENT CLASSIFICATION SYSTEM")
    st.divider()

    menu = st.radio(
        "MAIN MENU",
        ["🏠 Dashboard", "🔬 Classification", "🧠 About Model"],
        key="menu_radio"
    )

    st.divider()

    st.markdown("### MODEL STATUS")
    if model_ready:
        st.success("Model Loaded")
    else:
        st.error("Model Not Available")

    st.caption("DenseNet201 • Transfer Learning")
    st.caption("PCD Project • 2026")

# ==========================================
# HERO
# ==========================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">ARTIFICIAL INTELLIGENCE / COMPUTER VISION</div>
    <h1>🌵 Cactus Fruit AI</h1>
    <p>Smart fruit recognition. Powered by DenseNet201.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# DASHBOARD
# ==========================================
if menu == "🏠 Dashboard":

    st.markdown("## Welcome to Cactus AI")
    st.markdown(
        "An intelligent image classification system for identifying "
        "three cactus fruit categories."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="panel">
            <h2>03</h2>
            <p>Fruit Categories</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="panel">
            <h2>201</h2>
            <p>DenseNet Architecture</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="panel">
            <h2>AI</h2>
            <p>Deep Learning System</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Available Categories")
    for name in CLASSES:
        st.write("🌵", name)

    if st.button("Start Classification →"):
        st.session_state["navigate_to_classification"] = True
        st.rerun()

# ==========================================
# CLASSIFICATION
# ==========================================
elif menu == "🔬 Classification":

    st.markdown("## Image Scanner")
    st.caption("UPLOAD • ANALYZE • DISCOVER")

    uploaded_file = st.file_uploader(
        "Drop your cactus fruit image here",
        type=["jpg", "jpeg", "png"],
        key="fruit_upload"
    )

    if uploaded_file is not None and model_ready:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns([1, 1.15], gap="large")

        with left:
            st.markdown("### INPUT IMAGE")
            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with right:
            st.markdown("### AI ANALYSIS")

            with st.spinner("Analyzing image..."):
                resized = image.resize((224, 224))
                image_array = np.array(
                    resized, dtype=np.float32
                )
                image_array = np.expand_dims(
                    image_array, axis=0
                )
                image_array = preprocess_input(image_array)

                probabilities = model.predict(
                    image_array, verbose=0
                )[0]

            predicted_index = int(np.argmax(probabilities))
            predicted_class = CLASSES[predicted_index]
            confidence = float(probabilities[predicted_index]) * 100

            st.markdown(f"""
            <div class="result">
                <p>DETECTED CATEGORY</p>
                <div class="result-name">{predicted_class}</div>
                <p>Analysis completed successfully</p>
            </div>
            """, unsafe_allow_html=True)

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        st.divider()

        st.markdown("## Probability Distribution")
        st.caption("Prediction probability for each category.")

        for class_name, score in zip(CLASSES, probabilities):
            percentage = float(score) * 100
            st.markdown(
                f"**{class_name}** — {percentage:.2f}%"
            )
            st.progress(float(score))

        st.divider()

        if st.button("↻ Scan Another Image"):
            st.rerun()

    elif uploaded_file is None:
        st.markdown("""
        <div class="panel">
            <h3>Ready to discover?</h3>
            <p>Upload an image to start AI-powered classification.</p>
            <p>Supported formats: JPG, JPEG, PNG.</p>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# ABOUT MODEL
# ==========================================
elif menu == "🧠 About Model":

    st.markdown("## About the AI Model")

    st.markdown("""
    <div class="panel">
        <h3>DenseNet201 Transfer Learning</h3>
        <p>
        This application uses DenseNet201 with pretrained ImageNet
        weights as its feature extraction backbone.
        A custom classification head predicts one of three
        cactus fruit categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Architecture", "DenseNet201")
    c2.metric("Input Resolution", "224 × 224")
    c3.metric("Output Classes", "3")

    st.markdown("### Classification Labels")
    for name in CLASSES:
        st.write("🌵", name)

# ==========================================
# FOOTER
# ==========================================
st.divider()

st.markdown("""
<center>
<p style="color:#9ba697;font-size:12px;">
CACTUS FRUIT AI · DENSENET201 · COMPUTER VISION PROJECT · 2026
</p>
</center>
""", unsafe_allow_html=True)
