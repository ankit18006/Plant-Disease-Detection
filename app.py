import streamlit as st
import jax
import jax.numpy as jnp
import pickle
from PIL import Image
import numpy as np
from model import CNN

st.set_page_config(
    page_title="🌿 AI Plant Doctor",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🌿 AI Plant Disease Detector")
st.markdown("Upload plant leaf image and get instant prediction")

# Load Model
@st.cache_resource
def load_model():
    model = CNN()
    key = jax.random.PRNGKey(0)
    dummy = jnp.ones((1, 128, 128, 3))
    params = model.init(key, dummy)['params']
    return model, params

model, params = load_model()

uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).resize((128,128))
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image) / 255.0
    img_array = jnp.array(img_array).reshape((1,128,128,3))

    if st.button("🔍 Predict"):
        logits = model.apply({'params': params}, img_array)
        prediction = int(jnp.argmax(logits))

        class_names = ["Healthy", "Powdery Mildew", "Leaf Rust"]

        st.success(f"Prediction: {class_names[prediction]}")