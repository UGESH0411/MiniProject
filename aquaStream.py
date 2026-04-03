import streamlit as st
import requests
from PIL import Image
import io

API_URL = "http://127.0.0.1:5000/predict"

st.set_page_config(page_title="AquaSight", layout="centered")

st.title("🐟 AquaSight - Fish Freshness Detector")

uploaded_file = st.file_uploader("Upload Fish Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Processing..."):

            files = {"image": uploaded_file.getvalue()}

            response = requests.post(API_URL, files={
                "image": (uploaded_file.name, uploaded_file.getvalue())
            })

            if response.status_code == 200:
                data = response.json()

                st.success("Prediction Done!")

                st.subheader("Results")
                st.write(f"**Species:** {data['species']}")
                st.write(f"**Freshness:** {data['freshness']}")
                st.write(f"**Freshness Confidence:** {data['freshness_confidence']}")
                st.write(f"**Eye Detection Confidence:** {data['eye_confidence']}")

            else:
                st.error(response.json().get("error", "Something went wrong"))