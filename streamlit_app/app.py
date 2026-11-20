"""Streamlit web app for the waste detection model.

Lets the user upload a photo of trash; the app sends it to the inference
API and draws the predicted bounding boxes on the image.

Run locally:
    streamlit run streamlit_app/app.py
"""

import io

import cv2
import numpy as np
import requests
import streamlit as st

API_URL = st.sidebar.text_input("API URL", value="http://localhost:8000")

st.set_page_config(page_title="Waste Detection", page_icon="♻️")
st.title("♻️ Waste Detection")
st.caption("Upload a photo of litter to detect and classify it (paper / plastic / glass / metal).")

uploaded = st.file_uploader("Choose a photo...", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image_bytes = uploaded.read()
    st.image(image_bytes, caption="Uploaded image", use_container_width=True)

    with st.spinner("Detecting..."):
        try:
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": (uploaded.name, image_bytes, uploaded.type)},
                timeout=30,
            )
            response.raise_for_status()
            detections = response.json().get("detections", [])
        except requests.exceptions.RequestException as exc:
            st.error(f"Failed to reach the API at {API_URL}: {exc}")
            st.stop()

    if not detections:
        st.warning("No waste detected in this image.")
    else:
        # Draw bounding boxes on the original image
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        color_map = {
            "paper": (255, 255, 0),
            "plastic": (0, 255, 0),
            "glass": (255, 0, 0),
            "metal": (0, 165, 255),
        }
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            color = color_map.get(det["class"], (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            label = f"{det['class']} {det['score']:.2f}"
            cv2.putText(
                img, label, (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, color, 2, cv2.LINE_AA,
            )

        st.image(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
            caption="Detections",
            use_container_width=True,
        )

        st.subheader("Detections")
        st.json(detections)
