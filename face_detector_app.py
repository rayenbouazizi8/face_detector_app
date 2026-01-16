import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

# Load pre-trained face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# App title and instructions
st.title(" Face Detection App using Viola-Jones (Haar Cascades)")
st.markdown("""
Upload an image, and this app will detect faces using the Viola-Jones algorithm.

###  How to use:
-  Upload an image (JPG or PNG).
-  Choose the rectangle color for detected faces.
-  Adjust the **scaleFactor** (image size reduction).
-  Adjust the **minNeighbors** (sensitivity).
-  Click **Download Image** to save it locally.
""")

# Upload image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Read image
    image = Image.open(uploaded_file).convert('RGB')
    image_np = np.array(image)
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # Rectangle color picker
    rect_color = st.color_picker("Choose rectangle color", "#FF0000")
    color_rgb = tuple(int(rect_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

    # Slider controls
    scaleFactor = st.slider("Scale Factor", min_value=1.05, max_value=2.0, value=1.1, step=0.05)
    minNeighbors = st.slider("Min Neighbors", min_value=1, max_value=10, value=5)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)
    for (x, y, w, h) in faces:
        cv2.rectangle(image_np, (x, y), (x+w, y+h), color_rgb, 2)

    # Show result
    st.image(image_np, caption=f"Detected {len(faces)} face(s)", use_column_width=True)

    # Save the image
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        cv2.imwrite(tmp.name, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
        with open(tmp.name, "rb") as f:
            st.download_button("💾 Download Image", f, file_name="detected_faces.jpg", mime="image/jpeg")
        os.unlink(tmp.name)
