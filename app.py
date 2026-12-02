import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
import streamlit as st
from PIL import Image
model=load_model('transfer_learning_model.keras')
class_names = ['Early_Blight', 'Healthy', 'Late_Blight']
def detect_disease(image):
    conv_image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    conv_image=cv2.resize(conv_image,(224,224))
    conv_image=conv_image.reshape(1,224,224,3)
    conv_image=preprocess_input(conv_image)
    pred=model.predict(conv_image)[0]
    print(pred)
    p=np.argmax(pred)
    disease = class_names[p]
    return disease

st.title("Potato Leaf Disease Detection")
st.write("Upload or capture a potato leaf image to detect its disease.")

# Image upload
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=['jpg', 'jpeg', 'png']
)

# Webcam
if st.button("Open Camera"):
    st.session_state.show_camera = True

if "show_camera" not in st.session_state:
    st.session_state.show_camera = False

camera_image = None

if st.session_state.show_camera:
    camera_image = st.camera_input("Capture Potato Leaf")

image=None

if uploaded_file is not None:
    image = cv2.imdecode(
        np.frombuffer(uploaded_file.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

elif camera_image is not None:
    image = cv2.imdecode(
        np.frombuffer(camera_image.getvalue(), np.uint8),
        cv2.IMREAD_COLOR
    )

else:
    image = None

if image is not None:
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    st.image(image, caption="Your Image", width=300)

    if st.button("Predict Disease"):

        disease= detect_disease(image)

        st.subheader("Prediction Result")
        st.success(f"Disease: {disease}")



