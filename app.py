# Import required libraries
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image


# Load the trained CNN model
# Make sure brain_tumor_model.h5 is in the same folder
model = tf.keras.models.load_model("brain_tumor_model.h5")


# Class labels (same as dataset folder names)
class_names = ["no", "yes"]


# Title of the Streamlit web application
st.title("Brain Tumor Detection using CNN")


# Small description for users
st.write("Upload a Brain MRI image and the model will predict whether a tumor is present.")


# Upload image widget
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg","jpeg","png"])


# Run this block only when a file is uploaded
if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file)

    # Convert image to RGB
    # This fixes errors when grayscale images are uploaded
    image = image.convert("RGB")

    # Display uploaded image
    st.image(image, caption="Uploaded MRI Image", use_column_width=True)

    # Resize image to match model input size
    image = image.resize((150,150))

    # Convert image to numpy array
    img_array = np.array(image)

    # Normalize pixel values (0–255 → 0–1)
    img_array = img_array / 255.0

    # Reshape image to match CNN input format
    img_array = img_array.reshape(1,150,150,3)

    # Predict using the CNN model
    prediction = model.predict(img_array)

    # Get predicted class index
    predicted_index = np.argmax(prediction)

    # Get predicted label
    predicted_class = class_names[predicted_index]


    # Convert label to readable result
    if predicted_class == "yes":
        result = "Tumor not Detected"
    else:
        result = "Tumor Detected"


    # Display prediction result
    st.success("Prediction: " + result)


    # Display prediction confidence
    confidence = prediction[0][predicted_index] * 100

    st.write("Confidence:", round(confidence,2), "%")