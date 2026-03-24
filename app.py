import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Image size used during training
IMG_SIZE = 224

# Load model
model = tf.keras.models.load_model("cats_dogs_model.h5")

# Title
st.title("🐶🐱 Cats vs Dogs Classifier")

st.write("Upload an image and the model will predict whether it is a Cat or Dog.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

if uploaded_file is not None:

    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)

    st.write("Prediction value:", prediction[0][0])

    if prediction[0][0] > 0.5:
        st.success("Prediction: Dog 🐶")
    else:
        st.success("Prediction: Cat 🐱")