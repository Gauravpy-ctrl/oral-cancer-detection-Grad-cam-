import numpy as np
import cv2
from tensorflow.keras.models import load_model

IMG_SIZE = 224

# Load model once when server starts
model = load_model("model/oral_cancer_cnn_updated.h5")

def preprocess_image(image_path):

    img = cv2.imread(image_path)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    return img


def predict_image(image_path):

    img = preprocess_image(image_path)

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:

        label = "Cancer"

        confidence = prediction * 100

    else:

        label = "Normal"

        confidence = (1 - prediction) * 100

    return label, float(confidence)
