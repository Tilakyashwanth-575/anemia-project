import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model, Model
import joblib

# ================== LOAD MODELS ==================
cnn_model = load_model("anemia_cnn_model.h5")

# Fix input issue
cnn_model.predict(np.zeros((1,128,128,3)))

# Feature extractor
feature_model = Model(inputs=cnn_model.inputs,
                      outputs=cnn_model.layers[-3].output)

# Load Random Forest
rf_model = joblib.load("rf_model.pkl")

# ================== FUNCTION ==================
def classify_severity(hb):
    if hb > 11:
        return "Normal"
    elif hb >= 10:
        return "Mild Anemia"
    elif hb >= 7:
        return "Moderate Anemia"
    else:
        return "Severe Anemia"

# ================== UI ==================
st.title("🩺 Anemia Detection System")
st.write("Upload inner eyelid image to detect anemia")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png"])

if uploaded_file is not None:

    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_resized = cv2.resize(img,(128,128))
    img_resized = img_resized / 255.0
    img_resized = img_resized.reshape(1,128,128,3)

    # ================== CNN ==================
    cnn_pred = cnn_model.predict(img_resized)
    cnn_class = np.argmax(cnn_pred)

    if cnn_class == 0:
        cnn_result = "Anemia"
    else:
        cnn_result = "Normal"

    # ================== REGRESSION ==================
    feature = feature_model.predict(img_resized)
    hb_prediction = rf_model.predict(feature)[0]

    # ================== FINAL DECISION ==================
    # if cnn_result == "Normal":
    #     final_result = "Normal"
    # else:
    if hb_prediction > 11:
        final_result = "Normal"
    else:
        final_result = classify_severity(hb_prediction)

    # ================== OUTPUT ==================
    st.subheader("🔍 Results")

    # st.write("🧠 CNN Prediction:", cnn_result)
    st.write("🩸 Predicted Hb:", round(hb_prediction,2), "g/dL")
    st.write("📊 Final Condition:", final_result)
    # if final_result=="Normal":
    #     st.write("Maintain healthy diet")
    # elif final_result=="Mild Anemia":
    #     st.write("Increase iron-rich foods")
    # elif final_result=="Moderate Anemia":
    #     st.write("Consult doctor and improve diet")
    # elif final_result=="Severe Anemia":
    #     st.write("Seek immediate medical attention")


    # Confidence
    confidence = np.max(cnn_pred)
    # st.write("📈 Confidence:", round(confidence*100,2), "%")