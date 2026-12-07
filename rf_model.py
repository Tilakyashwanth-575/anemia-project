from tensorflow.keras.models import load_model, Model
import numpy as np
import os
import cv2
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ================== PARAMETERS ==================
IMG_SIZE = 128

dataset_path = r"C:/Users/Nandini Goud/Downloads/cp_anemic"
excel_path = r"C:/Users/Nandini Goud/Downloads/cp_anemic/Anemia_Data_Collection_Sheet.xlsx"

# ================== LOAD EXCEL ==================
df = pd.read_excel(excel_path)

data = []
labels = []

# ================== LOAD IMAGES WITH CORRECT MAPPING ==================
for index, row in df.iterrows():

    img_name = row['IMAGE_ID'] + ".png"
    hb = row['HB_LEVEL']

    anemia_path = os.path.join(dataset_path, "anemia", img_name)
    normal_path = os.path.join(dataset_path, "normal", img_name)

    if os.path.exists(anemia_path):
        img_path = anemia_path
    elif os.path.exists(normal_path):
        img_path = normal_path
    else:
        continue

    try:
        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        data.append(img)
        labels.append(hb)

    except:
        pass

data = np.array(data) / 255.0
labels = np.array(labels)

print("Images loaded:", len(data))

# ================== LOAD CNN MODEL ==================
model = load_model("anemia_cnn_model.h5")

# Build model (fix input error)
model.predict(np.zeros((1, 128, 128, 3)))

# ================== FEATURE EXTRACTION ==================
feature_model = Model(
    inputs=model.inputs,
    outputs=model.layers[-3].output
)

features = feature_model.predict(data)

# ================== REGRESSION ==================
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2
)

regressor = RandomForestRegressor(n_estimators=200, random_state=42)
regressor.fit(X_train, y_train)

# Save model
joblib.dump(regressor, "rf_model.pkl")
print("Random Forest model saved!")

# ================== PREDICTION ==================
predicted_hb = regressor.predict(X_test)
print("\nPredicted Hb:", predicted_hb[:5])

# ================== SEVERITY CLASSIFICATION ==================
def classify_severity(hb):
    if hb > 11:
        return "Normal"
    elif hb >= 10:
        return "Mild Anemia"
    elif hb >= 7:
        return "Moderate Anemia"
    else:
        return "Severe Anemia"

print("\n--- Severity ---")
for hb in predicted_hb[:5]:
    severity = classify_severity(hb)
    print("Hb Value:", round(hb, 2), "→", severity)

# ================== EVALUATION METRICS ==================
mae = mean_absolute_error(y_test, predicted_hb)
mse = mean_squared_error(y_test, predicted_hb)
r2 = r2_score(y_test, predicted_hb)

print("\n--- Model Evaluation ---")
print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("R2 Score:", round(r2, 3))
print("Model Accuracy (%):", round(r2 * 100, 2))

# ================== PERFORMANCE INTERPRETATION ==================
if r2 > 0.90 and mae < 0.5:
    performance = "EXCELLENT"
elif r2 > 0.80 and mae < 1:
    performance = "VERY GOOD"
elif r2 > 0.60 and mae < 1.5:
    performance = "GOOD"
elif r2 > 0.40:
    performance = "AVERAGE"
else:
    performance = "POOR"

print("\nModel Performance:", performance)

# ================== GRAPH ==================
plt.scatter(y_test, predicted_hb)
plt.xlabel("Actual Hb")
plt.ylabel("Predicted Hb")
plt.title("Actual vs Predicted Hb")
plt.show()

# ================== TEST WITH NEW IMAGE ==================
img_path = r"C:/Users/Nandini Goud/Downloads/cp_anemic/test.png"

img = cv2.imread(img_path)

if img is None:
    print("\nTest image not found!")
else:
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = img.reshape(1, 128, 128, 3)

    # ================== CNN PREDICTION ==================
    cnn_pred = model.predict(img)
    cnn_class = np.argmax(cnn_pred)

    if cnn_class == 0:
        cnn_result = "Anemia"
    else:
        cnn_result = "Normal"

    # ================== REGRESSION ==================
    feature = feature_model.predict(img)
    hb_prediction = regressor.predict(feature)
    hb_value = hb_prediction[0]

    # ================== FINAL DECISION ==================
   
    if hb_value > 11:
        final_result = "Normal"
    else:
        final_result = classify_severity(hb_value)

    # ================== OUTPUT ==================
    print("\n--- Final Prediction ---")
    print("CNN Result:", cnn_result)
    print("Predicted Hb:", round(hb_value, 2), "g/dL")
    print("Final Condition:", final_result)