# Anemia Detection and Hemoglobin Estimation Using Conjunctiva Images

## About the Project

Anemia is a common health condition characterized by a lower-than-normal level of hemoglobin in the blood. Conventional hemoglobin measurement generally requires a blood sample and laboratory testing.

This project explores a **non-invasive approach for anemia screening using lower-eyelid conjunctiva images**. A Convolutional Neural Network (CNN) is used to classify images into **Anemic** and **Normal** categories. CNN-extracted image features are further used for **hemoglobin (Hb) level estimation** using a regression model.

The estimated Hb level is then used to determine the corresponding **anemia severity category**.

> **Note:** This project is intended for research and educational screening purposes and is not a replacement for clinical diagnosis or laboratory-based hemoglobin testing.

---

## Objectives

* Develop a non-invasive image-based approach for anemia screening.
* Classify conjunctiva images as **Anemic** or **Normal**.
* Estimate hemoglobin levels from image-based features.
* Automatically categorize anemia severity based on the estimated Hb level.
* Provide the results through a simple Streamlit application.

---

## Methodology

The overall workflow of the project is:

```text
Conjunctiva Image
       ↓
Image Preprocessing
       ↓
CNN Model
       ↓
Anemic / Normal Classification
       ↓
CNN Feature Extraction
       ↓
Regression Model
       ↓
Estimated Hemoglobin Level
       ↓
Severity Classification
       ↓
Screening Result
```

### 1. Image Input

A lower-eyelid conjunctiva image is provided as input to the system.

### 2. Image Preprocessing

The input image is processed and resized to the required dimensions before being provided to the CNN.

### 3. Anemia Classification

A CNN model analyzes the image and predicts whether the input belongs to:

* **Anemic**
* **Normal**

### 4. Feature Extraction

Features learned by the CNN are extracted from an intermediate layer of the trained network.

### 5. Hemoglobin Estimation

The extracted CNN features are provided to a regression model to estimate the hemoglobin level in **g/dL**.

### 6. Severity Classification

The estimated Hb level is mapped to a severity category.

The current thresholds used in the project are:

| Estimated Hb Level | Severity |
| ------------------ | -------- |
| > 11 g/dL          | Normal   |
| 10–11 g/dL         | Mild     |
| 7–<10 g/dL         | Moderate |
| < 7 g/dL           | Severe   |

> These thresholds are project-defined screening thresholds and should not be interpreted as clinical diagnostic criteria for every population.

---

## Models Used

### CNN

The CNN is used for:

* Image classification
* Learning visual features from conjunctiva images
* Extracting features for downstream Hb estimation

### RandomForestRegressor

CNN-extracted features are provided to a **RandomForestRegressor** model to estimate the hemoglobin level.

## Technologies Used

* **Programming Language:** Python
* **Deep Learning:** TensorFlow / Keras
* **Image Processing:** OpenCV
* **Machine Learning:** Scikit-learn
* **Regression:** Linear Regression
* **Numerical Computing:** NumPy
* **Web Application:** Streamlit
* **Development Environment:** VS Code
* **Version Control:** Git / GitHub
