import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Dataset path
dataset_path = r"C:/Users/Nandini Goud/Downloads/cp_anemic"

# Image parameters
IMG_SIZE = 128

data = []
labels = []

categories = ["anemia", "normal"]

# Load Dataset
for category in categories:
    path = os.path.join(dataset_path, category)
    class_num = categories.index(category)

    for img in os.listdir(path):
        try:
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            data.append(image)
            labels.append(class_num)

        except:
            pass

# Convert to numpy arrays
data = np.array(data) / 255.0
labels = np.array(labels)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2
)

# Convert labels to categorical
y_train = to_categorical(y_train, 2)
y_test = to_categorical(y_test, 2)

# CNN Model
model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
model.add(MaxPooling2D(2, 2))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(2, activation='softmax'))

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Learning rate
print("Learning Rate:", float(model.optimizer.learning_rate))

# Train model
history = model.fit(
    X_train, y_train,
    epochs=25,
    validation_data=(X_test, y_test),
    batch_size=32
)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# Save model
model.save("anemia_cnn_model.h5")

# ----------- Test with new image -----------

img_path = r"C:/Users/Nandini Goud/Downloads/cp_anemic/test.png"

img = cv2.imread(img_path)

if img is None:
    print("Image not found. Check path!")
else:
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.reshape(img, (1, 128, 128, 3))

    prediction = model.predict(img)

    if np.argmax(prediction) == 0:
        print("Anemia Detected")
    else:
        print("Normal")

# Current working directory
print("Saved in:", os.getcwd())