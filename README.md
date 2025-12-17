# =================== DRIVER FATIGUE DETECTION ===================

import cv2
import numpy as np
import time
import os
import platform

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------- ALERT FUNCTION --------------------
def alert_sound():
    system = platform.system()
    if system == "Windows":
        import winsound
        for _ in range(3):
            winsound.Beep(1500, 500)
            time.sleep(0.2)
    else:
        print('\a\a\a')

# -------------------- PARAMETERS --------------------
FATIGUE_THRESHOLD = 0.5
ALERT_DELAY = 2
last_alert_time = 0

# -------------------- DATASET AND MODEL --------------------
dataset_path = 'dataset'   # dataset/train/open , dataset/train/closed
train_dir = os.path.join(dataset_path, 'train')
test_dir = os.path.join(dataset_path, 'test')
model_path = 'fatigue_cnn_model.h5'

# -------- LOAD OR TRAIN MODEL --------
if os.path.exists(model_path):
    print("Loading pre-trained model...")
    model = load_model(model_path)

elif os.path.exists(train_dir) and os.path.exists(test_dir):
    print("Training CNN model...")

    train_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(24,24),
        color_mode='grayscale',
        batch_size=32,
        class_mode='binary'
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(24,24),
        color_mode='grayscale',
        batch_size=32,
        class_mode='binary'
    )

    model = Sequential([
        Input(shape=(24,24,1)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.fit(train_generator, epochs=15, validation_data=test_generator)
    model.save(model_path)
    print("Model trained and saved!")

else:
    print("No dataset found. Using demo CNN model.")

    model = Sequential([
        Input(shape=(24,24,1)),
        Conv2D(16, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

# -------------------- HAAR CASCADES --------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# -------------------- REAL-TIME DETECTION --------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        for (ex, ey, ew, eh) in eyes:
            eye_img = roi_gray[ey:ey+eh, ex:ex+ew]
            eye_img = cv2.resize(eye_img, (24,24))
            eye_img = eye_img / 255.0
            eye_img = eye_img.reshape(1,24,24,1)

            pred = model.predict(eye_img, verbose=0)

            if pred[0][0] > FATIGUE_THRESHOLD:
                cv2.putText(frame, "FATIGUE DETECTED!", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

                if time.time() - last_alert_time > ALERT_DELAY:
                    alert_sound()
                    last_alert_time = time.time()
            else:
                cv2.putText(frame, "ALERT", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            cv2.rectangle(frame,
                          (x+ex, y+ey),
                          (x+ex+ew, y+ey+eh),
                          (255,0,0), 2)
    cv2.imshow("Driver Fatigue Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
