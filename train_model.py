import os
import cv2
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# ==============================
# DATA PATH
# ==============================
base_path = r"C:\VB\VB\Face Dectection\archive\Student Dataset\Student-engagement-dataset"
img_size = 224

X = []
y = []
class_names = []

# ==============================
# LOAD DATA
# ==============================
for main_folder in os.listdir(base_path):
    main_path = os.path.join(base_path, main_folder)

    for sub_folder in os.listdir(main_path):
        sub_path = os.path.join(main_path, sub_folder)

        class_names.append(sub_folder)

        for img_name in os.listdir(sub_path):
            img_path = os.path.join(sub_path, img_name)

            try:
                img = cv2.imread(img_path)
                img = cv2.resize(img, (img_size, img_size))
                img = img / 255.0

                X.append(img)
                y.append(sub_folder)
            except:
                continue

class_names = sorted(list(set(class_names)))

print("Classes:", class_names)

# ==============================
# ENCODE LABELS
# ==============================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

X = np.array(X)

# ==============================
# SPLIT DATA
# ==============================
X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ==============================
# MODEL
# ==============================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(len(class_names), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# Freeze base model
for layer in base_model.layers:
    layer.trainable = False

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================
# TRAIN
# ==============================
model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=16
)

# ==============================
# SAVE MODEL + LABELS
# ==============================
model.save("model.h5")

# Save class names
np.save("labels.npy", class_names)

print("✅ Model saved as model.h5")