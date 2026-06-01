import os
import cv2
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =========================
# SETTING
# =========================
dataset_path = "dataset"
IMG_SIZE = 64

X = []
y = []

print("Membaca dataset...")

# =========================
# LOAD DATASET
# =========================
for label in os.listdir(dataset_path):

    folder_path = os.path.join(dataset_path, label)

    if os.path.isdir(folder_path):

        for image_name in os.listdir(folder_path):

            image_path = os.path.join(folder_path, image_name)

            try:
                img = cv2.imread(image_path)

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

                img = img.flatten()

                X.append(img)
                y.append(label)

            except:
                print("Gagal membaca:", image_path)

X = np.array(X)
y = np.array(y)

print("Jumlah data:", len(X))

# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# RANDOM FOREST
# =========================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    random_state=42
)

print("\nTraining model...")
model.fit(X_train, y_train)

# =========================
# EVALUASI
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAkurasi Model:")
print(round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =========================
# SIMPAN MODEL
# =========================
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/model.pkl")

print("\nModel berhasil disimpan!")