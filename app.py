from flask import Flask, render_template, request
import os
import cv2
import numpy as np
import joblib

app = Flask(__name__)

# ==================================
# CONFIG
# ==================================
IMG_SIZE = 64

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# load model
model = joblib.load("model/model.pkl")

# ==================================
# LABEL YANG LEBIH BAGUS
# ==================================
label_map = {
    "Car": "Mobil",
    "Bus": "Bus",
    "Truck": "Truk",
    "motorcycle": "Sepeda Motor"
}


# ==================================
# HOME
# ==================================
@app.route("/")
def home():
    return render_template(
        "index.html",
        accuracy="52.5%",
        total_dataset="400",
        total_class="4",
        image_size="64 x 64 Pixel"
    )


# ==================================
# PREDICT
# ==================================
@app.route("/predict", methods=["POST"])
def predict():

    try:

        # cek upload
        if "image" not in request.files:
            return render_template(
                "index.html",
                error="Silakan upload gambar terlebih dahulu.",
                accuracy="52.5%",
                total_dataset="400",
                total_class="4",
                image_size="64 x 64 Pixel"
            )

        file = request.files["image"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="File kosong.",
                accuracy="52.5%",
                total_dataset="400",
                total_class="4",
                image_size="64 x 64 Pixel"
            )

        # ==================================
        # FILE SELALU DITIMPA
        # ==================================
        filename = "uploaded_image.jpg"

        filepath = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(filepath)

        # ==================================
        # PREPROCESS IMAGE
        # ==================================
        img = cv2.imread(filepath)

        img = cv2.resize(
            img,
            (IMG_SIZE, IMG_SIZE)
        )

        img = img.flatten()

        img = np.array(img).reshape(1, -1)

        # ==================================
        # PREDICTION
        # ==================================
        prediction = model.predict(img)[0]

        # ubah label biar lebih bagus
        prediction = label_map.get(
            prediction,
            prediction
        )

        # confidence
        probability = model.predict_proba(img)

        confidence = round(
            np.max(probability) * 100,
            2
        )

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence,
            image_path=filepath,
            accuracy="52.5%",
            total_dataset="400",
            total_class="4",
            image_size="64 x 64 Pixel"
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=f"Terjadi kesalahan: {str(e)}",
            accuracy="52.5%",
            total_dataset="400",
            total_class="4",
            image_size="64 x 64 Pixel"
        )


# ==================================
# RUN APP
# ==================================
if __name__ == "__main__":
    app.run(debug=True)