
from pathlib import Path

import cv2
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from ultralytics import YOLO


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

TEMPLATE_FOLDER = BASE_DIR / "templates"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

RESULT_FOLDER = BASE_DIR / "static" / "results"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}

CONFIDENCE_THRESHOLD = 0.25


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_FOLDER),
    static_folder=str(BASE_DIR / "static")
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Loading RoadSentry-AI model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        if "file" not in request.files:
            return render_template(
                "index.html",
                error="No file uploaded."
            )

        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="Please select an image."
            )

        if not allowed_file(file.filename):
            return render_template(
                "index.html",
                error="Unsupported image format."
            )

        filename = secure_filename(file.filename)

        if not filename:
            return render_template(
                "index.html",
                error="Invalid filename."
            )

        upload_path = UPLOAD_FOLDER / filename

        output_filename = (
            f"{Path(filename).stem}_detected.jpg"
        )

        result_path = RESULT_FOLDER / output_filename

        file.save(str(upload_path))

        image = cv2.imread(str(upload_path))

        if image is None:
            upload_path.unlink(missing_ok=True)

            return render_template(
                "index.html",
                error="Unable to read the uploaded image."
            )

        results = model.predict(
            source=image,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        annotated_image = results[0].plot()

        if not cv2.imwrite(str(result_path), annotated_image):
            raise RuntimeError("Unable to save detection result.")

        detections = []

        boxes = results[0].boxes

        if boxes is not None:

            for box in boxes:

                class_id = int(box.cls[0])

                class_name = model.names[class_id]

                confidence = float(box.conf[0]) * 100

                detections.append({
                    "class_name": class_name,
                    "confidence": round(confidence, 2)
                })

        return render_template(
            "index.html",
            output_img="results/" + output_filename,
            detections=detections,
            total_detections=len(detections)
        )

    return render_template("index.html")


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
