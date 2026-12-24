
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

# src/detect.py is inside the src folder.
# parent.parent points to the main project folder.

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

OUTPUT_DIR = BASE_DIR / "results" / "predictions"


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("Loading trained YOLOv8 model...")

    model = YOLO(str(MODEL_PATH))

    print("Model loaded successfully!")

    return model


# --------------------------------------------------
# ROAD HAZARD DETECTION
# --------------------------------------------------

def detect_road_hazards(image_path, confidence=0.25):

    image_path = Path(image_path)

    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    if not 0 <= confidence <= 1:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    model = load_model()

    results = model.predict(
        source=image,
        conf=confidence,
        save=False,
        verbose=False
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    annotated_image = results[0].plot()

    output_path = (
        OUTPUT_DIR / f"{image_path.stem}_detected.jpg"
    )

    if not cv2.imwrite(str(output_path), annotated_image):
        raise RuntimeError(
            f"Unable to save output: {output_path}"
        )

    print("\n" + "=" * 55)
    print("ROAD HAZARD DETECTION RESULTS")
    print("=" * 55)

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:

        print("No road hazards detected.")

    else:

        for box in boxes:

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            confidence_score = float(box.conf[0]) * 100

            print(
                f"Hazard: {class_name} | "
                f"Confidence: {confidence_score:.2f}%"
            )

        print(f"\nTotal detections: {len(boxes)}")

    print(f"\nOutput saved at: {output_path}")

    print("=" * 55)

    return results


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="RoadSentry-AI Road Hazard Detection"
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Input road image path"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold"
    )

    args = parser.parse_args()

    detect_road_hazards(
        image_path=args.source,
        confidence=args.conf
    )


if __name__ == "__main__":
    main()
