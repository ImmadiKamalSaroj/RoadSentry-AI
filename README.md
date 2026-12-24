# RoadSentry-AI: AI-Based Road Hazard Detection Using YOLOv8

## 1. Project Overview

RoadSentry-AI is a computer vision and deep learning project that detects and classifies road hazards from images using a trained YOLOv8 object detection model.

The system identifies five categories of road hazards, localizes detected objects using bounding boxes, and generates annotated images with corresponding confidence scores.

The project supports image-based detection through a Python command-line interface and a Flask-based application.

## 2. Objectives

- Detect road hazards from input images using deep learning.
- Apply YOLOv8 for object detection and localization.
- Identify five different road hazard categories.
- Generate bounding boxes around detected objects.
- Calculate confidence scores for detected hazards.
- Develop a Python-based image detection interface.
- Provide a Flask-based interface for image uploads.
- Examine model performance using available training and evaluation visualizations.

## 3. Road Hazard Categories

The trained model identifies five road hazard categories:

1. Road Crack
2. Closed Manhole
3. Potholes
4. Open Manhole
5. Broken Divider

These categories represent the object classes used during model training.

## 4. Technology Stack

| **Technology** | **Purpose** |
|---|---|
| Python | Programming language |
| YOLOv8 | Object detection model |
| Ultralytics | Model implementation and inference |
| OpenCV | Image processing and annotation |
| Flask | Web application development |
| NumPy | Numerical operations |
| Pillow | Image handling |
| PyYAML | Dataset configuration |
| Git and GitHub | Version control |

## 5. Model Architecture

The project uses the following detection pipeline:

Input Road Image

↓

Image Preprocessing

↓

YOLOv8 Object Detection

↓

Object Classification and Localization

↓

Confidence Score Calculation

↓

Bounding Box Generation

↓

Annotated Image and Detection Results

The trained YOLOv8 model processes the input image and identifies objects belonging to the five supported road hazard categories.

## 6. Dataset Information

The project uses a road hazard detection dataset configured for five object categories.

The dataset configuration is maintained in:

`data/data.yaml`

The trained model weights are included in the repository to support image inference.

**Dataset availability:**

The complete original training dataset is not included in the repository. The available dataset files are incomplete.

Retraining requires restoring the complete dataset, including the corresponding images and annotations, and verifying the paths configured in `data/data.yaml`.

## 7. Model Information

| **Parameter** | **Details** |
|---|---|
| Model Architecture | YOLOv8 |
| Model Variant | YOLOv8n |
| Detection Framework | Ultralytics |
| Number of Classes | 5 |
| Trained Weights | `best.pt` |
| Pretrained Weights | `yolov8n.pt` |
| Input | Road Images |
| Output | Annotated Images and Detection Results |

## 8. Installation

Clone the repository:

```bash
git clone https://github.com/ImmadiKamalSaroj/RoadSentry-AI.git
```

Move into the project directory:

```bash
cd RoadSentry-AI
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 9. Running the Project

The project supports road hazard detection through a Python command-line interface.

Run the detection application:

```bash
python -m src.detect --source sample_images/manhole.jpg
```

To specify a custom confidence threshold:

```bash
python -m src.detect --source sample_images/manhole.jpg --conf 0.40
```

The application displays:

- Detected hazard categories.
- Confidence scores for detected objects.
- Total number of detections.
- Location where the annotated image is saved.

The generated prediction images are saved in:

`results/predictions/`

## 10. Flask Web Application

The project also includes a Flask-based application for image-based road hazard detection.

Start the application:

```bash
python -m src.app
```

Open the application locally in a browser:

`http://127.0.0.1:5000`

Upload a road image through the interface.

The application displays:

- Annotated detection image.
- Identified road hazard categories.
- Confidence scores.
- Total number of detected objects.

Generated web application results are saved in:

`static/results/`

## 11. Model Evaluation

The repository includes available model training and evaluation artifacts.

The following evaluation visualizations are provided:

- Precision curve
- Recall curve
- F1 curve
- Precision-Recall curve
- Confusion matrix
- Normalized confusion matrix
- Training and validation visualizations

These artifacts help examine the model's training behavior and detection performance.

The available evaluation files are maintained in:

`results/training_metrics/`

`results/training_artifacts/`

No unverified performance or accuracy values are claimed.

## 12. Visualization Results

The project includes the following visualizations:

- Training results graph
- Precision curve
- Recall curve
- F1 curve
- Precision-Recall curve
- Confusion matrix
- Normalized confusion matrix
- Training batch visualizations
- Validation batch visualization

The visualizations are available in:

`results/training_metrics/`

`results/training_artifacts/`

## 13. Future Enhancements

- Implement real-time road hazard detection using video streams.
- Integrate GPS-based hazard location tracking.
- Develop automated road hazard reporting.
- Integrate the system with CCTV and road monitoring infrastructure.
- Improve model performance through hyperparameter optimization.
- Optimize model inference for resource-constrained devices.
- Develop a road hazard monitoring dashboard.

## 14. Limitations

- The current implementation focuses on image-based road hazard detection.
- Detection is limited to the five categories supported by the trained model.
- The complete original training dataset is not included.
- Model performance depends on image quality, lighting conditions, and the training data.
- Retraining requires restoring the complete dataset and annotations.

## 15. Acknowledgements

This project is based on an existing road hazard detection project.

Credit for the original implementation and contributions belongs to the original author.

**Original Author:** [Add friend's name]

**Original Project Source:** [Add original repository link, if available]

## 16. License

The original project components are subject to the original author's permission.

An appropriate license should be specified only after confirming the rights to publish and redistribute the original project components.