# RoadSentry-AI
### AI-Based Road Hazard Detection Using YOLOv8

## 1. Project Overview

RoadSentry-AI is a computer vision-based road hazard detection system developed using YOLOv8.

The system detects road hazards from images and generates annotated images with confidence scores. It provides two ways to perform detection: a Python command-line interface and a Flask-based web application.

## 2. Project Features

- Automatic road hazard detection using YOLOv8.
- Detection of five road hazard categories.
- Confidence scores for detected hazards.
- Annotated images showing detected objects.
- Command-line image detection.
- Flask web application for uploading and detecting road hazards.
- Saved detection results.

## 3. Road Hazard Categories

The trained model detects the following five categories:

1. Road Crack
2. Closed Manhole
3. Potholes
4. Open Manhole
5. Broken Divider

## 4. Technologies Used

- Python
- YOLOv8
- Ultralytics
- OpenCV
- Flask
- NumPy
- Pillow
- PyYAML

## 5. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RoadSentry-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 6. Run Road Hazard Detection

To detect road hazards from a sample image, execute:

```bash
python -m src.detect --source sample_images/manhole.jpg
```

To change the confidence threshold:

```bash
python -m src.detect --source sample_images/manhole.jpg --conf 0.40
```

The annotated detection image is saved in:

`results/predictions/`

## 7. Run the Flask Web Application

Start the application using:

```bash
python -m src.app
```

Open the following URL in your browser:

`http://127.0.0.1:5000`

Upload a road image to view the detection results, including detected hazard categories and confidence scores.

## 8. Model Information

- Model architecture: YOLOv8
- Model variant: YOLOv8n
- Trained model weights: `best.pt`
- Pretrained weights: `yolov8n.pt`
- Number of detection classes: 5
- Detection framework: Ultralytics

## 9. Training and Evaluation

The project includes available training and evaluation artifacts, such as:

- Training results.
- Precision and recall curves.
- F1 and PR curves.
- Confusion matrices.
- Training and validation visualizations.

These artifacts are available in the `results/training_metrics/` and `results/training_artifacts/` folders.

## 10. Dataset Information

The trained model weights are included for image inference.

The complete original training dataset is not included in this repository. Retraining requires restoring the complete dataset and verifying the paths configured in `data/data.yaml`.

## 11. Acknowledgements

This project is based on an existing road hazard detection project. Credit for the original implementation and contributions belongs to the original author.

Original author: [Add friend's name]

Original project source: [Add repository link, if available]

## 12. License

The original project components are subject to the original author's permission. A license should be added only after confirming the rights to publish and redistribute the project.