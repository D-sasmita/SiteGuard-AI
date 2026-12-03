
# SiteGuard AI
### AI-Powered Construction Site PPE Detection
Live Demo: https://siteguard-ai.streamlit.app/

SiteGuard AI is a computer vision application that uses a custom-trained **YOLO11n** object detection model to identify people, safety helmets, and workers without helmets in construction-site images and videos.

Built with Python and Streamlit, the application provides an interactive interface for image and video analysis, visualizes detection results, and reports video processing performance.

## Features

- **Image Analysis:** Upload construction-site images in JPG, JPEG, or PNG format for PPE detection.
- **Video Analysis:** Process construction-site videos in MP4, AVI, MOV, or MKV format.
- **YOLO11n Detection:** Detect three object classes: Person, Helmet, and No Helmet.
- **Adjustable Confidence Threshold:** Configure the minimum confidence score required for detections.
- **Annotated Results:** View images and videos with predicted bounding boxes and class labels.
- **Detection Summary:** View counts for people, helmets, and no-helmet detections.
- **Detection Details:** Inspect individual image predictions with their confidence scores.
- **Video Performance Metrics:** View processed frames, processing FPS, average inference time, and total processing time.
- **Detection Distribution:** Visualize class-wise detection counts for video analysis.
- **Download Results:** Download annotated images and processed videos.

## Model Information

| Property | Details |
|---|---|
| Model | YOLO11n |
| Framework | Ultralytics |
| Input Image Size | 800 × 800 |
| Model Type | Object Detection |
| Classes | 3 |

### Detection Classes

| Class ID | Class Name | Description |
|---|---|---|
| 0 | `helmet` | Safety helmets |
| 1 | `person` | People detected at the construction site |
| 2 | `no_helmet` | Workers or instances labeled without helmets |

The trained model weights are stored in `models/best.pt` and loaded when the application starts.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11n | Object detection |
| Ultralytics | Model loading and inference |
| Streamlit | Interactive web application |
| OpenCV | Video processing |
| Pillow | Image handling |
| Pandas | Detection data handling |
| NumPy | Image array processing |

## Project Structure

```text
SiteGuard-AI/
│
├── app.py
│
├── models/
│   └── best.pt
│
├── utils/
│   ├── __init__.py
│   ├── image_detector.py
│   └── video_detector.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/D-sasmita/SiteGuard-AI.git
cd SiteGuard-AI
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate the environment.

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## Application Workflow

1. Launch the SiteGuard AI application.
2. Select Image Analysis or Video Analysis.
3. Upload a construction-site image or video.
4. Adjust the confidence threshold if required.
5. Run the detection process.
6. Review the annotated output and detection summary.
7. Download the annotated image or processed video.

## Video Processing Metrics

For video analysis, the application displays:

- Total frames processed
- Original video frame rate
- Processing frame rate (FPS)
- Average inference time per frame
- Total processing time
- Class-wise detection distribution

**Note:** Video detection counts accumulate across frames. They represent detection instances, not unique workers.

