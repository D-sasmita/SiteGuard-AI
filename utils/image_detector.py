
from ultralytics import YOLO
from PIL import Image
import numpy as np


def load_model(model_path):
    """Load the trained YOLO11 model."""
    return YOLO(model_path)


def detect_image(model, image, confidence=0.25):
    """
    Run object detection on an uploaded image.

    Args:
        model: Loaded YOLO model
        image: PIL image
        confidence: Minimum detection confidence

    Returns:
        Annotated image and detection statistics
    """

    image_array = np.array(image)

    results = model.predict(
        source=image_array,
        imgsz=800,
        conf=confidence,
        verbose=False
    )

    annotated_image = results[0].plot()

    # Convert BGR to RGB for Streamlit display
    annotated_image = annotated_image[:, :, ::-1]

    detections = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        conf = float(box.conf[0])

        detections.append({
            "Class": class_name,
            "Confidence": round(conf, 3)
        })

    return annotated_image, detections
