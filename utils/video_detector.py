
import cv2
import time
from collections import Counter
from pathlib import Path


def detect_video(
    model,
    video_path,
    output_path,
    confidence=0.25,
    progress_callback=None
):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video properties.")

    output_path = str(output_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        output_path, fourcc, fps, (width, height)
    )

    if not out.isOpened():
        cap.release()
        raise ValueError("Could not create output video.")

    detection_counts = Counter()
    inference_times = []
    processed_frames = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            inference_start = time.time()

            results = model.predict(
                source=frame,
                imgsz=800,
                conf=confidence,
                verbose=False
            )

            inference_times.append(time.time() - inference_start)

            result = results[0]

            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                detection_counts[class_name] += 1

            out.write(result.plot())
            processed_frames += 1

            if progress_callback and total_frames > 0:
                progress_callback(
                    min(processed_frames / total_frames, 1.0)
                )

    finally:
        cap.release()
        out.release()

    total_time = time.time() - start_time

    stats = {
        "total_frames": processed_frames,
        "original_fps": round(fps, 2),
        "processing_fps": round(
            processed_frames / total_time, 2
        ) if total_time > 0 else 0,
        "avg_inference_ms": round(
            sum(inference_times) / len(inference_times) * 1000, 2
        ) if inference_times else 0,
        "total_processing_time": round(total_time, 2),
        "detections": dict(detection_counts)
    }

    return output_path, stats
