
from ultralytics import YOLO
from utils.video_detector import detect_video

model = YOLO("models/best.pt")

video_path = "/Users/sasmita/constructionsite-helmet-detection/15098871_1440_2560_30fps.mp4"

output_path = "assets/test_output.mp4"

result_path, stats = detect_video(
    model=model,
    video_path=video_path,
    output_path=output_path,
    confidence=0.25
)

print("Output video:", result_path)
print("\nProcessing statistics:")

for key, value in stats.items():
    print(f"{key}: {value}")
