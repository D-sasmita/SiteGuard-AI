
import streamlit as st
from PIL import Image
from pathlib import Path
import pandas as pd
import tempfile
from io import BytesIO

from utils.image_detector import load_model, detect_image
from utils.video_detector import detect_video


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SiteGuard AI | PPE Monitoring",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0B1120;
    --panel: #121C2E;
    --panel-soft: #172338;
    --border: rgba(148, 163, 184, 0.16);
    --text: #F8FAFC;
    --muted: #94A3B8;
    --orange: #F97316;
    --orange-soft: rgba(249, 115, 22, 0.12);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 85% 0%, rgba(249, 115, 22, 0.09), transparent 26%),
        linear-gradient(145deg, #0B1120 0%, #101A2B 55%, #0B1120 100%);
    color: var(--text);
}

.block-container {
    max-width: 1440px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0D1728;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.8rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: var(--text);
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: var(--orange);
    letter-spacing: 1.2px;
}

.brand-subtitle {
    color: var(--muted);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.35px;
    margin-top: 4px;
    margin-bottom: 30px;
}

.main-title {
    color: var(--text);
    font-size: clamp(28px, 3vw, 39px);
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -1.1px;
    margin-bottom: 8px;
}

.subtitle {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.65;
    margin-bottom: 30px;
}

.hero-kicker {
    display: inline-block;
    color: #FDBA74;
    background: var(--orange-soft);
    border: 1px solid rgba(249, 115, 22, 0.24);
    border-radius: 999px;
    padding: 6px 11px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.2px;
    margin-bottom: 15px;
}

.section-title {
    color: var(--text);
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.35px;
    margin: 26px 0 13px 0;
}

.metric-card {
    background: linear-gradient(145deg, rgba(27, 41, 62, 0.98), rgba(18, 28, 46, 0.98));
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px 20px;
    min-height: 112px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.13);
    transition: border-color 160ms ease, transform 160ms ease;
}

.metric-card:hover {
    border-color: rgba(249, 115, 22, 0.45);
    transform: translateY(-2px);
}

.metric-label {
    color: var(--muted);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: var(--text);
    font-size: 31px;
    line-height: 1.2;
    font-weight: 800;
    margin-top: 13px;
    letter-spacing: -0.7px;
}

.metric-orange { color: #FB923C; }
.metric-green { color: #34D399; }
.metric-blue { color: #60A5FA; }

.info-box {
    background: rgba(23, 35, 56, 0.78);
    border: 1px solid var(--border);
    border-left: 3px solid var(--orange);
    border-radius: 12px;
    padding: 17px 18px;
    color: #CBD5E1;
    margin: 14px 0 18px 0;
    line-height: 1.65;
    font-size: 13px;
}

div.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
    transition: all 160ms ease;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #F97316, #EA580C);
    color: white;
    border: 1px solid #F97316;
    box-shadow: 0 5px 16px rgba(249, 115, 22, 0.18);
}

div.stButton > button[kind="primary"]:hover {
    background: #EA580C;
    border-color: #FB923C;
    transform: translateY(-1px);
}

.stDownloadButton > button {
    width: 100%;
    background: rgba(23, 35, 56, 0.9);
    color: #F8FAFC;
    border: 1px solid rgba(148, 163, 184, 0.25);
}

.stDownloadButton > button:hover {
    border-color: var(--orange);
    color: #FDBA74;
}

[data-testid="stFileUploader"] {
    background: rgba(18, 28, 46, 0.72);
    border: 1px dashed rgba(148, 163, 184, 0.38);
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(249, 115, 22, 0.7);
}

[data-testid="stImage"],
[data-testid="stVideo"] {
    border-radius: 13px;
    overflow: hidden;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 11px;
    overflow: hidden;
}

[data-testid="stAlert"] {
    border-radius: 11px;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #F97316, #FDBA74);
}

[data-testid="stSlider"] [data-baseweb="slider"] {
    margin-top: 0.3rem;
}

[data-testid="stRadio"] label {
    font-weight: 600;
}

hr {
    border-color: var(--border);
    margin: 1.3rem 0;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1.3rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .metric-card {
        padding: 15px;
        min-height: 100px;
    }
    .metric-value {
        font-size: 26px;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    return load_model(str(MODEL_PATH))


model = get_model()


# --------------------------------------------------
# REUSABLE UI COMPONENTS
# --------------------------------------------------

def metric_card(label, value, color="blue"):

    color_class = {
        "blue": "metric-blue",
        "green": "metric-green",
        "orange": "metric-orange"
    }.get(color, "metric-blue")

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value {color_class}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_detection_metrics(counts):

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "PEOPLE DETECTED",
            counts.get("person", 0),
            "blue"
        )

    with col2:
        metric_card(
            "HELMETS DETECTED",
            counts.get("helmet", 0),
            "green"
        )

    with col3:
        metric_card(
            "NO-HELMET DETECTIONS",
            counts.get("no_helmet", 0),
            "orange"
        )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        '<div class="brand">SITEGUARD AI</div>'
        '<div class="brand-subtitle">CONSTRUCTION SITE PPE MONITORING</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Detection Workspace")

    mode = st.radio(
        "Choose detection mode",
        ["Image Analysis", "Video Analysis"],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Model Configuration")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    st.caption("YOLO11n  |  800px inference")

    st.divider()

    st.markdown("### Detection Classes")

    st.markdown("🔹 **Person**")
    st.markdown("🟢 **Helmet**")
    st.markdown("🟠 **No Helmet**")

    st.divider()

    st.caption("Model: YOLO11n  ·  Processing: OpenCV")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Safety Monitoring Dashboard</div>'
    '<div class="subtitle">'
    'AI-powered construction-site PPE detection and analysis'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

if mode == "Image Analysis":

    st.markdown(
        '<div class="section-title">Image Detection</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload a construction-site image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width="stretch"
        )

        if st.button("Run Image Analysis", type="primary"):

            with st.spinner("Analyzing image with YOLO11..."):

                annotated_image, detections = detect_image(
                    model,
                    image,
                    confidence
                )

            st.success("Image analysis completed.")

            st.markdown(
                '<div class="section-title">Detection Summary</div>',
                unsafe_allow_html=True
            )

            counts = (
                pd.DataFrame(detections)["Class"].value_counts().to_dict()
                if detections else {}
            )

            show_detection_metrics(counts)

            st.markdown(
                '<div class="section-title">Annotated Result</div>',
                unsafe_allow_html=True
            )

            result_col, detail_col = st.columns([1.5, 1])

            with result_col:

                st.image(
                    annotated_image,
                    caption="YOLO11 Prediction",
                    width="stretch"
                )

            with detail_col:

                st.markdown("#### Detection Details")

                if detections:

                    df = pd.DataFrame(detections)

                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info("No objects detected.")

                st.markdown(
                    '<div class="info-box">'
                    'Confidence threshold: '
                    f'<b>{confidence:.2f}</b>'
                    '</div>',
                    unsafe_allow_html=True
                )

            buffer = BytesIO()

            Image.fromarray(annotated_image).save(
                buffer,
                format="PNG"
            )

            st.download_button(
                "Download Annotated Image",
                data=buffer.getvalue(),
                file_name="siteguard_detection.png",
                mime="image/png"
            )

    else:
        st.markdown(
            '<div class="info-box">'
            '<b>Ready for image analysis</b><br>'
            'Upload an image to detect workers, helmets and missing helmets.'
            '</div>',
            unsafe_allow_html=True
        )


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

elif mode == "Video Analysis":

    st.markdown(
        '<div class="section-title">Video Detection</div>',
        unsafe_allow_html=True
    )

    uploaded_video = st.file_uploader(
        "Upload construction-site video footage",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("Run Video Analysis", type="primary"):

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:

                with tempfile.TemporaryDirectory() as temp_dir:

                    input_path = Path(temp_dir) / "input_video.mp4"
                    output_path = Path(temp_dir) / "annotated_video.mp4"

                    input_path.write_bytes(
                        uploaded_video.getvalue()
                    )

                    def update_progress(value):

                        progress_bar.progress(value)

                        status_text.caption(
                            f"Processing frames: {value * 100:.1f}%"
                        )

                    result_path, stats = detect_video(
                        model=model,
                        video_path=input_path,
                        output_path=output_path,
                        confidence=confidence,
                        progress_callback=update_progress
                    )

                    output_bytes = Path(result_path).read_bytes()

                status_text.success("Video analysis completed.")

                st.markdown(
                    '<div class="section-title">Detection Summary</div>',
                    unsafe_allow_html=True
                )

                counts = stats["detections"]

                show_detection_metrics(counts)

                st.markdown(
                    '<div class="section-title">Annotated Video</div>',
                    unsafe_allow_html=True
                )

                st.video(output_bytes)

                st.download_button(
                    "Download Annotated Video",
                    data=output_bytes,
                    file_name="siteguard_video_result.mp4",
                    mime="video/mp4"
                )

                st.markdown(
                    '<div class="section-title">Processing Performance</div>',
                    unsafe_allow_html=True
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    metric_card(
                        "FRAMES PROCESSED",
                        stats["total_frames"],
                        "blue"
                    )

                with col2:
                    metric_card(
                        "PROCESSING FPS",
                        stats["processing_fps"],
                        "green"
                    )

                with col3:
                    metric_card(
                        "INFERENCE TIME",
                        f'{stats["avg_inference_ms"]} ms',
                        "orange"
                    )

                st.markdown(
                    '<div class="section-title">Detection Distribution</div>',
                    unsafe_allow_html=True
                )

                if counts:

                    chart_data = pd.DataFrame(
                        list(counts.items()),
                        columns=["Class", "Detections"]
                    ).set_index("Class")

                    st.bar_chart(chart_data)

                st.caption(
                    f'Total processing time: '
                    f'{stats["total_processing_time"]} seconds'
                )

                st.caption(
                    f'Original video frame rate: '
                    f'{stats["original_fps"]} FPS'
                )

                st.caption(
                    "Detection counts accumulate across frames; "
                    "they do not represent unique workers."
                )

            except Exception as error:

                st.error(f"Video processing failed: {error}")

    else:

        st.markdown(
            '<div class="info-box">'
            '<b>Ready for video analysis</b><br>'
            'Upload MP4 footage to analyze PPE detection across video frames.'
            '</div>',
            unsafe_allow_html=True
        )
