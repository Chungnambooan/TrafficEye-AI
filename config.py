# -*- coding: utf-8 -*-
"""
Tệp cấu hình trung tâm (config.py) cho hệ thống Giám sát và phát hiện vi phạm mũ bảo hiểm.
Chứa các thông số cấu hình đường dẫn thư mục, mô hình YOLO, ngưỡng phát hiện, OCR, Gemini API.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Nạp biến môi trường từ file .env
load_dotenv()

# Đường dẫn thư mục gốc dự án
BASE_DIR = Path(__file__).resolve().parent

# Thư mục tĩnh và lưu trữ dữ liệu
STATIC_DIR = BASE_DIR / "static"
UPLOAD_FOLDER = STATIC_DIR / "uploads"
VIOLATIONS_DIR = BASE_DIR / "violations"
OUTPUT_DIR = STATIC_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Tạo sẵn các thư mục cần thiết
for directory in [UPLOAD_FOLDER, VIOLATIONS_DIR, OUTPUT_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Cấu hình file CSV lưu trữ dữ liệu vi phạm
CSV_LOG_PATH = VIOLATIONS_DIR / "violations_log.csv"

# Cấu hình mô hình YOLO
YOLO_MODEL_N_PATH = MODELS_DIR / "helmet_yolov8n.pt"
YOLO_MODEL_S_PATH = MODELS_DIR / "helmet_yolov8s.pt"

# Danh sách lớp phát hiện: 0 là helmet (có mũ), 1 là nohelmet (không mũ)
CLASS_NAMES = {
    0: "helmet",
    1: "nohelmet"
}

# Màu sắc hiển thị Bounding Box (BGR format cho OpenCV)
BOX_COLORS = {
    "helmet": (70, 200, 70),     # Xanh lá cây (An toàn)
    "nohelmet": (50, 50, 235),    # Đỏ tươi (Vi phạm)
    "plate": (240, 160, 20)       # Vàng cam (Biển số xe)
}

# Ngưỡng mặc định
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 640

# Giới hạn kích thước file tải lên (50MB cho ảnh/video)
MAX_CONTENT_LENGTH = 50 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Cấu hình Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# Cấu hình video processing
VIDEO_FRAME_SKIP = 2  # Xử lý mỗi 2 khung hình để tối ưu FPS mà vẫn đảm bảo tracking
