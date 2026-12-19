# TrafficEye AI: Hệ Thống Giám Sát & Phát Hiện Không Đội Mũ Bảo Hiểm Giao Thông

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c)
![YOLOv8](https://img.shields.io/badge/YOLO-v8n%20%7C%20v8s-00FFFF)
![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR%20v4-red)
![Gemini](https://img.shields.io/badge/LLM-Gemini%202.5%20Flash-blueviolet)
![Flask](https://img.shields.io/badge/Backend-Flask-009688)

**TrafficEye AI** là giải pháp thông minh toàn diện phục vụ công tác giám sát trật tự an toàn giao thông đường bộ và hỗ trợ xử phạt nguội tự động. Hệ thống phát hiện người điều khiển mô tô, xe gắn máy không đội mũ bảo hiểm từ hình ảnh hoặc luồng video giao thông thời gian thực, tự động bóc tách biển số xe và ứng dụng mô hình ngôn ngữ lớn (LLM) để lập hồ sơ biên bản vi phạm chuẩn quy chuẩn pháp luật.

---

## 🎯 Tính Năng Cốt Lõi

1. **Nhận diện Mũ bảo hiểm đa mô hình (YOLOv8n / YOLOv8s):**
   - Hỗ trợ 2 lớp đối tượng: `helmet` (đã đội mũ - An toàn) và `nohelmet` (không đội mũ - Vi phạm).
   - Tùy chọn linh hoạt giữa phiên bản **YOLOv8n** (siêu nhẹ ~3.2M tham số, phục vụ thiết bị biên / Realtime) và **YOLOv8s** (~11.2M tham số, độ chính xác cao cho góc quay xa).
   - Tích hợp kỹ thuật **SAHI / Sliding Window Grid 3x3** với 25% overlap giúp phát hiện người không đội mũ ở những ngã tư đông xe hoặc camera đặt xa.

2. **Bóc tách & Chuẩn hóa Biển số xe vi phạm (PaddleOCR):**
   - Tự động nhận diện biển số xe máy Việt Nam (1 dòng và 2 dòng, định dạng 5 số và 4 số: `29A1-123.45`, `59X3-888.88`, `30E-999.99`).
   - Tích hợp bộ giải thuật sửa lỗi nhầm ký tự quang học phổ biến giữa chữ và số (như `O/0`, `I/1`, `B/8`, `S/5`, `Z/2`).
   - Cơ chế thu nhỏ ảnh động `max_dim=720` giúp tăng tốc độ CPU lên gấp 4 lần và map ngược tọa độ chính xác về ảnh gốc.

3. **Ghép nối không gian (Spatial Association):**
   - Thuật toán định vị không gian tự động liên kết vùng đầu của người vi phạm (`nohelmet`) với biển số xe máy nằm ngay phía dưới thân xe dựa trên khoảng cách Euclid chuẩn hóa và trọng số hướng trục.

4. **Giám sát Video & Theo dõi Đa đối tượng (Multi-Object Tracking - MOT):**
   - Sử dụng `model.track(persist=True)` gán **Track ID** duy nhất cho từng người điều khiển xe.
   - Cơ chế bắt giữ bằng chứng thông minh: Tự động chọn khung hình có độ tin cậy cao nhất của từng Track ID để lưu ảnh bằng chứng và OCR biển số (mỗi đối tượng vi phạm chỉ lưu 1 lần duy nhất, tránh trùng lặp).
   - Xuất video H.264 hoàn chỉnh đã vẽ Bounding Box (Xanh cho Helmet, Đỏ cho No-helmet kèm Track ID).

5. **Tự động Lập Biên bản Vi phạm với Gemini 2.5 Flash:**
   - Ứng dụng SDK `google-genai` với **Structured Outputs (JSON Schema)** để sinh nội dung hồ sơ: Tóm tắt tình huống vi phạm ( $\le 25$ từ), trích dẫn điều khoản xử phạt giao thông theo Nghị định 100/2019/NĐ-CP & 123/2021/NĐ-CP ( $\le 15$ từ), mức phạt tiền, gợi ý hành vi và phân loại mức độ nghiêm trọng.
   - Nguyên tắc nghiêm ngặt: Tuyệt đối không tự bịa đặt biển số xe nếu hình ảnh không nhìn rõ.
   - Có bộ nhớ đệm (Cache) chống trùng lặp và cơ chế Fallback Offline khi mất mạng hoặc chưa có API Key.

6. **Hồ sơ Báo cáo Chuẩn A4 (PDF) & Xuất dữ liệu CSV:**
   - Tập hợp các vi phạm thành một trang biên bản hoàn chỉnh.
   - Cho phép thẩm tra viên chỉnh sửa trực tiếp nội dung (`contenteditable`) trước khi in.
   - Xuất file PDF hoặc in trực tiếp chuẩn A4 theo nhiều giao diện (Chuẩn Cảnh sát, Đô thị hiện đại, Trung tâm chỉ huy).
   - Xuất file `violations_log.csv` ghi nhận chi tiết thời gian, biển số, mức phạt và đường dẫn ảnh bằng chứng.

7. **Đa ngôn ngữ & PWA:**
   - Giao diện và nội dung biên bản hỗ trợ 5 ngôn ngữ: 🇻🇳 Tiếng Việt, 🇬🇧 English, 🇯🇵 日本語, 🇰🇷 한국어, 🇨🇳 中文.
   - Chuẩn Progressive Web App (PWA) cài đặt được trên máy tính và điện thoại.

---

## 🏗️ Cấu Trúc Thư Mục Dự Án

```text
Food-Recognition-and-Menu-Generation/
├── config.py                 # Tệp cấu hình tập trung (đường dẫn, ngưỡng conf/iou, model, gemini)
├── app.py                    # Ứng dụng web Flask (API /analyze, /analyze_video, /download_csv)
├── data_helmet.yaml          # File cấu hình dữ liệu huấn luyện YOLO (classes: helmet, nohelmet)
├── train.py                  # Kịch bản huấn luyện mô hình YOLOv8n và YOLOv8s
├── evaluate.py               # Kịch bản đánh giá, đo FPS/latency và xuất bảng so sánh Markdown
├── requirements.txt          # Danh sách thư viện Python cần thiết
├── README.md                 # Tài liệu hướng dẫn sử dụng và triển khai
│
├── models/                   # Thư mục chứa trọng số mô hình đã huấn luyện
│   ├── helmet_yolov8n.pt     # Trọng số mô hình YOLOv8n
│   └── helmet_yolov8s.pt     # Trọng số mô hình YOLOv8s
│
├── services/                 # Các dịch vụ xử lý AI độc lập
│   ├── __init__.py
│   ├── yolo_service.py       # YOLOv8 detection, SAHI sliding window, Multi-Object Video Tracking
│   ├── ocr_service.py        # PaddleOCR tiếng Việt, regex biển số xe & sửa nhầm ký tự
│   └── gemini_service.py     # Gemini 2.5 Flash Structured Output sinh biên bản vi phạm
│
├── static/                   # Tài nguyên tĩnh của ứng dụng
│   ├── manifest.json         # Cấu hình PWA TrafficEye AI
│   ├── css/style.css         # Giao diện Dark theme trung tâm giám sát giao thông
│   ├── js/
│   │   ├── script.js         # Logic Frontend, webcam, upload, tracking progress, PDF export
│   │   └── translation.js    # Từ điển i18n 5 ngôn ngữ
│   ├── uploads/              # Lưu trữ ảnh/video người dùng tải lên
│   └── outputs/              # Lưu ảnh đã vẽ bounding box và video tracking H.264
│
├── templates/
│   └── index.html            # Giao diện Single Page (Phân tích ảnh, Video, Báo cáo vi phạm)
│
├── violations/               # Lưu trữ ảnh cắt bằng chứng và tệp nhật ký violations_log.csv
└── reports/                  # Thư mục lưu báo cáo đánh giá mô hình model_comparison.md
```

---

## 🚀 Hướng Dẫn Cài Đặt Trên Windows

### 1. Yêu cầu hệ thống
- Hệ điều hành: Windows 10/11 (64-bit).
- Python: Phiên bản `>= 3.10` hoặc `3.11` (Khuyến nghị 3.11).
- Card đồ họa NVIDIA hỗ trợ CUDA (Khuyến nghị nếu có GPU, hệ thống tự động fallback CPU nếu không có CUDA).

### 2. Thiết lập Môi trường ảo (.venv)

Mở **PowerShell** hoặc **Command Prompt** tại thư mục dự án:

```powershell
# Di chuyển vào thư mục dự án
cd d:\TNT\Food-Recognition-and-Menu-Generation

# Tạo môi trường ảo Python
python -m venv .venv

# Kích hoạt môi trường ảo trên Windows
.venv\Scripts\activate

# Cập nhật pip và cài đặt toàn bộ thư viện
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý trên Windows:** Mã nguồn đã tích hợp sẵn đoạn mã tự động phát hiện và liên kết các DLL của NVIDIA CUDA trong virtualenv (`os.add_dll_directory`) để tránh lỗi thiếu thư viện runtime.

### 3. Cấu hình biến môi trường (`.env`)

Tạo file `.env` tại thư mục gốc của dự án:

```env
# Khóa API của Google Gemini (Lấy miễn phí tại: https://aistudio.google.com/)
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

*(Nếu chưa cấu hình `GEMINI_API_KEY`, hệ thống vẫn hoạt động bình thường nhờ cơ chế Fallback Offline tự động trích xuất điều khoản theo quy định pháp luật Việt Nam).*

---

## 🚦 Khởi Chạy Ứng Dụng

Sau khi kích hoạt môi trường ảo:

```powershell
python app.py
```

Mở trình duyệt web và truy cập vào địa chỉ:
👉 **`http://localhost:5000`** hoặc **`http://127.0.0.1:5000`**

---

## 🧠 Huấn Luyện Mô Hình (Training)

Chuẩn bị tập dữ liệu ảnh chụp giao thông với nhãn YOLO (0: `helmet`, 1: `nohelmet`), cấu trúc thư mục như trong file `data_helmet.yaml`:

```text
datasets/helmet_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### Chạy huấn luyện:

```powershell
# Huấn luyện mô hình YOLOv8n (Nano)
python train.py --model n --epochs 50 --batch 16 --imgsz 640

# Huấn luyện mô hình YOLOv8s (Small)
python train.py --model s --epochs 50 --batch 16 --imgsz 640

# Huấn luyện cả 2 mô hình liên tiếp
python train.py --model both --epochs 50 --batch 16
```

Trọng số tốt nhất (`best.pt`) sẽ tự động được sao chép vào `models/helmet_yolov8n.pt` và `models/helmet_yolov8s.pt`.

---

## 📊 Đánh Giá & So Sánh Mô Hình (Evaluation)

Để kiểm thử độ chính xác (Precision, Recall, mAP@0.5, mAP@0.5:0.95), đo đạc độ trễ phần cứng và tốc độ khung hình (FPS):

```powershell
python evaluate.py --data data_helmet.yaml --imgsz 640
```

Kết quả sẽ được in dạng bảng ra màn hình console và tự động lưu vào tệp báo cáo:
👉 `reports/model_comparison.md`

---

## 📖 Hướng Dẫn Sử Dụng Giao Diện

1. **Tab "Phân Tích Ảnh":**
   - Chọn mô hình (YOLOv8n / YOLOv8s), kéo thanh trượt Độ tin cậy (Conf) và IoU.
   - Bật/Tắt tính năng SAHI (cho ảnh góc rộng) hoặc OCR biển số xe.
   - Tải ảnh lên hoặc bấm **"Mở Camera"** để giám sát trực tiếp.
   - Xem kết quả trực quan: Hộp đỏ (vi phạm), Hộp xanh (hợp lệ), Biển số xe đọc được và Trích xuất pháp lý từ Gemini.
   - Bấm **"➕ Thêm vào báo cáo"** ở từng trường hợp vi phạm.

2. **Tab "Phân Tích Video":**
   - Tải file video giao thông (MP4, AVI, MOV).
   - Hệ thống tự động theo dõi người đi xe qua từng Track ID, phát hiện vi phạm và bóc tách biển số.
   - Xem video phát lại đã vẽ bounding box và bộ sưu tập bằng chứng theo từng ID.
   - Bấm **"Tải Video Đã Xử Lý"** để lưu video làm bằng chứng.

3. **Tab "Báo Cáo Vi Phạm":**
   - Tập hợp danh sách các trường hợp vi phạm đã thu thập.
   - Nhấp chuột trực tiếp vào bất kỳ dòng văn bản nào (tiêu đề, tên lỗi, biển số, căn cứ xử phạt) để chỉnh sửa theo thực tế.
   - Lựa chọn mẫu giao diện (Chuẩn CSGT, Hiện đại, Tối).
   - Bấm **"🖨️ Xuất Biên Bản (PDF / In)"** để in hoặc lưu file PDF A4 phục vụ hồ sơ xử phạt.
   - Bấm **"Tải CSV Lịch Sử"** trên thanh công cụ để lấy toàn bộ dữ liệu lịch sử vi phạm phục vụ thống kê báo cáo.
