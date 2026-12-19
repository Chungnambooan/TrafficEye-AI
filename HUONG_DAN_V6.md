# TrafficEye AI • Phiên bản V6

Ứng dụng Flask phát hiện người đội mũ và không đội mũ trên ảnh, video. Trọng số YOLOv8s là V6. YOLOv8n là bản nhẹ cũ và vẫn được chọn khi mở trang.

## Chạy trên Windows

Giải nén ZIP. Mở PowerShell tại thư mục chứa app.py. Khuyến nghị Python 3.10 64-bit, đã kiểm tra trên 3.10.11 với các thư viện có sẵn. Nếu dùng máy mới, tạo môi trường và cài đặt như sau.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements-v6.txt
    .\.venv\Scripts\python.exe -m flask --app app run --host 127.0.0.1 --port 5000

Nếu máy đã cài đủ thư viện, dùng lệnh sau từ thư mục dự án.

    python -m flask --app app run --host 127.0.0.1 --port 5000

Mở http://127.0.0.1:5000 và chọn **YOLOv8s** ở thanh trên. Thử ảnh demo/camera.jpg trong bản ZIP, đặt Conf 0,25 và tắt SAHI cùng OCR để kiểm tra riêng bộ nhận diện mũ. Ảnh là một ví dụ được chọn từ tập kiểm thử UIT, không đại diện cho độ chính xác chung. Dừng ứng dụng bằng Ctrl+C trước khi chạy phiên khác trên cùng cổng.

PaddleOCR có thể tải trọng số lần đầu. Không cần khóa Gemini để thử nhận diện mũ. Ứng dụng dùng nội dung mẫu khi thiếu khóa. Chạy trên máy cá nhân, không công khai máy chủ. Cần kiểm tra thủ công kết quả trước khi sử dụng.

## Mô hình và kết quả

- models/helmet_yolov8s.pt là V6. SHA-256 76FB9B478519FE92943A0F21CFFE6F8C95F9DD308CF29A1A55D2E3A58A26F532.
- Trên 134 ảnh kiểm thử Việt Nam của UIT, mAP@50 đạt 45,68% ở 768 px và 45,30% ở 640 px. Tại 640 px, Conf 0,25, NMS IoU 0,45, tắt SAHI, nhận đúng 30 trong 79 trường hợp không mũ và có 5 cảnh báo nhầm. Kết quả chi tiết trong reports/viet6.
- V6 học tiếp từ V5 qua 7 vòng trộn 747 vùng ảnh MHDD có mũ với dữ liệu UIT rồi tinh chỉnh 9 vòng trên UIT. Chọn mô hình theo tập xác thực 45 ảnh. Tập kiểm thử đã được dùng để so sánh nhiều phiên bản.
- Dữ liệu gốc và ảnh ví dụ từ [UIT](https://github.com/d3m0l15h/CS114.ML_HelmetDetection). Nguồn bổ sung [MHDD](https://github.com/kunalagrawal2611/Motorcycle-Helmet-Detection-Dataset--MHDD-) và [HCMC Whole](https://universe.roboflow.com/segmentation-z6r2a/hcmc-whole/dataset/2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Vùng huấn luyện được cắt và thay đổi kích thước. Mô hình dùng [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- ZIP gồm mã nguồn chạy ứng dụng, hai bộ trọng số, báo cáo và ảnh mẫu. Bộ dữ liệu huấn luyện, lịch sử người dùng và khóa API không đi kèm. Các lệnh train.py và evaluate.py cần dữ liệu bên ngoài. Không chạy train.py khi chỉ muốn xem thử vì lệnh có thể ghi đè trọng số đang dùng.
