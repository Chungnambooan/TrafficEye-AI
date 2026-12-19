# -*- coding: utf-8 -*-
"""
Dịch vụ tích hợp Gemini API (services/gemini_service.py).
Sử dụng SDK google-genai với Structured Outputs (JSON Schema) để sinh biên bản
tóm tắt vi phạm giao thông (không đội mũ bảo hiểm).
Bao gồm bộ nhớ đệm (cache), xử lý lỗi/rate limit, đa ngôn ngữ và quy tắc nghiêm ngặt:
KHÔNG tự bịa biển số hay tình tiết không thấy trên ảnh.
"""

import os
import json
from typing import Dict, Any, Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY", "")

client = None
if API_KEY:
    try:
        client = genai.Client(api_key=API_KEY)
        print("✅ Gemini API Client đã được khởi tạo thành công!")
    except Exception as e:
        print(f"⚠️ Không thể khởi tạo Gemini Client: {e}")

# Bộ nhớ đệm (in-memory cache) tránh gọi lại nhiều lần cho cùng một tình huống
_GEMINI_CACHE: Dict[str, Dict[str, Any]] = {}


def generate_violation_report(
    class_name: str,
    confidence: float,
    license_plate: Optional[str] = None,
    location_desc: Optional[str] = None,
    target_language: str = "Vietnamese"
) -> Dict[str, Any]:
    """
    Sinh biên bản vi phạm giao thông tóm tắt sử dụng Gemini 2.5 Flash.

    Tham số:
        class_name: "nohelmet" hoặc "helmet"
        confidence: Độ tin cậy phát hiện (0.0 đến 1.0)
        license_plate: Biển số xe đọc được từ OCR (hoặc "Không đọc được")
        location_desc: Vị trí hoặc ngữ cảnh bổ sung
        target_language: Ngôn ngữ đầu ra (Vietnamese, English, Japanese, Korean, Chinese)

    Trả về:
        Dict chứa thông tin biên bản vi phạm chuẩn hóa JSON.
    """
    plate_text = license_plate if (license_plate and license_plate != "Không đọc được") else "Chưa nhận diện rõ"

    # Kiểm tra cache
    cache_key = f"{class_name}_{round(confidence, 2)}_{plate_text}_{target_language}"
    if cache_key in _GEMINI_CACHE:
        return _GEMINI_CACHE[cache_key]

    # Trả về mẫu mặc định khi phát hiện người đội mũ an toàn hoặc chưa cấu hình API Key
    if class_name == "helmet":
        result = {
            "violation_summary": "Người điều khiển phương tiện chấp hành nghiêm chỉnh việc đội mũ bảo hiểm khi tham gia giao thông.",
            "severity_level": "An toàn",
            "traffic_behavior": "Chấp hành đúng luật giao thông đường bộ",
            "legal_note": "Không vi phạm quy định về an toàn giao thông.",
            "tags": ["Đã đội mũ", "Hợp lệ", "An toàn"]
        }
        return result

    if not client:
        # Fallback offline chuẩn xác theo quy định NĐ 100/2019/NĐ-CP & NĐ 123/2021/NĐ-CP
        fallback_data = {
            "violation_summary": f"Người điều khiển xe máy không đội mũ bảo hiểm khi lưu thông. Biển số ghi nhận: {plate_text}.",
            "severity_level": "Vi phạm quy định",
            "traffic_behavior": "Không đội mũ bảo hiểm cho người đi mô tô, xe máy",
            "legal_note": "Phạt tiền từ 400.000đ đến 600.000đ theo Điểm b Khoản 4 Điều 2 Nghị định 123/2021/NĐ-CP.",
            "tags": ["Không mũ bảo hiểm", f"BS: {plate_text}", "Phạt 400k-600k", "Mức độ: Cao"]
        }
        return fallback_data

    # Prompt chuyên dụng cho thẩm tra viên an toàn giao thông
    prompt = f"""
    Bạn là trợ lý chuyên gia giám định camera giao thông và xử phạt nguội thông minh.
    Thông tin vi phạm được trích xuất từ mô hình AI thị giác máy tính:
    - Hành vi phát hiện: Người điều khiển/ngồi trên xe máy KHÔNG ĐỘI MŨ BẢO HIỂM (nohelmet)
    - Độ tin cậy mô hình phát hiện: {confidence * 100:.1f}%
    - Biển số xe máy trích xuất được từ OCR: "{plate_text}"
    - Ngôn ngữ yêu cầu tạo biên bản: {target_language}

    QUY TẮC CỐT LÕI (TUYỆT ĐỐI TUÂN THỦ):
    1. KHÔNG ĐƯỢC TỰ BỊA ĐẶT hay suy diễn biển số xe khác nếu thông tin cung cấp là "{plate_text}".
    2. Mô tả ngắn gọn tình huống vi phạm (violation_summary) trong phạm vi TỐI ĐA 25 TỪ.
    3. Trích dẫn điều khoản/mức phạt giao thông ngắn gọn (legal_note) trong phạm vi TỐI ĐA 15 TỪ.
       (Tại Việt Nam: Phạt tiền từ 400.000đ - 600.000đ theo NĐ 100/2019/NĐ-CP sửa đổi bởi NĐ 123/2021/NĐ-CP).
    4. Gợi ý hành vi (traffic_behavior): Tên lỗi vi phạm chuẩn mực.
    5. Mức độ nghiêm trọng (severity_level): "Cảnh báo" hoặc "Nghiêm trọng" (hoặc từ dịch tương đương).
    6. Tạo 3 đến 4 nhãn (tags) ngắn gọn (ví dụ: ["Không mũ bảo hiểm", "Xe máy", "Phạt 400k-600k", "Mức độ: Cao"]).
    7. Toàn bộ các trường văn bản PHẢI ĐƯỢC VIẾT BẰNG {target_language}.
    """

    response_schema = {
        "type": "OBJECT",
        "properties": {
            "violation_summary": {"type": "STRING"},
            "severity_level": {"type": "STRING"},
            "traffic_behavior": {"type": "STRING"},
            "legal_note": {"type": "STRING"},
            "tags": {
                "type": "ARRAY",
                "items": {"type": "STRING"}
            }
        },
        "required": ["violation_summary", "severity_level", "traffic_behavior", "legal_note", "tags"]
    }

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema
            )
        )
        data = json.loads(response.text)
        _GEMINI_CACHE[cache_key] = data
        return data

    except Exception as e:
        print(f"[Gemini Service] Lỗi gọi Gemini: {e}")
        fallback_data = {
            "violation_summary": f"Phát hiện người điều khiển xe không đội mũ bảo hiểm. Biển kiểm soát: {plate_text}.",
            "severity_level": "Nghiêm trọng",
            "traffic_behavior": "Không đội mũ bảo hiểm khi lái xe máy",
            "legal_note": "Phạt 400.000đ - 600.000đ theo NĐ 100/2019/NĐ-CP.",
            "tags": ["Không mũ bảo hiểm", f"BS: {plate_text}", "Phạt 400k-600k"]
        }
        return fallback_data
