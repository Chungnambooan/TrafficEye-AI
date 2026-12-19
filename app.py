# -*- coding: utf-8 -*-
"""
Hệ thống Giám sát & Phát hiện Người đi xe máy không đội mũ bảo hiểm (app.py).
Flask Web Application kết nối YOLOv8 (n/s), PaddleOCR (biển số xe),
Spatial Association (ghép nối không gian) và Gemini 2.5 Flash (sinh biên bản vi phạm).
"""

import os
import sys
import time
import math
import uuid
import datetime
import csv
from pathlib import Path
from PIL import Image

# Khống chế đa luồng để tránh deadlock khi chạy PaddleOCR trong Flask thread
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"

from flask import Flask, render_template, request, jsonify, send_from_directory, send_file
import cv2
import numpy as np

from config import (
    UPLOAD_FOLDER, VIOLATIONS_DIR, OUTPUT_DIR, CSV_LOG_PATH,
    ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS,
    BOX_COLORS, DEFAULT_CONFIDENCE, DEFAULT_IOU, DEFAULT_IMGSZ
)
from services.yolo_service import detect_helmet_image, track_helmet_video
from services.ocr_service import OCRService
from services.gemini_service import generate_violation_report

app = Flask(__name__, template_folder='.')
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB

# Khởi tạo dịch vụ OCR
try:
    ocr_service = OCRService()
    print("✅ OCR Service (PaddleOCR) đã sẵn sàng!")
except Exception as e:
    print(f"⚠️ Lỗi khởi tạo OCR: {e}")
    ocr_service = None


def init_csv_log():
    """Khởi tạo file CSV ghi nhận nhật ký vi phạm nếu chưa tồn tại."""
    if not os.path.exists(CSV_LOG_PATH):
        with open(CSV_LOG_PATH, mode='w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                "Mã sự vụ", "Thời gian", "Nguồn", "Hành vi vi phạm",
                "Độ tin cậy (%)", "Biển số xe", "Mức phạt dự kiến",
                "Đường dẫn ảnh bằng chứng", "Tóm tắt biên bản"
            ])

init_csv_log()


def log_violation_to_csv(case_id, timestamp, source_name, violation_behavior, conf, plate, fine, img_path, summary):
    """Ghi nhận một bản ghi vi phạm vào file CSV."""
    try:
        with open(CSV_LOG_PATH, mode='a', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                case_id, timestamp, source_name, violation_behavior,
                f"{conf * 100:.1f}", plate, fine, img_path, summary
            ])
    except Exception as e:
        print(f"⚠️ Lỗi ghi file CSV: {e}")


def get_centroid_poly(poly):
    """Tính tọa độ tâm của đa giác hoặc polygon."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def spatial_association_plate(nohelmet_box, ocr_items, img_w, img_h):
    """
    Ghép cặp không gian theo tỷ lệ hình học thực tế (Scale-Invariant Spatial Association):
    Liên kết hộp đầu người không đội mũ với biển số xe máy nằm thẳng phía dưới,
    đồng thời kiểm tra tương quan kích thước giữa chiều rộng biển số và chiều rộng đầu người
    để KHÔNG ghép nhầm biển số xe ở xa trong nền.
    """
    if not ocr_items:
        return "Không đọc được", None

    hx1, hy1, hx2, hy2 = nohelmet_box
    head_w = max(float(hx2 - hx1), 1.0)
    head_h = max(float(hy2 - hy1), 1.0)
    head_cx = (hx1 + hx2) / 2.0
    head_cy = (hy1 + hy2) / 2.0

    candidates = []
    for item in ocr_items:
        poly = item['box']
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        ox = sum(xs) / len(xs)
        oy = sum(ys) / len(ys)
        plate_w = max(max(xs) - min(xs), 1.0)
        plate_h = max(max(ys) - min(ys), 1.0)

        # 1. Biển số xe máy bắt buộc nằm PHÍA DƯỚI đầu người lái
        if oy <= hy2:
            continue

        # 2. Kiểm tra tương quan tỷ lệ kích thước (biển số ~19cm vs đầu người ~19cm)
        # Loại bỏ biển số quá nhỏ của xe đậu ở tít phía xa hoặc quá lớn của xe khác gần camera hơn
        size_ratio = plate_w / head_w
        if size_ratio < 0.42 or size_ratio > 2.6:
            continue

        # 3. Tọa độ tương đối theo kích thước đầu người (bất biến với ảnh cận hay camera xa)
        dx_rel = abs(ox - head_cx) / head_w
        dy_rel = (oy - head_cy) / head_h

        # Biển số nằm trong hành lang dọc bên dưới xe (không lệch ngang quá 2.5 lần bề rộng đầu)
        if dx_rel > 2.5 or dy_rel < 1.3 or dy_rel > 11.5:
            continue

        # Điểm khoảng cách tổng hợp (càng nhỏ càng khớp chính xác)
        # Ưu tiên mạnh: thẳng trục đứng (dx_rel nhỏ), tỷ lệ kích thước gần 1.1, khoảng cách dọc ~4.8x chiều cao đầu
        scale_penalty = abs(math.log(max(size_ratio / 1.1, 0.1)))
        score = dx_rel * 2.6 + abs(dy_rel - 4.8) * 0.40 + scale_penalty * 1.8
        if item.get('is_plate', False):
            score *= 0.75

        candidates.append((score, item))

    candidates.sort(key=lambda x: x[0])
    if candidates:
        best_item = candidates[0][1]
        return best_item['text'], best_item['box']

    return "Không đọc được", None


# ==========================================
# CÁC ROUTE PHỤC VỤ DỮ LIỆU TĨNH & FILE
# ==========================================

@app.route('/health')
def health():
    return jsonify({"status": "OK", "timestamp": time.time()}), 200

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/violations/<path:filename>')
def serve_violation_image(filename):
    return send_from_directory(VIOLATIONS_DIR, filename)

@app.route('/outputs/<path:filename>')
def serve_output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)

@app.route('/download_csv')
def download_csv():
    if os.path.exists(CSV_LOG_PATH):
        return send_file(CSV_LOG_PATH, as_attachment=True, download_name="danh_sach_vi_pham_giao_thong.csv")
    return jsonify({"error": "Chưa có dữ liệu vi phạm."}), 404


# ==========================================
# QUẢN LÝ & XÓA ẢNH BẰNG CHỨNG (VIOLATIONS)
# ==========================================

@app.route('/api/evidences', methods=['GET'])
def list_evidences():
    """Liệt kê tất cả ảnh bằng chứng hiện có trong thư mục violations/."""
    try:
        items = []
        if os.path.exists(VIOLATIONS_DIR):
            for entry in os.scandir(VIOLATIONS_DIR):
                if entry.is_file():
                    ext = Path(entry.name).suffix.lower()
                    if ext in ALLOWED_IMAGE_EXTENSIONS:
                        stat = entry.stat()
                        items.append({
                            'filename': entry.name,
                            'url': f"/violations/{entry.name}",
                            'size_kb': round(stat.st_size / 1024.0, 1),
                            'created_at': datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                            'mtime': stat.st_mtime
                        })
        items.sort(key=lambda x: x['mtime'], reverse=True)
        for item in items:
            item.pop('mtime', None)
        return jsonify({'success': True, 'evidences': items, 'total': len(items)})
    except Exception as e:
        return jsonify({'success': False, 'error': f"Lỗi đọc thư mục bằng chứng: {str(e)}"}), 500


@app.route('/api/evidences/delete', methods=['POST'])
def delete_evidence():
    """Xóa một ảnh bằng chứng cụ thể trong thư mục violations/."""
    data = request.get_json(silent=True) or {}
    raw_name = data.get('filename') or data.get('image_url') or ''
    filename = os.path.basename(raw_name.strip())

    if not filename:
        return jsonify({'success': False, 'error': 'Thiếu tên file ảnh cần xóa.'}), 400

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({'success': False, 'error': 'Chỉ được phép xóa tệp hình ảnh bằng chứng.'}), 400

    target_path = Path(VIOLATIONS_DIR).resolve() / filename
    if target_path.parent != Path(VIOLATIONS_DIR).resolve():
        return jsonify({'success': False, 'error': 'Đường dẫn không hợp lệ.'}), 400

    if not target_path.exists():
        return jsonify({'success': False, 'error': 'Ảnh bằng chứng không tồn tại hoặc đã bị xóa.'}), 404

    try:
        os.remove(target_path)
        return jsonify({'success': True, 'deleted': filename})
    except Exception as e:
        return jsonify({'success': False, 'error': f"Không thể xóa file: {str(e)}"}), 500


@app.route('/api/evidences/clear', methods=['POST'])
def clear_evidences():
    """Xóa toàn bộ ảnh bằng chứng trong thư mục violations/ (giữ lại file CSV lịch sử)."""
    try:
        deleted_count = 0
        if os.path.exists(VIOLATIONS_DIR):
            for entry in os.scandir(VIOLATIONS_DIR):
                if entry.is_file() and Path(entry.name).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    os.remove(entry.path)
                    deleted_count += 1
        return jsonify({'success': True, 'deleted_count': deleted_count})
    except Exception as e:
        return jsonify({'success': False, 'error': f"Lỗi khi xóa ảnh bằng chứng: {str(e)}"}), 500


# ==========================================
# ENDPOINT PHÂN TÍCH ẢNH (POST /analyze)
# ==========================================

@app.route('/analyze', methods=['POST'])
def analyze_image():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Không tìm thấy file ảnh tải lên'}), 400

    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({'success': False, 'error': 'Chưa chọn file'}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({'success': False, 'error': f'Định dạng ảnh không hợp lệ ({ext})'}), 400

    try:
        # Lưu file tải lên
        unique_id = uuid.uuid4().hex[:8]
        safe_filename = f"img_{unique_id}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
        file.save(filepath)

        # Đọc các tham số
        model_type = request.form.get('model', 'n')
        conf = float(request.form.get('conf', DEFAULT_CONFIDENCE))
        iou = float(request.form.get('iou', DEFAULT_IOU))
        imgsz = int(request.form.get('imgsz', DEFAULT_IMGSZ))
        use_sahi = request.form.get('sahi', 'false').lower() in ['true', '1', 'yes']
        use_ocr = request.form.get('ocr', 'true').lower() in ['true', '1', 'yes']
        target_language = request.form.get('language', 'Vietnamese')
        mode = request.form.get('mode', 'scan')  # 'scan' hoặc 'report'

        # 1. Phát hiện bằng YOLOv8
        detected_items, latency_ms = detect_helmet_image(
            filepath, model_type=model_type, conf=conf, iou=iou, imgsz=imgsz, use_sahi=use_sahi
        )

        orig_cv_img = cv2.imread(filepath)
        if orig_cv_img is None:
            return jsonify({'success': False, 'error': 'Không thể đọc file ảnh'}), 500

        img_h, img_w = orig_cv_img.shape[:2]

        # 2. Chạy OCR phát hiện biển số nếu bật
        ocr_items = []
        if use_ocr and ocr_service:
            try:
                ocr_items = ocr_service.extract_text(filepath)
            except Exception as e:
                print(f"⚠️ Lỗi OCR: {e}")

        # 3. Phân loại và xử lý từng phát hiện
        annotated_img = orig_cv_img.copy()
        processed_detections = []
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        helmet_count = 0
        nohelmet_count = 0

        for idx, item in enumerate(detected_items):
            c_name = item['class_name']
            confidence = item['confidence']
            x1, y1, x2, y2 = [int(v) for v in item['box']]

            if c_name == 'helmet':
                helmet_count += 1
                color = BOX_COLORS['helmet']
                label_text = f"Helmet {confidence:.2f}"
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated_img, label_text, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

                processed_detections.append({
                    'id': f"{unique_id}_{idx}",
                    'class_name': 'helmet',
                    'confidence': round(confidence, 3),
                    'box': [x1, y1, x2, y2],
                    'license_plate': "Hợp lệ",
                    'image_url': f"/static/uploads/{safe_filename}",
                    'violation_report': {
                        'violation_summary': 'Người điều khiển chấp hành đội mũ bảo hiểm.',
                        'severity_level': 'An toàn',
                        'traffic_behavior': 'Chấp hành nghiêm chỉnh',
                        'legal_note': 'Không vi phạm',
                        'tags': ['Đã đội mũ', 'An toàn']
                    }
                })
            else:
                nohelmet_count += 1
                # Ghép nối không gian tìm biển số xe máy tương ứng
                plate_number, plate_box = spatial_association_plate(item['box'], ocr_items, img_w, img_h)

                # Cắt ảnh bằng chứng vi phạm
                crop_y1 = max(0, y1 - int((y2 - y1) * 0.2))
                crop_y2 = min(img_h, y2 + int((y2 - y1) * 1.5))
                crop_x1 = max(0, x1 - int((x2 - x1) * 0.3))
                crop_x2 = min(img_w, x2 + int((x2 - x1) * 0.3))
                cropped_evidence = orig_cv_img[crop_y1:crop_y2, crop_x1:crop_x2]

                evidence_filename = f"evidence_{unique_id}_{idx}.jpg"
                evidence_filepath = os.path.join(VIOLATIONS_DIR, evidence_filename)
                cv2.imwrite(evidence_filepath, cropped_evidence)

                # Sinh biên bản vi phạm bằng Gemini 2.5 Flash
                gemini_report = generate_violation_report(
                    class_name="nohelmet",
                    confidence=confidence,
                    license_plate=plate_number,
                    target_language=target_language
                )

                # Ghi nhật ký CSV
                case_id = f"VP-{unique_id.upper()}-{idx+1}"
                log_violation_to_csv(
                    case_id=case_id,
                    timestamp=now_str,
                    source_name=file.filename,
                    violation_behavior=gemini_report.get('traffic_behavior', 'Không đội mũ bảo hiểm'),
                    conf=confidence,
                    plate=plate_number,
                    fine=gemini_report.get('legal_note', '400k-600k'),
                    img_path=f"/violations/{evidence_filename}",
                    summary=gemini_report.get('violation_summary', '')
                )

                # Vẽ Bounding Box đỏ
                color = BOX_COLORS['nohelmet']
                label_text = f"NO HELMET {confidence:.2f} | BS: {plate_number}"
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
                cv2.putText(annotated_img, label_text, (x1, max(24, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

                # Nếu có biển số và tọa độ biển số, vẽ viền vàng cho biển số
                if plate_box:
                    poly_pts = np.array(plate_box, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(annotated_img, [poly_pts], isClosed=True, color=BOX_COLORS['plate'], thickness=2)

                processed_detections.append({
                    'id': case_id,
                    'class_name': 'nohelmet',
                    'confidence': round(confidence, 3),
                    'box': [x1, y1, x2, y2],
                    'license_plate': plate_number,
                    'image_url': f"/violations/{evidence_filename}",
                    'violation_report': gemini_report
                })

        # Lưu ảnh đã vẽ bounding box vào outputs
        annotated_filename = f"annotated_{safe_filename}"
        annotated_filepath = os.path.join(OUTPUT_DIR, annotated_filename)
        cv2.imwrite(annotated_filepath, annotated_img)

        total_detected = helmet_count + nohelmet_count
        violation_rate = round((nohelmet_count / max(1, total_detected)) * 100, 1)

        statistics = {
            'helmet_count': helmet_count,
            'nohelmet_count': nohelmet_count,
            'total_detected': total_detected,
            'violation_rate': violation_rate,
            'latency_ms': round(latency_ms, 1),
            'estimated_fps': round(1000.0 / max(1.0, latency_ms), 1)
        }

        return jsonify({
            'success': True,
            'mode': mode,
            'annotated_image_url': f"/outputs/{annotated_filename}",
            'original_image_url': f"/static/uploads/{safe_filename}",
            'statistics': statistics,
            'detections': processed_detections
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f"Lỗi máy chủ: {str(e)}"}), 500


# ==========================================
# ENDPOINT PHÂN TÍCH VIDEO (POST /analyze_video)
# ==========================================

@app.route('/analyze_video', methods=['POST'])
def analyze_video():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Không có file video'}), 400

    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({'success': False, 'error': 'Chưa chọn file video'}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return jsonify({'success': False, 'error': f'Định dạng video không hỗ trợ ({ext})'}), 400

    try:
        unique_id = uuid.uuid4().hex[:8]
        safe_video_name = f"vid_{unique_id}_{file.filename}"
        video_filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_video_name)
        file.save(video_filepath)

        model_type = request.form.get('model', 'n')
        conf = float(request.form.get('conf', DEFAULT_CONFIDENCE))
        iou = float(request.form.get('iou', DEFAULT_IOU))
        imgsz = int(request.form.get('imgsz', DEFAULT_IMGSZ))
        use_ocr = request.form.get('ocr', 'true').lower() in ['true', '1', 'yes']
        target_language = request.form.get('language', 'Vietnamese')

        output_video_name = f"tracked_{unique_id}.mp4"

        # Chạy tracking video
        video_result = track_helmet_video(
            video_path=video_filepath,
            output_filename=output_video_name,
            model_type=model_type,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            use_ocr=use_ocr,
            ocr_service=ocr_service
        )

        # Bổ sung biên bản Gemini cho từng trường hợp vi phạm độc nhất đã tracking
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        enriched_violations = []

        for v in video_result['violations']:
            t_id = v['track_id']
            plate = v['license_plate']
            conf_val = v['confidence']

            gemini_report = generate_violation_report(
                class_name="nohelmet",
                confidence=conf_val,
                license_plate=plate,
                target_language=target_language
            )

            case_id = f"VID-{unique_id.upper()}-T{t_id}"
            log_violation_to_csv(
                case_id=case_id,
                timestamp=now_str,
                source_name=file.filename,
                violation_behavior=gemini_report.get('traffic_behavior', 'Không đội mũ bảo hiểm'),
                conf=conf_val,
                plate=plate,
                fine=gemini_report.get('legal_note', '400k-600k'),
                img_path=v['evidence_image_url'],
                summary=gemini_report.get('violation_summary', '')
            )

            v['case_id'] = case_id
            v['violation_report'] = gemini_report
            enriched_violations.append(v)

        video_result['violations'] = enriched_violations

        return jsonify({
            'success': True,
            'data': video_result
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f"Lỗi phân tích video: {str(e)}"}), 500


if __name__ == '__main__':
    # Chạy trên port 5000
    print("🚀 Máy chủ giám sát vi phạm mũ bảo hiểm đang chạy tại http://127.0.0.1:5000")
    app.run(debug=True, port=5000, host="0.0.0.0")
