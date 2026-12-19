# -*- coding: utf-8 -*-
"""
Dịch vụ YOLOv8 Nhận diện Mũ bảo hiểm & Theo dõi Video (services/yolo_service.py).
Hỗ trợ cả YOLOv8n (siêu nhẹ, realtime) và YOLOv8s (độ chính xác cao hơn).
Bao gồm:
  - Tải model linh hoạt, fallback an toàn nếu chưa có weights huấn luyện
  - Cơ chế SAHI / Sliding Window Grid 3x3 với overlap 25% cho ảnh góc rộng / đông xe
  - Theo dõi đa đối tượng (Multi-Object Tracking) bằng `model.track(persist=True)` trên video
  - Trích xuất ảnh bằng chứng và OCR biển số trên khung hình có độ tin cậy cao nhất của từng Track ID.
"""

import os
import sys
import site
import math
import uuid
import time
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

# Tự động nạp CUDA DLL cho Windows
if sys.platform == 'win32':
    try:
        for sp in site.getsitepackages():
            nvidia_dir = os.path.join(sp, 'nvidia')
            if os.path.exists(nvidia_dir):
                for root, dirs, files in os.walk(nvidia_dir):
                    if root.endswith('bin'):
                        try:
                            os.add_dll_directory(root)
                        except Exception:
                            pass
    except Exception:
        pass

import torch
from ultralytics import YOLO
from config import (
    BASE_DIR, UPLOAD_FOLDER, VIOLATIONS_DIR, OUTPUT_DIR,
    YOLO_MODEL_N_PATH, YOLO_MODEL_S_PATH, BOX_COLORS, CLASS_NAMES
)

# Cache các model đã load để tránh nạp lại nhiều lần
_LOADED_MODELS: Dict[str, Any] = {}


def get_yolo_model(model_type: str = 'n') -> Optional[YOLO]:
    """
    Lấy instance mô hình YOLOv8 theo loại 'n' (nano) hoặc 's' (small).
    Tự động fallback nếu chưa có checkpoint huấn luyện.
    """
    model_type = 's' if str(model_type).lower().startswith('s') else 'n'
    if model_type in _LOADED_MODELS:
        return _LOADED_MODELS[model_type]

    weight_path = YOLO_MODEL_S_PATH if model_type == 's' else YOLO_MODEL_N_PATH

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if os.path.exists(weight_path):
            print(f"🔄 Nạp mô hình tùy biến: {weight_path} trên thiết bị ({device})")
            model = YOLO(str(weight_path))
        else:
            # Fallback sang pretrained yolov8n.pt/yolov8s.pt chính thức của Ultralytics
            fallback_name = f"yolov8{model_type}.pt"
            print(f"⚠️ Chưa tìm thấy {weight_path}. Tự động tải/sử dụng {fallback_name}...")
            model = YOLO(fallback_name)

        _LOADED_MODELS[model_type] = model
        return model
    except Exception as e:
        print(f"❌ Lỗi nạp mô hình YOLOv8{model_type}: {e}")
        return None


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Tính toán chỉ số giao diện (IoU) giữa 2 bounding box [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    return inter_area / float(box1_area + box2_area - inter_area + 1e-6)


def detect_helmet_image(
    image_path: str,
    model_type: str = 'n',
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    use_sahi: bool = False
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Phát hiện người đội mũ / không đội mũ bảo hiểm trên một bức ảnh.
    Hỗ trợ chế độ thường và chế độ SAHI (Sliding Window Grid 3x3) cho cảnh xa/đông đúc.

    Trả về:
        (detected_items, latency_ms)
    """
    model = get_yolo_model(model_type)
    if model is None:
        return [], 0.0

    start_time = time.time()

    if not use_sahi:
        results = model.predict(
            source=image_path,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False
        )
        detected_items = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                # Chuẩn hóa tên lớp
                if hasattr(result, 'names') and class_id in result.names:
                    raw_name = result.names[class_id].lower()
                    class_name = "helmet" if "no" not in raw_name and "helmet" in raw_name else "nohelmet"
                else:
                    class_name = CLASS_NAMES.get(class_id, "nohelmet" if class_id == 1 else "helmet")

                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detected_items.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'box': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                })

        latency_ms = (time.time() - start_time) * 1000.0
        return detected_items, latency_ms

    # Chế độ SAHI / Sliding Window Grid 3x3
    img = cv2.imread(image_path)
    if img is None:
        return [], 0.0

    h, w, _ = img.shape
    patches = []

    # 1. Ảnh toàn cục phân giải cao
    patches.append({'img': img, 'offset_x': 0, 'offset_y': 0, 'imgsz': max(1024, imgsz)})

    # 2. Lưới 3x3 với 25% overlap
    grid_size = 3
    step_x = w // grid_size
    step_y = h // grid_size
    overlap_x = int(step_x * 0.25)
    overlap_y = int(step_y * 0.25)

    for i in range(grid_size):
        for j in range(grid_size):
            x1 = max(0, j * step_x - (overlap_x if j > 0 else 0))
            y1 = max(0, i * step_y - (overlap_y if i > 0 else 0))
            x2 = min(w, (j + 1) * step_x + (overlap_x if j < grid_size - 1 else 0))
            y2 = min(h, (i + 1) * step_y + (overlap_y if i < grid_size - 1 else 0))

            patch_img = img[y1:y2, x1:x2]
            patches.append({'img': patch_img, 'offset_x': x1, 'offset_y': y1, 'imgsz': imgsz})

    all_detections = []
    for patch in patches:
        results = model.predict(
            source=patch['img'],
            conf=conf * 0.8,  # Giảm nhẹ ngưỡng cho từng patch để không sót
            iou=iou,
            imgsz=patch['imgsz'],
            verbose=False
        )
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                if hasattr(result, 'names') and class_id in result.names:
                    raw_name = result.names[class_id].lower()
                    class_name = "helmet" if "no" not in raw_name and "helmet" in raw_name else "nohelmet"
                else:
                    class_name = CLASS_NAMES.get(class_id, "nohelmet" if class_id == 1 else "helmet")

                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                all_detections.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'box': [
                        round(x1 + patch['offset_x'], 1),
                        round(y1 + patch['offset_y'], 1),
                        round(x2 + patch['offset_x'], 1),
                        round(y2 + patch['offset_y'], 1)
                    ]
                })

    # Lọc NMS tùy biến theo từng lớp
    all_detections.sort(key=lambda x: x['confidence'], reverse=True)
    final_items = []
    for item in all_detections:
        if item['confidence'] < conf:
            continue
        keep = True
        for final_item in final_items:
            iou_val = compute_iou(item['box'], final_item['box'])
            if item['class_name'] == final_item['class_name']:
                if iou_val > 0.35:
                    keep = False
                    break
            else:
                if iou_val > 0.75:
                    keep = False
                    break
        if keep:
            final_items.append(item)

    latency_ms = (time.time() - start_time) * 1000.0
    return final_items, latency_ms


def track_helmet_video(
    video_path: str,
    output_filename: str,
    model_type: str = 'n',
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    use_ocr: bool = True,
    ocr_service: Any = None,
    frame_skip: int = 2
) -> Dict[str, Any]:
    """
    Xử lý video phát hiện người không đội mũ bảo hiểm với Multi-Object Tracking.
    Sử dụng model.track(persist=True) để định danh từng người vi phạm qua Track ID.
    Lưu ảnh bằng chứng duy nhất cho mỗi ID vi phạm trên khung hình rõ nét nhất.
    Xuất video đã vẽ Bounding Box kèm bảng thống kê.
    """
    model = get_yolo_model(model_type)
    if model is None:
        raise RuntimeError("Không thể nạp mô hình YOLO")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở file video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = os.path.join(OUTPUT_DIR, output_filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    track_history: Dict[int, Dict[str, Any]] = {}
    frame_idx = 0
    start_time = time.time()
    processed_count = 0
    total_helmet_ids = set()
    total_nohelmet_ids = set()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            # Bỏ khung hình theo frame_skip để tối ưu hóa tốc độ
            if frame_idx % frame_skip != 0:
                out.write(frame)
                continue

            processed_count += 1

            # Gọi Tracking của YOLO
            results = model.track(
                source=frame,
                persist=True,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                verbose=False
            )

            current_detections = []
            for result in results:
                if result.boxes is None or len(result.boxes) == 0:
                    continue

                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    if hasattr(result, 'names') and cls_id in result.names:
                        raw_name = result.names[cls_id].lower()
                        class_name = "helmet" if "no" not in raw_name and "helmet" in raw_name else "nohelmet"
                    else:
                        class_name = CLASS_NAMES.get(cls_id, "nohelmet" if cls_id == 1 else "helmet")

                    conf_val = float(box.conf[0].item())
                    track_id = int(box.id[0].item()) if box.id is not None else -1
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                    current_detections.append({
                        'track_id': track_id,
                        'class_name': class_name,
                        'conf': conf_val,
                        'box': [x1, y1, x2, y2]
                    })

                    if class_name == "helmet":
                        if track_id > 0:
                            total_helmet_ids.add(track_id)
                        color = BOX_COLORS["helmet"]
                        label = f"ID:{track_id} Helmet ({conf_val:.2f})"
                    else:
                        if track_id > 0:
                            total_nohelmet_ids.add(track_id)
                        color = BOX_COLORS["nohelmet"]
                        label = f"ID:{track_id} NO HELMET ({conf_val:.2f})"

                        # Cập nhật khung hình tốt nhất cho từng ID vi phạm để làm bằng chứng
                        if track_id > 0:
                            box_area = (x2 - x1) * (y2 - y1)
                            if track_id not in track_history or conf_val > track_history[track_id]['conf']:
                                # Cắt vùng vi phạm (mở rộng vùng xuống dưới để bao gồm cả biển số xe máy)
                                exp_y2 = min(height, y2 + int((y2 - y1) * 7.5))
                                exp_x1 = max(0, x1 - int((x2 - x1) * 1.5))
                                exp_x2 = min(width, x2 + int((x2 - x1) * 1.5))
                                crop_img = frame[y1:exp_y2, exp_x1:exp_x2].copy()

                                track_history[track_id] = {
                                    'track_id': track_id,
                                    'conf': conf_val,
                                    'box': [x1, y1, x2, y2],
                                    'crop_frame': crop_img,
                                    'timestamp_sec': round(frame_idx / fps, 2),
                                    'frame_idx': frame_idx
                                }

                    # Vẽ Bounding Box và Label lên khung hình video
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            out.write(frame)

    finally:
        cap.release()
        out.release()

    total_time = max(0.001, time.time() - start_time)
    avg_fps = processed_count / total_time

    # Chạy OCR biển số cho các ID vi phạm đã gom được
    violation_records = []
    for t_id, info in track_history.items():
        evidence_filename = f"violation_track_{t_id}_{uuid.uuid4().hex[:6]}.jpg"
        evidence_path = os.path.join(VIOLATIONS_DIR, evidence_filename)
        cv2.imwrite(evidence_path, info['crop_frame'])

        plate_number = "Không đọc được"
        if use_ocr and ocr_service:
            try:
                ocr_results = ocr_service.extract_text(evidence_path)
                for item in ocr_results:
                    if item.get('is_plate') or item.get('text'):
                        plate_number = item['text']
                        break
            except Exception as e:
                print(f"[Video Tracker] Lỗi OCR cho track {t_id}: {e}")

        violation_records.append({
            'track_id': t_id,
            'confidence': round(info['conf'], 3),
            'timestamp': f"{info['timestamp_sec']}s",
            'evidence_image_url': f"/violations/{evidence_filename}",
            'evidence_filepath': evidence_path,
            'license_plate': plate_number
        })

    return {
        'total_frames': total_frames,
        'processed_frames': processed_count,
        'duration_seconds': round(total_time, 2),
        'average_fps': round(avg_fps, 1),
        'output_video_url': f"/outputs/{output_filename}",
        'unique_helmets': len(total_helmet_ids),
        'unique_violations': len(total_nohelmet_ids),
        'violation_rate': round(len(total_nohelmet_ids) / max(1, len(total_helmet_ids) + len(total_nohelmet_ids)) * 100, 1),
        'violations': violation_records
    }
