# -*- coding: utf-8 -*-
"""
Dịch vụ OCR nhận diện và chuẩn hóa biển số xe Việt Nam (services/ocr_service.py).
Tích hợp pipeline 2 tầng chuyên biệt cho biển số Việt Nam 1 dòng & 2 dòng:
  - Tầng 1: Định vị biển số bằng YOLOv8m (models/plate_v4_yolov8m.pt)
  - Tầng 2: Đọc trọn vẹn cả 2 dòng bằng ResNet-34 + 4-Layer Transformer 2D (models/ocr_v5_vn.pt)
  - Fallback tự động sang PaddleOCR nếu không có trọng số chuyên biệt.
"""

import os
import sys
import site
import re
from pathlib import Path
import cv2
import numpy as np
from typing import List, Dict, Any, Optional

# Khống chế OpenMP và MKL threads để tránh deadlock khi chạy trong Flask thread
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"

# Windows DLL loading resolution cho thư viện NVIDIA CUDA trong virtualenv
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
    except Exception as e:
        print(f"[OCR Service] Lỗi cấu hình DLL NVIDIA: {e}")

import logging
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("paddle").setLevel(logging.ERROR)

import torch
import torch.nn as nn
import torchvision.models as tv_models
from ultralytics import YOLO
from config import MODELS_DIR

VN_OCR_VOCAB = "_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class VNPlateTransformerOCR(nn.Module):
    """Mạng ResNet-34 + 4-Layer Transformer 2D chuyên đọc biển số Việt Nam 1 dòng & 2 dòng."""
    def __init__(self, vocab_size: int = 37, num_slots: int = 10, d_model: int = 256, nhead: int = 8, num_layers: int = 4):
        super().__init__()
        res = tv_models.resnet34(weights=None)
        res.layer4[0].conv1.stride = (1, 1)
        if res.layer4[0].downsample is not None:
            res.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(
            res.conv1, res.bn1, res.relu, res.maxpool,
            res.layer1, res.layer2, res.layer3, res.layer4
        )
        self.proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.pos_embed = nn.Parameter(torch.randn(1, 6 * 12, d_model) * 0.02)
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean) / std
        feat = self.proj(self.backbone(x))
        B = feat.shape[0]
        mem = feat.flatten(2).transpose(1, 2) + self.pos_embed
        q = self.slot_queries.expand(B, -1, -1)
        return self.head(self.norm(self.decoder(q, mem)))


class OCRService:
    def __init__(self):
        """Khởi tạo bộ định vị biển số YOLOv8m (plate_v4) + OCR 2 dòng (ocr_v5_vn), kèm fallback PaddleOCR."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.plate_model = None
        self.vn_ocr_model = None
        self.ocr = None

        plate_path = MODELS_DIR / "plate_v4_yolov8m.pt"
        if not plate_path.exists():
            plate_path = MODELS_DIR / "plate_v3.pt"
        ocr_v5_path = MODELS_DIR / "ocr_v5_vn.pt"

        if plate_path.exists() and ocr_v5_path.exists():
            try:
                self.plate_model = YOLO(str(plate_path))
                self.vn_ocr_model = VNPlateTransformerOCR().to(self.device)
                self.vn_ocr_model.load_state_dict(
                    torch.load(str(ocr_v5_path), map_location=self.device, weights_only=True)
                )
                self.vn_ocr_model.eval()
                print(f"✅ Đã nạp hệ thống Biển số VN chuyên biệt: {plate_path.name} + {ocr_v5_path.name} ({self.device})")
            except Exception as e:
                print(f"⚠️ Lỗi nạp mô hình biển số VN chuyên biệt: {e}")
                self.plate_model = None
                self.vn_ocr_model = None

        if self.plate_model is None or self.vn_ocr_model is None:
            try:
                from paddleocr import PaddleOCR
                self.ocr = PaddleOCR(
                    lang='vi',
                    use_textline_orientation=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False
                )
                print("✅ Khởi tạo PaddleOCR (fallback)")
            except Exception as e:
                print(f"⚠️ Lỗi khởi tạo PaddleOCR: {e}")

    @staticmethod
    def fix_character_confusions(text: str, is_alpha_position: bool = False, is_digit_position: bool = False) -> str:
        """Sửa lỗi nhầm lẫn ký tự quang học phổ biến giữa chữ và số."""
        if is_digit_position:
            digit_map = {'O': '0', 'o': '0', 'D': '0', 'Q': '0',
                         'I': '1', 'l': '1', 'i': '1', '|': '1', 'L': '1',
                         'Z': '2', 'z': '2',
                         'E': '3',
                         'A': '4',
                         'S': '5', 's': '5',
                         'G': '6', 'b': '6',
                         'T': '7',
                         'B': '8',
                         'q': '9', 'g': '9'}
            for char, repl in digit_map.items():
                text = text.replace(char, repl)
        elif is_alpha_position:
            alpha_map = {'0': 'O', '1': 'I', '8': 'B', '5': 'S', '2': 'Z'}
            for char, repl in alpha_map.items():
                text = text.replace(char, repl)
        return text

    @classmethod
    def normalize_license_plate(cls, raw_text: str) -> Optional[str]:
        """
        Chuẩn hóa chuỗi văn bản thành định dạng biển số xe máy/ô tô Việt Nam chuẩn:
          - Xe máy 5 số (1 chữ 1 số): 20E1-182.30, 29S6-022.61
          - Xe máy 5 số thế hệ mới (2 chữ cái): 29AC-751.87, 19AA-323.73
          - Xe máy 4 số: 29F1-1234, 29AA-1234
          - Ô tô 5 số / 4 số: 30F-112.92, 51F-9999
        """
        cleaned = re.sub(r'[^A-Za-z0-9]', '', raw_text).upper()
        if len(cleaned) < 6 or len(cleaned) > 10:
            return None

        prov_part = cls.fix_character_confusions(cleaned[:2], is_digit_position=True)
        if not (prov_part.isdigit() and 11 <= int(prov_part) <= 99):
            return None

        rest = cleaned[2:]

        # Mẫu 1A: Xe máy 5 số (1 chữ + 1 số + 5 số) VD: 20E118230 -> 20E1-182.30
        m = re.match(r'^([A-Z])([0-9])([0-9]{5})$', rest)
        if m:
            return f"{prov_part}{m.group(1)}{m.group(2)}-{m.group(3)[:3]}.{m.group(3)[3:]}"

        # Mẫu 1B: Xe máy 5 số thế hệ mới (2 chữ cái + 5 số) VD: 29AC75187 -> 29AC-751.87
        m = re.match(r'^([A-Z]{2})([0-9]{5})$', rest)
        if m:
            return f"{prov_part}{m.group(1)}-{m.group(2)[:3]}.{m.group(2)[3:]}"

        # Mẫu 1C: Xe máy 4 số (1 chữ + 1 số hoặc 2 chữ + 4 số) VD: 29F11234 -> 29F1-1234
        m = re.match(r'^([A-Z][A-Z0-9])([0-9]{4})$', rest)
        if m:
            return f"{prov_part}{m.group(1)}-{m.group(2)}"

        # Mẫu 2A: Ô tô 5 số (1 chữ + 5 số) VD: 30F11292 -> 30F-112.92
        m = re.match(r'^([A-Z])([0-9]{5})$', rest)
        if m:
            return f"{prov_part}{m.group(1)}-{m.group(2)[:3]}.{m.group(2)[3:]}"

        # Mẫu 2B: Ô tô 4 số (1 chữ + 4 số) VD: 30A1234 -> 30A-1234
        m = re.match(r'^([A-Z])([0-9]{4})$', rest)
        if m:
            return f"{prov_part}{m.group(1)}-{m.group(2)}"

        # Mẫu 3: Ghép linh hoạt nếu vẫn đủ chữ + số
        if re.search(r'[A-Z]', rest) and re.search(r'[0-9]{3,}', rest):
            return f"{prov_part}-{rest}"

        return None

    def _read_crop_vn_ocr(self, crop_bgr: np.ndarray) -> tuple:
        """Đọc trọn 10 vị trí ký tự (2 dòng) từ ảnh cắt biển số bằng ResNet-34 Transformer."""
        rgb = cv2.cvtColor(cv2.resize(crop_bgr, (192, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.vn_ocr_model(x), dim=-1)
            confs, ids = probs.max(dim=-1)
        id_list = ids[0].cpu().tolist()
        conf_list = confs[0].cpu().tolist()
        p1 = "".join(VN_OCR_VOCAB[i] for i in id_list[:5]).replace("_", "")
        p2 = "".join(VN_OCR_VOCAB[i] for i in id_list[5:10]).replace("_", "")
        raw_text = f"{p1} {p2}".strip()
        non_pad_confs = [c for c, idx in zip(conf_list, id_list) if idx != 0]
        avg_conf = float(sum(non_pad_confs) / len(non_pad_confs)) if non_pad_confs else 0.0
        return raw_text, avg_conf

    def extract_text(self, img_path: str) -> List[Dict[str, Any]]:
        """
        Phát hiện toàn bộ biển số trong ảnh bằng YOLOv8m (plate_v4) và đọc trọn vẹn cả 2 dòng bằng ocr_v5_vn.
        """
        if not os.path.exists(img_path):
            return []

        try:
            data = np.fromfile(img_path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                return []

            h, w = img.shape[:2]

            if self.plate_model is not None and self.vn_ocr_model is not None:
                extracted_items: List[Dict[str, Any]] = []
                res = self.plate_model.predict(img, imgsz=960, conf=0.25, iou=0.45, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes:
                        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                        pw, ph = x2 - x1, y2 - y1
                        if pw < 14 or ph < 10:
                            continue
                        pad_x, pad_y = int(pw * 0.04), int(ph * 0.04)
                        cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
                        cx2, cy2 = min(w, int(x2) + pad_x), min(h, int(y2) + pad_y)
                        crop = img[cy1:cy2, cx1:cx2]
                        if crop.size == 0:
                            continue
                        raw_text, ocr_conf = self._read_crop_vn_ocr(crop)
                        if not raw_text:
                            continue
                        norm_plate = self.normalize_license_plate(raw_text)
                        det_conf = float(b.conf[0].item())
                        box_poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        extracted_items.append({
                            'raw_text': raw_text,
                            'text': norm_plate if norm_plate else raw_text,
                            'is_plate': norm_plate is not None,
                            'confidence': round(min(det_conf, ocr_conf), 3),
                            'box': box_poly
                        })
                return extracted_items

            if self.ocr is None:
                return []

            max_dim = 720
            scale = 1.0
            ocr_input_path = img_path
            temp_path = None
            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                resized_img = cv2.resize(img, (int(w * scale), int(h * scale)))
                temp_path = os.path.join(os.path.dirname(img_path), f"temp_ocr_scale_{os.path.basename(img_path)}")
                cv2.imwrite(temp_path, resized_img)
                ocr_input_path = temp_path

            extracted_items = []
            try:
                results = self.ocr.ocr(ocr_input_path, cls=False)
                if results and len(results) > 0 and results[0]:
                    for line in results[0]:
                        poly, (raw_text, conf) = line
                        text = raw_text.strip()
                        if not text:
                            continue
                        box = [[pt[0] / scale, pt[1] / scale] for pt in poly] if scale != 1.0 else poly
                        norm_plate = self.normalize_license_plate(text)
                        extracted_items.append({
                            'raw_text': text,
                            'text': norm_plate if norm_plate else text,
                            'is_plate': norm_plate is not None,
                            'confidence': float(conf),
                            'box': box
                        })
            except Exception:
                pass

            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            return extracted_items

        except Exception as e:
            print(f"[OCR Service] Lỗi trích xuất biển số: {e}")
            return []
