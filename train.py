# -*- coding: utf-8 -*-
"""
Kịch bản Huấn luyện Mô hình YOLOv8n và YOLOv8s (train.py).
Tự động thiết lập môi trường, huấn luyện trên tập dữ liệu Mũ bảo hiểm,
và sao lưu trọng số tối ưu (best.pt) vào thư mục models/ đúng định dạng:
  - models/helmet_yolov8n.pt
  - models/helmet_yolov8s.pt
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

from config import BASE_DIR, MODELS_DIR, YOLO_MODEL_N_PATH, YOLO_MODEL_S_PATH


def parse_arguments():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình YOLOv8 phát hiện người không đội mũ bảo hiểm.")
    parser.add_argument("--model", type=str, default="both", choices=["n", "s", "both"],
                        help="Chọn phiên bản mô hình cần huấn luyện: 'n' (nano), 's' (small), hoặc 'both' (cả hai).")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data_helmet.yaml"),
                        help="Đường dẫn đến tệp cấu hình dữ liệu YAML.")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Số lượng epochs huấn luyện.")
    parser.add_argument("--batch", type=int, default=16,
                        help="Kích thước batch size.")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Kích thước ảnh đầu vào (pixels).")
    parser.add_argument("--device", type=str, default="auto",
                        help="Thiết bị huấn luyện: '0' (GPU 0), 'cpu', hoặc 'auto'.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Số lượng CPU workers cho DataLoader.")
    return parser.parse_args()


def train_single_model(model_variant: str, data_yaml: str, epochs: int, batch: int, imgsz: int, device: str, workers: int):
    """
    Huấn luyện một phiên bản YOLOv8 ('n' hoặc 's') và lưu trọng số vào models/.
    """
    print("=" * 70)
    print(f"🚀 BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN: YOLOv8{model_variant}")
    print("=" * 70)

    # Chọn base model chính thức từ Ultralytics
    pretrained_name = f"yolov8{model_variant}.pt"
    target_save_path = YOLO_MODEL_S_PATH if model_variant == 's' else YOLO_MODEL_N_PATH

    # Kiểm tra thiết bị phần cứng
    if device == "auto":
        device_to_use = 0 if torch.cuda.is_available() else "cpu"
    else:
        device_to_use = device

    print(f"🖥️ Thiết bị sử dụng: {device_to_use} ({'GPU CUDA' if torch.cuda.is_available() else 'CPU'})")
    print(f"📁 Tệp cấu hình dữ liệu: {data_yaml}")
    print(f"⚙️ Tham số: Epochs={epochs}, Batch={batch}, ImgSize={imgsz}")

    # Khởi tạo mô hình
    model = YOLO(pretrained_name)

    # Khởi chạy huấn luyện
    project_dir = BASE_DIR / "runs" / "detect"
    run_name = f"train_helmet_yolov8{model_variant}"

    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device_to_use,
            workers=workers,
            project=str(project_dir),
            name=run_name,
            exist_ok=True,
            save=True,
            plots=True,
            patience=15,  # Early stopping sau 15 epochs không cải thiện
            verbose=True
        )

        # Định vị tệp best.pt vừa huấn luyện xong
        trained_best_pt = project_dir / run_name / "weights" / "best.pt"
        if trained_best_pt.exists():
            shutil.copy(trained_best_pt, target_save_path)
            print(f"✅ ĐÃ LƯU TRỌNG SỐ TỐI ƯU VÀO: {target_save_path}")
        else:
            print(f"⚠️ Không tìm thấy tệp {trained_best_pt}. Vui lòng kiểm tra thư mục runs/detect.")

    except Exception as e:
        print(f"❌ Xảy ra lỗi trong quá trình huấn luyện YOLOv8{model_variant}: {e}")
        import traceback
        traceback.print_exc()


def main():
    args = parse_arguments()

    # Kiểm tra sự tồn tại của tệp YAML
    if not os.path.exists(args.data):
        print(f"⚠️ Cảnh báo: Tệp cấu hình dữ liệu không tồn tại: {args.data}")
        print("💡 Hãy chuẩn bị tập dữ liệu theo cấu trúc của data_helmet.yaml trước khi chạy huấn luyện thực tế.")

    models_to_train = ["n", "s"] if args.model == "both" else [args.model]

    for variant in models_to_train:
        train_single_model(
            model_variant=variant,
            data_yaml=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers
        )

    print("\n" + "=" * 70)
    print("🎉 TẤT CẢ CÁC MÔ HÌNH ĐÃ ĐƯỢC HUẤN LUYỆN XONG!")
    print(f"Kiểm tra thư mục models/:")
    print(f" - {YOLO_MODEL_N_PATH} (Tồn tại: {YOLO_MODEL_N_PATH.exists()})")
    print(f" - {YOLO_MODEL_S_PATH} (Tồn tại: {YOLO_MODEL_S_PATH.exists()})")
    print("=" * 70)


if __name__ == "__main__":
    main()
