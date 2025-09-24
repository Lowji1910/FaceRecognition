import cv2
import numpy as np
import os
import json
from PIL import Image
from typing import Dict, Tuple, List
from utils import path_dataset, path_trainer_dir, path_trainer_file, path_users_json, ensure_dirs

ensure_dirs()
dataset_path = path_dataset()
trainer_dir = path_trainer_dir()
trainer_file = path_trainer_file()
users_file = path_users_json()

recognizer = cv2.face.LBPHFaceRecognizer_create()
# Sử dụng haarcascade đi kèm OpenCV để tránh lỗi thiếu file local
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

def parse_employee_folder(folder_name: str) -> Tuple[str, str]:
    """Từ tên thư mục dạng '<employee_id>_<name>' tách ra (employee_id, name)."""
    if "_" in folder_name:
        emp_id, name = folder_name.split("_", 1)
        return emp_id.strip(), name.strip()
    # Nếu không theo chuẩn, dùng nguyên tên làm id và name
    return folder_name.strip(), folder_name.strip()


def collect_dataset(dataset_root) -> Tuple[List[np.ndarray], List[int], Dict[int, str]]:
    """
    Duyệt cấu trúc dataset/<user_name>/*.jpg và ánh xạ user_name -> user_id.
    Trả về (faces, ids, id_to_name)
    """
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {dataset_root}")

    # Duyệt thư mục người dùng và ánh xạ employee_id -> nhãn số (label)
    folders = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))]
    # Đảm bảo thứ tự ổn định theo employee_id
    parsed = []
    for d in folders:
        emp_id, name = parse_employee_folder(d)
        parsed.append((emp_id, name, d))
    parsed.sort(key=lambda x: x[0])

    emp_to_label: Dict[str, int] = {emp_id: idx for idx, (emp_id, _, _) in enumerate(parsed, start=1)}
    label_to_emp: Dict[int, str] = {label: emp_id for emp_id, label in zip(emp_to_label.keys(), emp_to_label.values())}

    faces, ids = [], []
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for emp_id, name, folder in parsed:
        user_dir = os.path.join(dataset_root, folder)
        for fname in os.listdir(user_dir):
            fpath = os.path.join(user_dir, fname)
            _, ext = os.path.splitext(fname.lower())
            if ext not in supported_exts or not os.path.isfile(fpath):
                continue

            # Đọc ảnh xám
            try:
                gray_img = Image.open(fpath).convert('L')
            except Exception:
                continue
            img_numpy = np.array(gray_img, 'uint8')

            # Tùy chọn: phát hiện khuôn mặt và cắt ROI nếu có, nếu không dùng toàn ảnh
            detected = face_cascade.detectMultiScale(img_numpy, scaleFactor=1.2, minNeighbors=5)
            if len(detected) > 0:
                for (x, y, w, h) in detected:
                    faces.append(img_numpy[y:y+h, x:x+w])
                    ids.append(emp_to_label[emp_id])
            else:
                faces.append(img_numpy)
                ids.append(emp_to_label[emp_id])

    if not faces:
        raise RuntimeError("Không thu thập được dữ liệu khuôn mặt nào từ dataset. Hãy kiểm tra đường dẫn và ảnh.")

    return faces, ids, label_to_emp

faces, ids, label_to_emp = collect_dataset(dataset_path)
recognizer.train(faces, np.array(ids))
recognizer.save(trainer_file)

# Lưu ánh xạ id -> name để dùng khi nhận diện
with open(users_file, "w", encoding="utf-8") as f:
    json.dump({str(k): v for k, v in label_to_emp.items()}, f, ensure_ascii=False, indent=2)

print("Training completed. Model saved to trainer/trainer.yml and users.json updated.")
