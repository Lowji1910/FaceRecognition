import cv2
import os
import json
import signal
import sys
from PIL import Image as PILImage, ImageDraw, ImageFont
import numpy as np
import argparse
import time
from datetime import datetime
from typing import Optional
from db import record_attendance, get_employee, init_db, get_setting
from utils import ensure_dirs

parser = argparse.ArgumentParser(description="Face recognition attendance one-shot")
parser.add_argument("--mode", choices=["CHECKIN", "CHECKOUT", "AUTO"], default="AUTO", help="Recognition mode")
parser.add_argument("--duration", type=int, default=4, help="Duration to keep camera open (seconds)")
parser.add_argument("--camera", type=int, default=None, help="Override camera index (optional)")
args = parser.parse_args()

# Bảo đảm stdout/stderr dùng UTF-8 để tránh lỗi cp1252 khi in tên có dấu (Windows)
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

base_dir = os.path.dirname(os.path.abspath(__file__))
# Dùng haarcascade đi kèm OpenCV để chắc chắn tồn tại
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)
# Thêm cascade cho mặt nghiêng (profile) để nhận diện khi không nhìn thẳng
profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
profile_cascade = cv2.CascadeClassifier(profile_path)
trainer_path = os.path.join(base_dir, "trainer", "trainer.yml")
users_file = os.path.join(base_dir, "users.json")

ensure_dirs()
init_db()

recognizer = cv2.face.LBPHFaceRecognizer_create()
# Kiểm tra model đã được huấn luyện chưa
if not os.path.isfile(trainer_path) or os.path.getsize(trainer_path) == 0:
    raise FileNotFoundError(
        "Chưa có model nhận diện hợp lệ. Hãy chạy 'train_model.py' để huấn luyện trước."
    )
recognizer.read(trainer_path)

if not os.path.isfile(users_file) or os.path.getsize(users_file) == 0:
    raise FileNotFoundError(
        "Không tìm thấy 'users.json' hoặc file rỗng. Hãy chạy 'train_model.py' để tạo."
    )
with open(users_file, "r", encoding="utf-8") as f:
    label_to_empid = json.load(f)  # {label(str): employee_id(str)}

# Log trong phiên để giảm spam overlay, nhưng chấm công vẫn ghi qua DB mỗi lần hợp lệ
seen_labels = set()
consecutive_hits = {}
# Ngưỡng LBPH: conf càng nhỏ càng tốt. Cho phép cấu hình qua settings (mặc định 55 chặt hơn)
try:
    thr_cfg = get_setting("lbph_threshold", "55")
    LBPH_THRESHOLD = int(thr_cfg) if thr_cfg is not None else 55
except Exception:
    LBPH_THRESHOLD = 55
# Số khung liên tiếp phải đúng ID trước khi chấp nhận
try:
    min_hits_cfg = get_setting("min_consecutive_hits", "4")
    MIN_CONSECUTIVE_HITS = int(min_hits_cfg) if min_hits_cfg is not None else 4
except Exception:
    MIN_CONSECUTIVE_HITS = 4

if args.camera is not None:
    cam_index = int(args.camera)
else:
    camera_idx_str: Optional[str] = get_setting("camera_index", "0")
    try:
        cam_index = int(camera_idx_str) if camera_idx_str is not None else 0
    except ValueError:
        cam_index = 0
cap = cv2.VideoCapture(cam_index)
if not cap.isOpened():
    raise RuntimeError(f"Không mở được camera {cam_index}. Hãy kiểm tra thiết bị hoặc quyền truy cập camera.")

# Cho phép dừng an toàn bằng tín hiệu
running = True

def _handle_signal(signum, frame):
    # Đặt cờ để thoát vòng lặp và dọn dẹp
    global running
    running = False

try:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
except Exception:
    pass

cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)

# ===== Unicode text rendering using Pillow so Vietnamese displays correctly =====
def _get_font(size: int = 22) -> ImageFont.FreeTypeFont:
    # Try common Windows fonts that support Vietnamese
    candidates = [
        "segoeui.ttf",      # Segoe UI
        "tahoma.ttf",       # Tahoma
        "arial.ttf",        # Arial
        "arialuni.ttf",     # Arial Unicode (if installed)
        "NotoSans-Regular.ttf",
        "DejaVuSans.ttf",
    ]
    font_dirs = []
    win_dir = os.environ.get("WINDIR", r"C:\\Windows")
    font_dirs.append(os.path.join(win_dir, "Fonts"))
    font_dirs.append(base_dir)  # fallback
    for d in font_dirs:
        for fn in candidates:
            fp = os.path.join(d, fn)
            if os.path.isfile(fp):
                try:
                    return ImageFont.truetype(fp, size)
                except Exception:
                    continue
    return ImageFont.load_default()

def draw_text_unicode(img_bgr, text: str, xy, color=(255,255,255), size: int = 22):
    # Convert BGR (cv2) to RGB (PIL)
    pil_img = PILImage.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _get_font(size)
    # Convert BGR color to RGB for PIL fill
    fill = (int(color[2]), int(color[1]), int(color[0]))
    draw.text(xy, text, font=font, fill=fill)
    # Back to BGR
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# Warm-up: đọc vài khung đầu để tránh nháy cửa sổ/khung đen
for _ in range(5):
    cap.read()

start_time = time.time()
recognized_once = False
event_mode = args.mode if args.mode != "AUTO" else None  # "CHECKIN" | "CHECKOUT" | None
while running:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Cảnh báo: Không đọc được khung hình từ camera.")
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Cải thiện ánh sáng để ổn định hơn
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
    except Exception:
        pass
    faces_all = []
    # 1) Thử frontal
    faces_f = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
    faces_all.extend([(x, y, w, h) for (x, y, w, h) in faces_f])
    # 2) Thử profile trái/phải
    faces_p_left = profile_cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(80, 80))
    faces_all.extend([(x, y, w, h) for (x, y, w, h) in faces_p_left])
    # Phát hiện profile phải bằng cách lật ảnh
    flipped = cv2.flip(gray, 1)
    faces_p_right = profile_cascade.detectMultiScale(flipped, scaleFactor=1.12, minNeighbors=4, minSize=(80, 80))
    h_img, w_img = gray.shape[:2]
    for (x, y, w, h) in faces_p_right:
        x_orig = w_img - x - w
        faces_all.append((x_orig, y, w, h))

    for (x,y,w,h) in faces_all:
        id_pred, conf = recognizer.predict(gray[y:y+h, x:x+w])
        if conf < LBPH_THRESHOLD:
            # Tăng bộ đếm cho ID dự đoán
            consecutive_hits[id_pred] = consecutive_hits.get(id_pred, 0) + 1
            emp_id = label_to_empid.get(str(id_pred))
            display_name = emp_id
            emp = get_employee(emp_id) if emp_id else None
            if emp is not None:
                display_name = emp["name"]
            label = f"{display_name} ({conf:.0f}) {consecutive_hits[id_pred]}/{MIN_CONSECUTIVE_HITS}"
            # Chỉ chấp nhận khi đạt đủ số khung liên tiếp
            if emp_id and not recognized_once and consecutive_hits[id_pred] >= MIN_CONSECUTIVE_HITS:
                # Reset các ID khác để tránh giữ bộ đếm cũ
                consecutive_hits.clear()
                consecutive_hits[id_pred] = MIN_CONSECUTIVE_HITS
                # Ghi theo chế độ
                if event_mode == "CHECKIN":
                    from db import record_check_in
                    d, cin, cout = record_check_in(emp_id)
                    print(f"ATTENDANCE {emp_id} {display_name} {d} IN={cin or ''} OUT={cout or ''} EVENT=CHECKIN")
                elif event_mode == "CHECKOUT":
                    from db import record_check_out
                    d, cin, cout = record_check_out(emp_id)
                    print(f"ATTENDANCE {emp_id} {display_name} {d} IN={cin or ''} OUT={cout or ''} EVENT=CHECKOUT")
                else:
                    # Fallback tự động
                    from db import record_attendance as ra
                    d, cin, cout = ra(emp_id)
                    evt = "CHECKIN" if cin and not cout else ("CHECKOUT" if cout else "REC")
                    print(f"ATTENDANCE {emp_id} {display_name} {d} IN={cin or ''} OUT={cout or ''} EVENT={evt}")
                recognized_once = True
            seen_labels.add(id_pred)
        else:
            label = f"Unknown ({conf:.0f})"
            # Giảm dần hoặc reset bộ đếm nếu dự đoán kém tự tin
            consecutive_hits.clear()

        frame = draw_text_unicode(frame, label, (x+5, max(20, y-10)), color=(0,255,0), size=22)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

    # Draw countdown overlay and show
    remaining = max(0, int(round(args.duration - (time.time() - start_time)))) if 'args' in globals() else 0
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (220, 60), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
    msg = f"{event_mode or 'AUTO'} {remaining}s"
    frame = draw_text_unicode(frame, msg, (20, 45-20), color=(255,255,255), size=22)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) == 27:  # ESC
        running = False

    # Stop sau khi hết thời lượng; nếu đã nhận một lần thì chỉ ghi 1 lần nhưng vẫn giữ cửa sổ tới hết thời lượng
    if 'args' in globals():
        if time.time() - start_time >= args.duration:
            running = False

# Dọn dẹp tài nguyên
try:
    cap.release()
except Exception:
    pass
try:
    cv2.destroyAllWindows()
except Exception:
    pass

