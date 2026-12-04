import numpy as np
from PIL import Image
import cv2

def open_pic(path):
    img = Image.open(path)
    img = img.convert("RGB")
    return np.array(img)

def preprocessing(a):
    # Chuyển từ RGB sang BGR để xử lý bằng OpenCV
    img = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    h_img, w_img = img.shape[:2]

    # 1. Làm mượt nhẹ để giảm nhiễu hạt khi chụp bằng camera điện thoại
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. Chuyển sang không gian màu HSV và mở rộng dải màu (bao gồm xanh lá, vàng, nâu bệnh lý)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lower = np.array([10, 30, 25])
    upper = np.array([90, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    # 3. Lấp đầy các lỗ hổng bên trong chiếc lá (do đốm bệnh sẫm màu tạo ra)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None

    # 4. Chọn chiếc lá ưu tiên nằm gần trung tâm khung hình và có diện tích đủ lớn
    center_x, center_y = w_img / 2.0, h_img / 2.0
    best_contour = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Bỏ qua các đốm nhiễu nhỏ hơn 1% diện tích ảnh
        if area < (w_img * h_img * 0.01):
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w / 2.0, y + h / 2.0
        dist = np.hypot(cx - center_x, cy - center_y)
        
        # Điểm ưu tiên: diện tích lớn và gần tâm ảnh
        score = area / (1.0 + dist * 0.5)
        if score > best_score:
            best_score = score
            best_contour = cnt

    if best_contour is None:
        best_contour = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(best_contour)

    # 5. Mở rộng khung cắt thêm 8% lề xung quanh để không làm mất viền lá
    pad_w = int(w * 0.08)
    pad_h = int(h * 0.08)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(w_img, x + w + pad_w)
    y2 = min(h_img, y + h + pad_h)

    cropped = img[y1:y2, x1:x2]

    # 6. Cân bằng ánh sáng cục bộ (CLAHE) để làm rõ chi tiết đốm bệnh khi chụp thiếu sáng
    lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
    l, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # 7. Chuẩn hóa kích thước 224x224 và đưa về dải [0, 1] đúng chuẩn mô hình của học sinh
    img_final = cv2.resize(enhanced, (224, 224))
    img_final = cv2.cvtColor(img_final, cv2.COLOR_BGR2RGB)
    arr_train = img_final.astype(np.float32) / 255.0
    return arr_train
