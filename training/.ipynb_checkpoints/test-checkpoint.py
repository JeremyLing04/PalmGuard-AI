import cv2
import os

# ==== CHANGE THESE PATHS ====
image_dir = r"D:\AI for impact\Ganoderma Detection Dataset for Oil Palm Crop Disease Classification\test"       # or images/val/
label_dir = r"D:\AI for impact\Ganoderma Detection Dataset for Oil Palm Crop Disease Classification\test_output_labels"       # or labels/val/
class_names = ['Ganoderma', 'Ganoderma']      # Your class names
# =============================

def draw_boxes(image_path, label_path):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    if not os.path.exists(label_path):
        print(f"No label for {image_path}")
        return

    with open(label_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        cls, x_center, y_center, box_w, box_h = map(float, line.strip().split())
        # Convert YOLO format to pixel coordinates
        x1 = int((x_center - box_w / 2) * w)
        y1 = int((y_center - box_h / 2) * h)
        x2 = int((x_center + box_w / 2) * w)
        y2 = int((y_center + box_h / 2) * h)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, class_names[int(cls)], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Image with Bounding Boxes", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# === Loop through some files to preview ===
for filename in os.listdir(image_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        image_path = os.path.join(image_dir, filename)
        label_path = os.path.join(label_dir, filename.replace('.jpg', '.txt').replace('.png', '.txt'))
        draw_boxes(image_path, label_path)
