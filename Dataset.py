import os
import json
from PIL import Image

# ==== Change these paths accordingly ====
coco_json_path = r'Ganoderma Detection Dataset for Oil Palm Crop Disease Classification\valid\_annotations.coco.json'
images_dir = r'Ganoderma Detection Dataset for Oil Palm Crop Disease Classification\valid'
output_label_dir = r'Ganoderma Detection Dataset for Oil Palm Crop Disease Classification\valid_output_labels'

# =======================================
os.makedirs(output_label_dir, exist_ok=True)

with open(coco_json_path) as f:
    coco_data = json.load(f)

# Get categories and map their id to index
categories = coco_data['categories']
category_map = {cat['id']: idx for idx, cat in enumerate(categories)}

# Create a dictionary for image info
image_info = {img['id']: img for img in coco_data['images']}

# Group annotations by image
annotations_by_image = {}
for ann in coco_data['annotations']:
    image_id = ann['image_id']
    if image_id not in annotations_by_image:
        annotations_by_image[image_id] = []
    annotations_by_image[image_id].append(ann)

# Process each image
for image_id, anns in annotations_by_image.items():
    img_data = image_info[image_id]
    img_path = os.path.join(images_dir, img_data['file_name'])

    try:
        img = Image.open(img_path)
    except:
        print(f"Warning: Cannot open {img_path}")
        continue

    w, h = img.size
    label_file_path = os.path.join(output_label_dir, os.path.splitext(img_data['file_name'])[0] + '.txt')
    with open(label_file_path, 'w') as f:
        for ann in anns:
            cat_id = ann['category_id']
            class_id = category_map[cat_id]
            bbox = ann['bbox']  # format: [x, y, width, height]

            x_center = (bbox[0] + bbox[2] / 2) / w
            y_center = (bbox[1] + bbox[3] / 2) / h
            width = bbox[2] / w
            height = bbox[3] / h

            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
