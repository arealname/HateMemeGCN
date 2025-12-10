import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import cv2
import numpy as np
import os
import pickle
from tqdm import tqdm
from PIL import Image

# =======================
# 路径和参数
# =======================
data_path = "/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/data/img"
out_file = "boxes_pytorch.pkl"
boxes_dir = "./boxes"  # 存放裁剪 box 的目录
os.makedirs(boxes_dir, exist_ok=True)

fasterrcnn_weights_file = "/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/torch_models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"

conf_thresh = 0.4
min_boxes = 10
max_boxes = 20

# COCO 类别
classes = ["unlabeled", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "street sign", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "hat", "backpack", "umbrella", "shoe",
    "eye glasses", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports_ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "plate", "wine glass", "cup", "fork", "knife",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot_dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "mirror", "dining table", "window", "desk",
    "toilet", "door", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "blender", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush", "hair brush"]

# =======================
# 初始化模型
# =======================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = fasterrcnn_resnet50_fpn(weights=None)
state_dict = torch.load(fasterrcnn_weights_file, map_location=device)
model.load_state_dict(state_dict)
model.eval()
model.to(device)

# =======================
# 遍历图像
# =======================
imgs = os.listdir(data_path)
dic = {}

for idx, img_name in enumerate(tqdm(imgs)):
    im_file = os.path.join(data_path, img_name)
    img_cv2 = cv2.imread(im_file)
    if img_cv2 is None:
        print(f"Warning: failed to read {im_file}")
        continue

    # 转 RGB
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    im_tensor = F.to_tensor(img_rgb).to(device)

    with torch.no_grad():
        outputs = model([im_tensor])[0]

    boxes = outputs['boxes'].cpu().numpy()
    scores = outputs['scores'].cpu().numpy()
    labels = outputs['labels'].cpu().numpy()

    # 筛选 boxes
    keep_idx = np.where(scores >= conf_thresh)[0]
    if len(keep_idx) < min_boxes:
        keep_idx = np.argsort(scores)[::-1][:min_boxes]
    elif len(keep_idx) > max_boxes:
        keep_idx = np.argsort(scores)[::-1][:max_boxes]

    boxes = boxes[keep_idx]
    labels = labels[keep_idx]
    scores = scores[keep_idx]

    # 准备保存每张图像的 box 信息
    dic[img_name] = []

    # 创建裁剪 box 文件夹
    img_box_dir = os.path.join(boxes_dir, os.path.splitext(img_name)[0])
    os.makedirs(img_box_dir, exist_ok=True)

    for i, (bbox, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = bbox.astype(int)

        # 保存裁剪图片
        crop = img_pil.crop((x1, y1, x2, y2))
        crop_path = os.path.join(img_box_dir, f"box_{i}.jpg")
        crop.save(crop_path)

        # 获取类别
        cls_name = classes[label] if 0 <= label < len(classes) else classes[0]

        dic[img_name].append({
            "bbox": [x1, y1, x2, y2],
            "class": cls_name,
            "crop_path": crop_path
        })

# =======================
# 保存 pickle
# =======================
with open(out_file, 'wb') as f:
    pickle.dump(dic, f)

print(f"Boxes and crops saved to {out_file} and {boxes_dir}")
