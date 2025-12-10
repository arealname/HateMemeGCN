import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import cv2
import numpy as np
import os
import pickle
from tqdm import tqdm

# =======================
# 路径和参数
# =======================
data_path = "/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/data/img"
out_file = "boxes_pytorch.pkl"

fasterrcnn_weights_file = "/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/torch_models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"

conf_thresh = 0.4
min_boxes = 10
max_boxes = 20

# =======================
# 读取类别
# =======================
# COCO classes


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
# 初始化模型（完全离线）
# =======================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. 创建模型（不联网，不加载任何预训练）
model = fasterrcnn_resnet50_fpn(weights=None)

# 2. 加载本地权重
state_dict = torch.load(fasterrcnn_weights_file, map_location=device)
model.load_state_dict(state_dict)

model.eval()
model.to(device)

# =======================
# 遍历图像
# =======================
imgs = os.listdir(data_path)
dic = {}

import matplotlib.pyplot as plt
import matplotlib.patches as patches

for idx, img_name in enumerate(tqdm(imgs)):
    im_file = os.path.join(data_path, img_name)
    img_cv2 = cv2.imread(im_file)
    if img_cv2 is None:
        print(f"Warning: failed to read {im_file}")
        continue

    im = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    im_tensor = F.to_tensor(im).to(device)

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

    dic[img_name] = []
    for i in range(len(boxes)):
        bbox = boxes[i].tolist()
        
        if labels[i]>=len(classes) or labels[i]<0:
            cls_name = classes[0]
        else:
            cls_name = classes[labels[i]]
        dic[img_name].append([bbox, cls_name])

    # ======= 可视化第一张图 =======
    if idx == 0:
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(im)
        for bbox, cls_name in dic[img_name]:
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
            rect = patches.Rectangle((x1, y1), width, height, linewidth=2,
                                     edgecolor='r', facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1-5, cls_name, color='yellow', fontsize=12,
                    backgroundcolor='black')
        plt.show()
        plt.savefig("output.png")
        print(f"Visualized {img_name}")
        # 如果只想可视化一张就 break
        break

# =======================
# 保存 pickle
# =======================
with open(out_file, 'wb') as f:
    pickle.dump(dic, f)

print(f"Boxes saved to {out_file}")

