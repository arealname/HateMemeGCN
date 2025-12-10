import json
from PIL import Image
import torch
from torchvision import transforms
from pytorch_pretrained_vit import ViT

import os
path = "/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/boxes"

imgs = os.listdir(path)

weights_path = '/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/torch_models/B_32.pth'
#model = ViT('B_32_imagenet1k', pretrained=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = ViT('B_32', pretrained=False)

# 加载离线权重
state = torch.load(weights_path, map_location=device)
model.load_state_dict(state)

model.eval()
model.to(device)

print(model.image_size)
tfms = transforms.Compose([transforms.Resize(model.image_size), transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),])
#tfms = transforms.Compose([transforms.Resize(model.image_size), transforms.ToTensor(), transforms.Normalize(0.5, 0.5)])

# labels_map = [labels_map[str(i)] for i in range(1000)]

import pickle
from tqdm import tqdm
model.eval()
with torch.no_grad():
    dic = {}
    for idx in tqdm(range(len(imgs))):
        name = imgs[idx]
        dic[name] = dict()
        path_ = path + "/" + name + "/"
        boxes = os.listdir(path_)
        for box in boxes:
            img = Image.open(path_+box)
            img = tfms(img).unsqueeze(0).to(device)
            outputs = model(img).squeeze(0)
            dic[name][box[:-4]] = outputs.cpu()
            
        '''
        img = Image.open("../data/dataset_image/"+img)
        img = tfms(img).unsqueeze(0)
        outputs = model(img).squeeze(0)
        dic[imgs[idx]] = outputs
        '''
    with open("vit_features.B32.finetuned.pkl",'wb') as fout:
        pickle.dump(dic,fout)