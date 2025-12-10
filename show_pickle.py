import pickle

with open('/nfsshare/home/chengwenjie/pro/2025/Biye/GNN/SGCN/vit_features.B32.finetuned.pkl', 'rb') as f:
    data = pickle.load(f)

print(data)

