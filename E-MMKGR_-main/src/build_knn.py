import numpy as np
import torch
import os

k = 10
data_dir = 'data/clothing/'

for feat_name in ['image_feat.npy', 'text_feat.npy']:
    print(f"正在处理 {feat_name} ...")
    feat_path = os.path.join(data_dir, feat_name)
    
    if not os.path.exists(feat_path):
        print(f"找不到 {feat_path}，跳过。")
        continue

    # 加载特征
    features = np.load(feat_path)
    features_tensor = torch.tensor(features, dtype=torch.float32)

    # L2 归一化（为了计算余弦相似度）
    features_norm = torch.nn.functional.normalize(features_tensor, p=2, dim=1)

    # 矩阵乘法计算所有商品两两之间的相似度
    sim_matrix = torch.matmul(features_norm, features_norm.T)

    # 提取最相似的 Top-K (10) 个索引
    _, topk_indices = torch.topk(sim_matrix, k=k, dim=1)

    # 保存为模型指定的文件名格式
    save_name = f"indices_{feat_name.split('.')[0]}_{k}.pt"
    save_path = os.path.join(data_dir, save_name)
    torch.save(topk_indices, save_path)
    
    print(f"成功保存 KNN 索引文件: {save_path}")
