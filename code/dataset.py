import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.metrics.pairwise import cosine_similarity
import torch

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

class dataset(Dataset):
    def __init__(self, csv_file, rbd_embedding_dir='all_embedding', \
                rbd_length=256):
        """
        Args:
            csv_file (str): CSV 文件路径
            rbd_embedding_dir (str): RBD 嵌入文件夹路径
            ace2_embedding_dir (str): ACE2 嵌入文件夹路径
            target_length (int): 目标输入序列长度
        """
        self.data = pd.read_csv(csv_file)
        # self.data = self.data[self.data['label'] != -1]  # 去掉灰区（label == 1）
        self.rbd_embedding_dir = rbd_embedding_dir
        self.rbd_length = rbd_length
        self.topk = 3

        # 从 CSV 文件中提取 RBD 和 ACE2 的 ID
        # 读取CSV文件，假设第一列是行索引

        # 提取 RBD ID（行索引）
        self.rbd_ids = self.data['id']

        # 加载与 CSV 文件中出现的 ID 对应的嵌入
        self.rbd_embeddings = self.load_embeddings(self.rbd_ids, rbd_embedding_dir, rbd_length)

        # 构造基于相似度的 top-k 平均嵌入字典
        self.rbd_topk_avg_embeddings = self.get_topk_avg_embeddings(self.rbd_embeddings)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        rbd_id = row['id']

        # 标签
        label = row['label']
        # category = row['category']
        aff = row['aff']  # 新增亲和力标签

        # 加载 RBD 和 ACE2 嵌入
        rbd_embedding_data = self.rbd_embeddings.get(rbd_id, {'embedding': torch.zeros(self.rbd_length), 'key_padding_mask': torch.zeros(self.rbd_length)})

        rbd_embedding, rbd_key_padding_mask = rbd_embedding_data['embedding'], rbd_embedding_data['key_padding_mask']

        # 获取 RBD 和 ACE2 的平均池化嵌入（也可以选择使用原始嵌入）
        rbd_topk_embedding = self.rbd_topk_avg_embeddings.get(rbd_id, torch.zeros(self.rbd_length))

        return {
            "rbd_embedding": rbd_embedding,
            "rbd_key_padding_mask": rbd_key_padding_mask,
            "rbd_topk_embedding": rbd_topk_embedding,
            "label": torch.tensor(label, dtype=torch.long),  # Classification label
            "affinity": torch.tensor(aff, dtype=torch.float),  # Regression label (affinity)
            "rbd_id": rbd_id,
        }
        
    
    def load_embeddings(self, ids, embedding_dir, target_length):
        """
        加载嵌入文件并将其池化为固定长度
        Args:
            ids (array): 需要加载的嵌入ID列表
            embedding_dir (str): 嵌入文件夹路径
            target_length (int): 目标嵌入长度
        """
        embeddings = {}
        
        for embedding_id in ids:
            embedding_file = os.path.join(embedding_dir, f"{embedding_id}.npy")
            if os.path.exists(embedding_file):
                # 加载嵌入文件
                embedding = np.load(embedding_file)
                
                # 对嵌入进行补齐或截断
                embedding, key_padding_mask = self.process_embedding(embedding, target_length)
                
                # 将ID和嵌入存入字典
                embeddings[embedding_id] = {
                    'embedding': torch.tensor(embedding, dtype=torch.float32),
                    'key_padding_mask': key_padding_mask
                }
        
        return embeddings

    def process_embedding(self, embedding, target_length):
        """
        处理原始的embedding，根据目标长度填充或截断，并生成key_padding_mask。
        
        参数:
            embedding (ndarray): 输入的原始embedding
            target_length (int): 目标长度，用于填充或截断

        返回:
            Tuple[Tensor, Tensor]: 处理后的embedding和key_padding_mask
        """
        seq_length = len(embedding)  # 获取输入的序列长度
        embedding_dim = len(embedding[0])  # 获取embedding的维度
        # embedding_dim = len(embedding[0]) if isinstance(embedding, list) else embedding.shape[0]  # 获取embedding的维度

        # 初始化key_padding_mask，默认为False（表示有效的序列部分）
        key_padding_mask = torch.zeros(target_length, dtype=torch.bool)

        if seq_length < target_length:
            # 如果短于目标长度，填充零
            padding = np.zeros((target_length - seq_length, embedding_dim))
            embedding = np.vstack([embedding, padding])
            # 更新key_padding_mask，标记填充部分
            key_padding_mask[seq_length:] = 1  # 填充部分标记为True
        elif seq_length > target_length:
            # 如果长于目标长度，截断
            embedding = embedding[:target_length]
            # 更新key_padding_mask，截断后的部分会自动是0（有效的部分）

        return embedding, key_padding_mask

    def get_topk_avg_embeddings(self, embeddings):
        """
        对每个嵌入ID，找到与其最相似的top-k嵌入，并计算它们的平均值
        Args:
            embeddings (dict): 嵌入字典
            target_length (int): 目标嵌入长度
        """
        all_ids = list(embeddings.keys())
        avg_embeddings = {}
        
        # 使用池化操作将每个嵌入转换为一个固定维度的向量
        pooled_embeddings = []

        for embedding_data in embeddings.values():
            embedding = embedding_data['embedding']  # 获取嵌入
            
            # 进行池化处理：这里使用平均池化，将每个嵌入序列池化为一个固定长度的向量
            pooled_embedding = torch.mean(embedding, dim=1)
            pooled_embeddings.append(pooled_embedding)
        
        # 将所有池化后的嵌入转换为numpy数组，以计算余弦相似度
        pooled_embeddings = np.stack(pooled_embeddings)

        # 计算嵌入之间的余弦相似度
        similarity_matrix = cosine_similarity(pooled_embeddings)
        
        for i, id1 in enumerate(all_ids):
            # 获取与当前嵌入最相似的top-k嵌入
            similarities = similarity_matrix[i]
            
            # 排除自己，获取top-k最相似的索引
            topk_indices = similarities.argsort()[-(self.topk + 1):-1]
            
            # 计算top-k嵌入的平均值
            topk_embeddings = [pooled_embeddings[idx] for idx in topk_indices]
            avg_embedding = np.mean(topk_embeddings, axis=0)
            
            # 将ID和对应的平均嵌入存入字典
            avg_embeddings[id1] = torch.tensor(avg_embedding, dtype=torch.float32)
        
        return avg_embeddings
