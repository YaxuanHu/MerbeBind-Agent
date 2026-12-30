import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.metrics.pairwise import cosine_similarity
import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

class mgppi_with_uncertain_predict(Dataset):
    def __init__(self, rbd_embedding_dir='data/all_embedding',
                 train_csv_file='data/origin_data/overall_train.csv',
                 rbd_length=256):
        """
        Args:
            rbd_embedding_dir (str): RBD 嵌入文件夹路径
            train_csv_file (str): 训练集 CSV 文件路径，用于筛选出现在训练集中的 ID
            rbd_length (int): 目标输入序列长度
        """
        self.rbd_embedding_dir = rbd_embedding_dir
        self.rbd_length = rbd_length
        self.topk = 3

        # 从 all_embedding 文件夹中获取所有 ID
        all_embedding_files = os.listdir(rbd_embedding_dir)
        all_ids = [f.replace('.npy', '') for f in all_embedding_files if f.endswith('.npy')]

        # 读取训练集 CSV，获取训练集 ID
        df = pd.read_csv(train_csv_file)
        self.train_rbd_ids = df['id'].unique()

        # 去掉训练集中的 ID，剩下的全部做预测
        train_id_set = set(self.train_rbd_ids)
        # self.rbd_ids = np.array([rid for rid in all_ids if rid in train_id_set])
        self.rbd_ids = np.array([rid for rid in all_ids if rid not in train_id_set])

        # 加载与 CSV 文件中出现的 ID 对应的嵌入
        self.rbd_embeddings = self.load_embeddings(self.rbd_ids, rbd_embedding_dir, rbd_length)

        self.train_rbd_embeddings = self.load_embeddings(self.train_rbd_ids, rbd_embedding_dir, rbd_length)

        # 构造基于相似度的 top-k 平均嵌入字典
        # 计算 top-k 平均：使用预测集嵌入去匹配训练集嵌入
        self.rbd_topk_avg_embeddings = self.get_topk_avg_embeddings(self.rbd_embeddings, self.train_rbd_embeddings)

    def __len__(self):
        return len(self.rbd_ids)

    def __getitem__(self, idx):
        rbd_id = self.rbd_ids[idx]
        rbd_id = rbd_id.strip()

        # 加载 RBD 嵌入
        rbd_embedding_data = self.rbd_embeddings.get(rbd_id, {
            'embedding': torch.zeros(self.rbd_length),
            'key_padding_mask': torch.zeros(self.rbd_length)
        })

        rbd_embedding, rbd_key_padding_mask = rbd_embedding_data['embedding'], rbd_embedding_data['key_padding_mask']

        # 获取 RBD 的 top-k 平均池化嵌入
        rbd_topk_embedding = self.rbd_topk_avg_embeddings.get(rbd_id, torch.zeros(self.rbd_length))

        return {
            "rbd_embedding": rbd_embedding,
            "rbd_key_padding_mask": rbd_key_padding_mask,
            "rbd_topk_embedding": rbd_topk_embedding,
            "rbd_id": rbd_id,
        }

    def load_embeddings(self, ids, embedding_dir, target_length):
        """
        加载嵌入文件并将其池化为固定长度
        """
        embeddings = {}

        for embedding_id in ids:
            embedding_file = os.path.join(embedding_dir, f"{embedding_id}.npy")
            if os.path.exists(embedding_file):
                embedding = np.load(embedding_file)
                embedding, key_padding_mask = self.process_embedding(embedding, target_length)
                embeddings[embedding_id] = {
                    'embedding': torch.tensor(embedding, dtype=torch.float32),
                    'key_padding_mask': key_padding_mask
                }

        return embeddings

    def process_embedding(self, embedding, target_length):
        """
        处理原始的embedding，根据目标长度填充或截断，并生成key_padding_mask。
        """
        seq_length = len(embedding)
        embedding_dim = len(embedding[0])

        key_padding_mask = torch.zeros(target_length, dtype=torch.bool)

        if seq_length < target_length:
            padding = np.zeros((target_length - seq_length, embedding_dim))
            embedding = np.vstack([embedding, padding])
            key_padding_mask[seq_length:] = 1
        elif seq_length > target_length:
            embedding = embedding[:target_length]

        return embedding, key_padding_mask

    def get_topk_avg_embeddings(self, pred_embeddings, train_embeddings):
        """
        对每个预测样本，找到训练集中最相似的 top-k 嵌入，计算平均值。
        """
        if not train_embeddings:
            return {}

        pred_ids = list(pred_embeddings.keys())
        train_ids = list(train_embeddings.keys())

        # 池化：对序列维求平均 -> (D,)
        pred_pooled = []
        for emb_data in pred_embeddings.values():
            emb = emb_data['embedding']
            pooled = emb.mean(dim=1).cpu().numpy()
            pred_pooled.append(pooled)
        pred_pooled = np.stack(pred_pooled)

        train_pooled = []
        for emb_data in train_embeddings.values():
            emb = emb_data['embedding']
            pooled = emb.mean(dim=1).cpu().numpy()
            train_pooled.append(pooled)
        train_pooled = np.stack(train_pooled)

        # 计算预测集与训练集之间的相似度矩阵
        sim = cosine_similarity(pred_pooled, train_pooled)

        avg_embeddings = {}
        n_train = train_pooled.shape[0]
        k = min(self.topk, n_train)

        for i, pid in enumerate(pred_ids):
            sims = sim[i].copy()
            if pid in train_ids:
                train_idx = train_ids.index(pid)
                sims[train_idx] = -np.inf

            topk_idx = np.argsort(sims)[-k:][::-1]
            topk_embs = train_pooled[topk_idx]
            avg_emb = np.mean(topk_embs, axis=0)
            avg_embeddings[pid] = torch.tensor(avg_emb, dtype=torch.float32)

        return avg_embeddings
