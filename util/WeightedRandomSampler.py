import pandas as pd
import numpy as np
import os
from sklearn.manifold import TSNE
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import resample
from sklearn.model_selection import GroupKFold
import shutil

# ---------- 0. 路径配置 ----------
csv_path = 'data/minimax_processed.csv'
# csv_path = '20250911/data/processdata.csv'

### === 修改开始 ===
# 原来两部分 embedding，现在只有 RBD
rbd_embedding_dir = 'all_embedding'
### === 修改结束 ===

out_dir = 'data/split'

# ---------- 1. 读取数据 ----------
df = pd.read_csv(csv_path)
df['label'] = df['label'].astype(int)
# df['pair_name'] = df['RBD_id'].astype(str) + '-' + df['ACE2_ID'].astype(str)
df['id'] = df['id'].astype(str)

# ---------- 2. 加载 embedding ----------
### === 修改开始 ===
# 删除 ACE2 部分，使用单独 RBD embedding
def load_rbd_embedding(rbd_id):
    rbd_path = os.path.join(rbd_embedding_dir, f'{rbd_id}.npy')
    rbd_emb = np.load(rbd_path).mean(axis=0)
    return rbd_emb

# 使用独立 RBD embedding
df['embedding'] = df.apply(
    lambda row: load_rbd_embedding(row['id']),
    axis=1
)
### === 修改结束 ===


# ---------- 3. 降维至128 + t-SNE至2维 ----------
embeddings = np.stack(df['embedding'].to_numpy())

# SVD 降维
svd = TruncatedSVD(n_components=128, random_state=42)
embedding_128 = svd.fit_transform(embeddings)

# t-SNE
tsne = TSNE(n_components=2, random_state=42)
tsne_result = tsne.fit_transform(embedding_128)

df['x'] = tsne_result[:, 0]
df['y'] = tsne_result[:, 1]

# ---------- 4. 计算密度 ----------
bins = 20
heatmap, xedges, yedges = np.histogram2d(df['x'], df['y'], bins=bins)

def get_density(x, y):
    x_bin = np.digitize(x, xedges) - 1
    y_bin = np.digitize(y, yedges) - 1
    if 0 <= x_bin < bins and 0 <= y_bin < bins:
        return heatmap[x_bin, y_bin]
    else:
        return 1

df['density'] = df.apply(lambda row: get_density(row['x'], row['y']), axis=1)

# ---------- 5. 整体样本（不分 class） ----------
df_all = df.copy()

# =============================================================
#                ⭐ 修改后的核心逻辑 ⭐
# =============================================================

# ---------- 5. 标签均衡（放到前面） ----------
### === 修改开始 ===
pos = df[df['label'] == 1]
neg = df[df['label'] == 0]

n_samples = max(len(pos), len(neg))
pos_resampled = resample(pos, replace=True, n_samples=n_samples, random_state=42)
neg_resampled = resample(neg, replace=True, n_samples=n_samples, random_state=42)

# 得到标签均衡后的数据
df_balanced = pd.concat([pos_resampled, neg_resampled]).reset_index(drop=True)
### === 修改结束 ===


# ---------- 6. 在标签均衡数据集上做密度补齐 ----------
### === 修改开始 ===
max_density = df_balanced['density'].max()

subset = df_balanced.copy()
subset['repeat_factor'] = (max_density / (subset['density'] + 1e-3)).round().astype(int)

df_repeat = subset.loc[subset.index.repeat(subset['repeat_factor'])].reset_index(drop=True)

overall_df = df_repeat.copy()
### === 修改结束 ===

# ---------- 8. 保存整体训练集 ----------
os.makedirs(out_dir, exist_ok=True)

### === 修改开始 ===
# 字段仍保留 ACE2_id，模型可以只使用 RBD 部分
save_cols = ['id', 'aff', 'label']
### === 修改结束 ===

overall_df[save_cols].to_csv(os.path.join(out_dir, 'overall_train.csv'), index=False)

# ---------- 9. 五折划分，按 ACE2 分组 ----------
gkf = GroupKFold(n_splits=5)

### === 修改开始 ===
# 如果你希望继续按 ACE2 划分，逻辑不变
groups = df['id']
# 如果要按 RBD 划分改成下面
# groups = df['RBD_id']
### === 修改结束 ===

# ----- 折内保存（替换你当前的 for loop 部分） -----
for fold, (train_idx, test_idx) in enumerate(gkf.split(df, groups=groups)):
    print(f"Processing Fold {fold}")

    # 1) 取出该 fold 的 test ids（基于原始 df 的划分）
    test_ids = df.iloc[test_idx]['id'].unique()

    # 2) 测试集：使用原始 df（去重）作为测试集（不使用 overall_df 的重复扩增）
    test_df = overall_df[overall_df['id'].isin(test_ids)].copy()
    # test_df = df[df['id'].isin(test_ids)].drop_duplicates(subset=['id']).copy()

    # 3) 训练集：用 overall_df（已做密度补齐与重采样）剔除 test ids
    train_df = overall_df[~overall_df['id'].isin(test_ids)].reset_index(drop=True)

    # 4) 简单检查，确保没有 id 重叠
    train_ids = set(train_df['id'].unique())
    test_ids_set = set(test_df['id'].unique())
    assert train_ids.isdisjoint(test_ids_set), f"Fold {fold}: train/test id overlap!"

    print(f" Fold {fold}: train samples = {len(train_df)}, test samples = {len(test_df)} (unique ids: {len(test_ids_set)})")

    # 5) 保存（确保 save_cols 在 overall_df/test_df 中存在）
    train_df[save_cols].to_csv(os.path.join(out_dir, f'fold_{fold}_train.csv'), index=False)
    test_df[save_cols].to_csv(os.path.join(out_dir, f'fold_{fold}_test.csv'), index=False)
    
print("整合完成 ✅")
