"""
predict_runner.py —— 调用已有模型做推理

复用 code/ 里已有的：
  - predict_dataset.mgppi_with_uncertain_predict  （数据集 + topk 近邻构造）
  - TransformerClassifier / mgppiconv_rbd_only      （模型本体，不改）

agent 只做两件事：
  1) 把数据集的候选集合限制为“用户本次提交的 id”（已有类默认预测所有非训练 id，
     这里在构造后做一次子集筛选，逻辑与已有完全一致，不改模型）。
  2) 顺序前向，收集 predict_label / bind_prob / aff，并额外计算每个候选与训练集的
     最大余弦相似度，作为 OOD 提示依据。

输出：pandas.DataFrame，列 = [id, predict_label, bind_prob, aff, max_train_similarity]
"""

import os
import sys

import numpy as np
import pandas as pd

import config

# 让 Python 能 import 到已有 code/ 目录里的模块
sys.path.insert(0, config.CODE_DIR)


def _pool(emb_tensor, mask):
    """对未 padding 的残基取均值，得到 [1280] 的序列级特征（OOD 用）。"""
    valid = ~mask  # mask: True 表示 padding
    v = emb_tensor[valid]
    if v.shape[0] == 0:
        return emb_tensor.mean(dim=0).cpu().numpy()
    return v.mean(dim=0).cpu().numpy()


def _max_train_similarity(dataset, candidate_ids):
    """每个候选 vs 全部训练参考集的最大余弦相似度。"""
    from sklearn.metrics.pairwise import cosine_similarity

    train_pooled = [
        _pool(d["embedding"], d["key_padding_mask"])
        for d in dataset.train_rbd_embeddings.values()
    ]
    if not train_pooled:
        return {cid: float("nan") for cid in candidate_ids}
    train_pooled = np.stack(train_pooled)

    sims = {}
    for cid in candidate_ids:
        d = dataset.rbd_embeddings.get(cid)
        if d is None:
            sims[cid] = float("nan")
            continue
        p = _pool(d["embedding"], d["key_padding_mask"]).reshape(1, -1)
        sims[cid] = float(cosine_similarity(p, train_pooled).max())
    return sims


def run_prediction(candidate_ids, checkpoint_path=None,
                   embedding_dir=None, train_csv=None):
    """
    Args:
        candidate_ids: list[str]  本次要预测的 id（embedding 必须已生成）
        checkpoint_path: ckpt 路径，默认 config.DEFAULT_CHECKPOINT
        embedding_dir:   embedding 目录，默认 config.EMBEDDING_DIR
        train_csv:       训练参考集，默认 config.TRAIN_CSV

    Returns:
        (DataFrame, info_dict)
    """
    import torch
    from torch.utils.data import DataLoader
    from predict_dataset import mgppi_with_uncertain_predict
    from TransformerClassifier import TransformerClassifier

    checkpoint_path = checkpoint_path or config.DEFAULT_CHECKPOINT
    embedding_dir = embedding_dir or config.EMBEDDING_DIR
    train_csv = train_csv or config.TRAIN_CSV

    candidate_set = set(candidate_ids)

    # 1) 构造数据集（复用已有类：默认预测所有非训练 id）
    dataset = mgppi_with_uncertain_predict(
        rbd_embedding_dir=embedding_dir,
        train_csv_file=train_csv,
        rbd_length=config.RBD_LENGTH,
    )

    # 2) 把候选限制为本次提交的 id
    in_train = [cid for cid in candidate_ids if cid in set(dataset.train_rbd_ids)]
    available = [rid for rid in dataset.rbd_ids if rid in candidate_set]
    missing = [cid for cid in candidate_ids
               if cid not in set(dataset.rbd_ids) and cid not in set(dataset.train_rbd_ids)]
    dataset.rbd_ids = np.array(available)

    info = {
        "checkpoint": os.path.basename(checkpoint_path),
        "n_requested": len(candidate_ids),
        "n_predicted": len(available),
        "skipped_in_train": in_train,     # 落在训练集里，已有类不预测
        "missing_embedding": missing,     # 没找到 embedding
    }

    if len(available) == 0:
        return pd.DataFrame(
            columns=["id", "predict_label", "bind_prob", "aff", "max_train_similarity"]
        ), info

    # 3) OOD 相似度
    sims = _max_train_similarity(dataset, available)

    # 4) 加载模型并前向
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerClassifier(model_name="rbd_only")
    state = torch.load(checkpoint_path, map_location="cpu")["state_dict"]
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE)
    rows = []
    with torch.no_grad():
        for batch in loader:
            rbd_id = batch["rbd_id"]
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            outputs = model(batch)
            # 与 code/rbd_only_predict.py 完全一致：序列维 nanmean 聚合
            logits = torch.nanmean(outputs["prediction"], dim=0)
            # squeeze(-1) 而非 squeeze()：单候选(batch=1)时避免塌成 0 维标量无法迭代
            affs = torch.nanmean(outputs["regression"], dim=0).squeeze(-1)
            for rbd, logit, aff in zip(rbd_id, logits, affs):
                probs = torch.softmax(logit, dim=-1).cpu()
                label = int(torch.argmax(probs).item())
                aff_value = min(max(float(aff.item()), 0.0), 1.0)  # 后纠正到 0~1
                rows.append({
                    "id": rbd,
                    "predict_label": label,
                    "bind_prob": float(probs[label].item()),
                    "aff": aff_value,
                    "max_train_similarity": sims.get(rbd, float("nan")),
                })

    return pd.DataFrame(rows), info
