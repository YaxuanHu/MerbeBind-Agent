"""
embedding_runner.py —— 生成 ESM2 embedding

复用 util/generate_embedding.py 的同一套 ESM2 权重和取特征方式
（取最后一层 hidden_states，去掉 [CLS]/[EOS]，得到 [L, 1280] 的逐残基特征），
但改为单卡顺序推理，对“少量候选 + 被 agent 调用”的场景更稳健，
并且对已存在的 .npy 自动跳过（缓存复用）。

embedding 默认写入 config.EMBEDDING_DIR（all_embedding），
这样既能被预测流程读到，也能作为后续调用的缓存。
"""

import os
import numpy as np

import config

_MODEL = None
_TOKENIZER = None


def _lazy_load():
    """首次调用时才加载 ESM2，避免纯预测（embedding 已存在）时白白占显存。"""
    global _MODEL, _TOKENIZER
    if _MODEL is not None:
        return
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM

    _TOKENIZER = AutoTokenizer.from_pretrained(config.ESM2_WEIGHTS)
    _MODEL = AutoModelForMaskedLM.from_pretrained(
        config.ESM2_WEIGHTS, output_hidden_states=True
    )
    _MODEL.eval()
    if torch.cuda.is_available():
        _MODEL = _MODEL.cuda()


def ensure_embeddings(candidates, embedding_dir=None):
    """
    确保每个候选都有 embedding。

    Args:
        candidates: list[{"id","seq",...}]
        embedding_dir: 输出目录，默认 config.EMBEDDING_DIR

    Returns:
        dict: {"generated": [ids], "cached": [ids]}
    """
    import torch

    embedding_dir = embedding_dir or config.EMBEDDING_DIR
    os.makedirs(embedding_dir, exist_ok=True)

    todo = []
    cached = []
    for c in candidates:
        out_path = os.path.join(embedding_dir, f"{c['id']}.npy")
        if os.path.exists(out_path):
            cached.append(c["id"])
        else:
            todo.append(c)

    if todo:
        _lazy_load()
        for c in todo:
            seq = c["seq"][: config.MAX_SEQ_LEN]
            enc = _TOKENIZER(seq, truncation=True, return_tensors="pt")
            input_ids = enc["input_ids"]
            if torch.cuda.is_available():
                input_ids = input_ids.cuda()
            with torch.no_grad():
                out = _MODEL(input_ids)
            # 最后一层 hidden state，去掉首尾特殊 token，得到 [L, 1280]
            emb = out["hidden_states"][-1][0][1:-1].cpu().numpy()
            np.save(os.path.join(embedding_dir, f"{c['id']}.npy"), emb)

    return {"generated": [c["id"] for c in todo], "cached": cached}
