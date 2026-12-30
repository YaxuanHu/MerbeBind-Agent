"""
input_check.py —— 输入检查与标准化

agent 第一步：检查用户提供的 fasta / csv 是否合格，并统一成内部使用的
candidate 列表 [{id, seq}]。同时把 id 标准化（与训练数据一致：非字母数字 -> "_"），
避免后续 embedding 文件名出错。

支持的输入：
  - .fasta / .fa : 标准 FASTA
  - .csv         : 必须含 id, seq 两列（多余列忽略）

返回：(candidates, warnings)
  candidates: list[dict]  ->  {"id": str, "seq": str, "raw_id": str}
  warnings:   list[str]   ->  非致命问题（过短、含非标准氨基酸等）
致命错误直接抛 ValueError。
"""

import os
import re
import pandas as pd

from config import VALID_AA, MIN_SEQ_LEN, MAX_SEQ_LEN


def normalize_id(s: str) -> str:
    """与 util/preprocess.py 完全一致：非字母数字字符统一替换为 '_'。

    注意：刻意不做 strip('_')。已有 embedding 文件名与训练数据 id 保留了尾部下划线
    （如 'XUA31225_..._Bat_coronavirus_'），strip 会导致缓存 miss、与训练 id 不匹配。
    """
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s))


def _clean_seq(seq: str) -> str:
    """去掉空白、连字符，统一大写。"""
    return re.sub(r"[\s\-]", "", str(seq)).upper()


def _read_fasta(path: str):
    records = []
    cur_id, cur_seq = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(cur_seq)))
                cur_id = line[1:].strip().split()[0]
                cur_seq = []
            else:
                cur_seq.append(line.strip())
        if cur_id is not None:
            records.append((cur_id, "".join(cur_seq)))
    return records


def _read_csv(path: str):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "id" not in cols or "seq" not in cols:
        raise ValueError(
            f"CSV 必须包含 'id' 和 'seq' 两列，实际列为：{list(df.columns)}"
        )
    return [(row[cols["id"]], row[cols["seq"]]) for _, row in df.iterrows()]


def load_candidates(input_file: str):
    """读取并校验输入文件，返回 (candidates, warnings)。"""
    if not os.path.exists(input_file):
        raise ValueError(f"输入文件不存在：{input_file}")

    ext = os.path.splitext(input_file)[1].lower()
    if ext in (".fasta", ".fa", ".faa"):
        raw = _read_fasta(input_file)
    elif ext == ".csv":
        raw = _read_csv(input_file)
    else:
        raise ValueError(f"不支持的文件类型：{ext}（仅支持 .fasta/.fa/.csv）")

    if not raw:
        raise ValueError("输入文件为空，未解析到任何序列。")

    candidates, warnings = [], []
    seen_ids = {}
    for raw_id, raw_seq in raw:
        seq = _clean_seq(raw_seq)
        nid = normalize_id(raw_id)

        if not seq:
            warnings.append(f"[跳过] id={raw_id} 序列为空")
            continue

        # id 去重（标准化后可能撞名）
        if nid in seen_ids:
            warnings.append(f"[重复id] '{raw_id}' 标准化后为 '{nid}'，与之前重复，已跳过")
            continue
        seen_ids[nid] = raw_id

        # 非标准氨基酸检查
        bad = set(seq) - VALID_AA
        if bad:
            warnings.append(f"[非标准残基] id={nid} 含字符 {sorted(bad)}，可能影响 embedding")

        # 长度检查
        if len(seq) < MIN_SEQ_LEN:
            warnings.append(f"[过短] id={nid} 长度 {len(seq)} < {MIN_SEQ_LEN}")
        if len(seq) > MAX_SEQ_LEN:
            warnings.append(f"[过长] id={nid} 长度 {len(seq)} > {MAX_SEQ_LEN}，将被截断")

        candidates.append({"id": nid, "seq": seq, "raw_id": str(raw_id)})

    if not candidates:
        raise ValueError("所有序列都被跳过，没有可预测的候选。请检查输入。")

    return candidates, warnings
