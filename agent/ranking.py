"""
ranking.py —— 透明的候选解释 / 排序规则

实现 research_proposal §4.4 的“透明规则”，把模型原始输出
(predict_label / bind_prob / aff) 翻译成研究者能直接用的优先级标签。

规则（全部可在 config.py 调阈值）：
  - high      : 预测可结合(label=1) 且 亲和力高(aff>=AFF_HIGH)
  - backup    : 预测可结合(label=1) 且 亲和力中(AFF_MEDIUM<=aff<AFF_HIGH)
  - uncertain : 分类概率不足(bind_prob<PROB_UNCERTAIN) 或 亲和力贴近阈值(±AFF_BAND)
  - low       : 预测不结合(label=0) 且 亲和力低(aff<AFF_MEDIUM)
  - 任意情况若 max_train_similarity<OOD_SIMILARITY，追加 caution 标记（与训练分布差异大）

排序：priority 等级优先，其次 aff 从高到低。
"""

import math
import pandas as pd

import config

# 优先级排序权重（数字小 = 更靠前）
_PRIORITY_ORDER = {"high": 0, "backup": 1, "uncertain": 2, "low": 3}

_PRIORITY_CN = {
    "high": "高优先级",
    "backup": "备选",
    "uncertain": "不确定",
    "low": "低优先级",
}


def _classify_row(row) -> dict:
    label = int(row["predict_label"])
    prob = float(row["bind_prob"])
    aff = float(row["aff"])
    sim = row.get("max_train_similarity", float("nan"))

    reasons = []

    # 是否贴近亲和力判定阈值（AFF_HIGH 视为结合强弱的主分界）
    near_threshold = abs(aff - config.AFF_HIGH) <= config.AFF_BAND

    if label == 1 and aff >= config.AFF_HIGH:
        priority = "high"
        reasons.append(f"预测可结合且亲和力高(aff={aff:.3f}≥{config.AFF_HIGH})")
    elif label == 1 and aff >= config.AFF_MEDIUM:
        priority = "backup"
        reasons.append(f"预测可结合但亲和力中等(aff={aff:.3f})")
    elif label == 0 and aff < config.AFF_MEDIUM:
        priority = "low"
        reasons.append(f"预测不结合且亲和力低(aff={aff:.3f})")
    else:
        # label=1 但 aff 很低，或 label=0 但 aff 偏高 —— 信号矛盾
        priority = "uncertain"
        reasons.append(f"分类与亲和力信号不一致(label={label}, aff={aff:.3f})")

    # 不确定性覆盖：分类不自信 或 贴阈值
    if prob < config.PROB_UNCERTAIN:
        priority = "uncertain"
        reasons.append(f"分类置信度低(bind_prob={prob:.3f}<{config.PROB_UNCERTAIN})")
    if near_threshold and priority != "high":
        priority = "uncertain"
        reasons.append(f"亲和力贴近阈值({config.AFF_HIGH}±{config.AFF_BAND})")

    # OOD 提示（不改 priority，只追加 caution）
    ood = (not math.isnan(sim)) and sim < config.OOD_SIMILARITY
    if ood:
        reasons.append(
            f"与训练集差异较大(max_sim={sim:.3f}<{config.OOD_SIMILARITY})，结果需谨慎"
        )

    return {
        "priority": priority,
        "priority_cn": _PRIORITY_CN[priority],
        "ood_caution": bool(ood),
        "reason": "；".join(reasons),
    }


def rank(df: pd.DataFrame) -> pd.DataFrame:
    """输入预测 DataFrame，返回追加了 priority/reason 并已排序的 DataFrame。"""
    if df.empty:
        return df.assign(priority=[], priority_cn=[], ood_caution=[],
                         reason=[], rank=[])

    extra = df.apply(_classify_row, axis=1, result_type="expand")
    out = pd.concat([df.reset_index(drop=True), extra], axis=1)

    out["_p"] = out["priority"].map(_PRIORITY_ORDER)
    out = out.sort_values(["_p", "aff"], ascending=[True, False]).drop(columns="_p")
    out = out.reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def summarize(df: pd.DataFrame) -> dict:
    """统计各优先级数量，供报告 / LLM 使用。"""
    if df.empty:
        return {"total": 0}
    counts = df["priority"].value_counts().to_dict()
    return {
        "total": int(len(df)),
        "high": int(counts.get("high", 0)),
        "backup": int(counts.get("backup", 0)),
        "uncertain": int(counts.get("uncertain", 0)),
        "low": int(counts.get("low", 0)),
        "ood_caution": int(df["ood_caution"].sum()),
    }
