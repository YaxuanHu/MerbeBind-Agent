"""
config.py —— 调配式 agent 的全局配置

集中管理所有路径、checkpoint 选择和解释规则的阈值。
本 agent 不重写已有模型，只是把项目下已有的模型 / 数据集 / 脚本
包装成一个可稳定调用的流程，所以这里的路径都指向项目内相对目录。

如需切换模型或迁移到别的 PPI 体系，原则上只改这个文件即可。
"""

import os

# ---------------------------------------------------------------------------
# 基础路径
# ---------------------------------------------------------------------------
# agent/ 目录位于项目根目录内部，PROJECT_ROOT 即项目根目录
AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(AGENT_DIR)

# 已有代码目录（复用其中的 model / dataset 类）
CODE_DIR = os.path.join(PROJECT_ROOT, "code")

# ESM2 embedding 集中存放目录（既是训练参考集，也是缓存）
EMBEDDING_DIR = os.path.join(PROJECT_ROOT, "all_embedding")

# 训练参考集 CSV：提供 topk 近邻参考 + OOD 相似度参考
TRAIN_CSV = os.path.join(PROJECT_ROOT, "data", "split", "overall_train.csv")

# 默认 checkpoint（可通过环境变量 MERBECO_CHECKPOINT 或 --checkpoint 覆盖）
DEFAULT_CHECKPOINT = os.environ.get(
    "MERBECO_CHECKPOINT",
    os.path.join(PROJECT_ROOT, "weight", "best_aff.ckpt"),
)

# ESM2 预训练权重（默认从 HuggingFace 加载，也可通过环境变量 ESM2_WEIGHTS 指定本地目录）
ESM2_WEIGHTS = os.environ.get("ESM2_WEIGHTS", "facebook/esm2_t33_650M_UR50D")

# agent 默认输出目录
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "eval_results", "agent_runs")

# ---------------------------------------------------------------------------
# 模型 / 数据集超参（与已有训练保持一致，勿随意改）
# ---------------------------------------------------------------------------
RBD_LENGTH = 256          # 序列 padding / 截断目标长度
EMBED_DIM = 1280          # ESM2 (esm2_t33_650M) 隐藏维度
BATCH_SIZE = 32

# ---------------------------------------------------------------------------
# 解释规则阈值（research_proposal §4.4 的“透明规则”）
# 这些阈值是启发式的，后续可结合实验反馈校准。
# 模型输出：predict_label(0/1) + bind_prob(预测类别概率) + aff(归一化亲和力 0~1)
# ---------------------------------------------------------------------------
AFF_HIGH = 0.50           # 亲和力 >= 此值视为“高”
AFF_MEDIUM = 0.20         # 亲和力在 [MEDIUM, HIGH) 视为“中”，< MEDIUM 视为“低”
AFF_BAND = 0.05           # 亲和力落在阈值 ±BAND 内 → 标记“不确定”
PROB_UNCERTAIN = 0.60     # 分类预测概率 < 此值 → 标记“不确定”

# OOD 提示：候选与训练集最大余弦相似度 < 此值 → 提示结果需谨慎
OOD_SIMILARITY = 0.90

# 氨基酸字母表（输入合法性检查用，含常见非标准氨基酸）
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZUO")

# 序列长度合理范围（RBD 通常 ~150-260aa，过短/过长给出警告）
MIN_SEQ_LEN = 20
MAX_SEQ_LEN = 1024
