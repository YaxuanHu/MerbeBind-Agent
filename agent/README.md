# RBD-受体结合与亲和力预测 —— 调配式 Agent

> 位置：`agent/`
> 定位：将 Merbecovirus RBD–hDPP4 预测模型（`code/`）包装成一个**稳定、可复用、可被大模型调用**的研究流程。

本 agent **不重写、不替代**已有模型，只做“调度员”：检查输入 → 生成/复用 embedding → 调用已有预测模型 → 透明规则排序 → 生成报告。

---

## 1. 它能做什么

输入一批候选蛋白序列（RBD 或类似受体结合域，fasta / csv），一步得到：

- **结合预测**：每条候选是否可能与人源受体（如 hDPP4）结合（label 0/1 + 置信度）。
- **亲和力分数**：归一化到 0~1 的亲和力（aff）。
- **优先级排序**：用透明规则把候选分成 高优先级 / 备选 / 不确定 / 低优先级。
- **OOD 提示**：与训练分布差异过大的序列会被标记“结果需谨慎”。
- **报告**：`ranked.csv`（机器可读）、`report.md`（给人看）、`summary.json`（给上层/大模型）。

---

## 2. 运行环境

```bash
conda activate merbebind     # 推荐的执行环境（torch 1.13.1 / pl 1.8.3）
```

依赖（`environment.yml` 已包含）：`torch, pytorch_lightning, transformers, pandas, scikit-learn, numpy, biopython`。
- ESM2 权重：默认从 HuggingFace 自动加载 `facebook/esm2_t33_650M_UR50D`（也可通过环境变量 `ESM2_WEIGHTS` 指定本地路径）
- 默认 checkpoint：`weight/best_aff.ckpt`（可通过环境变量 `MERBECO_CHECKPOINT` 或 `--checkpoint` 指定）
- GPU：单卡即可（embedding 生成与推理都走单卡）。用 `CUDA_VISIBLE_DEVICES` 指定空闲卡。

所有路径集中在 [`config.py`](config.py)，迁移/换模型基本只改这个文件。

---

## 3. 三种用法

### 3.1 命令行（CLI）

```bash
conda activate merbebind
cd agent
export CUDA_VISIBLE_DEVICES=1
python cli.py --input examples/demo_candidates.csv --task both --output_dir ../eval_results/run1
```

参数：
| 参数 | 说明 |
| --- | --- |
| `--input, -i` | `.fasta/.fa` 或含 `id,seq` 两列的 `.csv`（必填） |
| `--task, -t` | `binding` / `affinity` / `both`（默认 `both`） |
| `--output_dir, -o` | 输出目录（默认 `eval_results/agent_runs/<时间戳>`） |
| `--checkpoint, -c` | 指定 ckpt（默认见 config） |
| `--no_embedding` | 禁用 ESM2 自动生成，仅用已缓存 embedding |

### 3.2 Python 函数

```python
import sys; sys.path.insert(0, "agent")
from ppi_agent import predict_ppi_affinity

result = predict_ppi_affinity(
    input_file="my_candidates.fasta",
    task_type="both",
    output_dir="out/",
)
print(result["summary"])          # {'total':.., 'high':.., 'backup':.., ...}
print(result["top_candidates"])   # 前 10 名（含 reason）
```

### 3.3 大模型调用接口（research_proposal §4.3 的核心）

- **标准化工具函数** [`tool_interface.py`](tool_interface.py)：
  - `TOOL_SCHEMA` —— OpenAI/Anthropic 通用的 tool/function 描述，直接喂给大模型。
  - `call_tool(arguments: dict) -> dict` —— 大模型生成参数后由它执行。
- **MCP server** [`mcp_server.py`](mcp_server.py)（可选）：把工具暴露给 Claude Code / Desktop。
  ```bash
  pip install "mcp[cli]"   # 仅运行 server 时需要
  claude mcp add ppi-agent -- python /abs/path/to/agent/mcp_server.py
  ```

链路：`用户自然语言 → 大模型理解 → 按 TOOL_SCHEMA 生成参数 → call_tool → 已有模型预测 → 结构化结果 → 大模型解释`

---

## 4. 模块结构

| 文件 | 职责 |
| --- | --- |
| `config.py` | 全局路径、checkpoint、解释规则阈值 |
| `input_check.py` | 读取/校验/标准化 fasta、csv，id 规范化（与训练一致，**保留尾部下划线**） |
| `embedding_runner.py` | 复用 ESM2 权重生成逐残基 embedding `[L,1280]`，已存在则跳过（缓存） |
| `predict_runner.py` | 复用 `code/` 里的 `mgppi_with_uncertain_predict` + `TransformerClassifier` 做推理，并算 OOD 相似度 |
| `ranking.py` | 透明优先级规则（proposal §4.4） |
| `report.py` | 生成 `ranked.csv` / `report.md` / `summary.json` |
| `ppi_agent.py` | **核心编排** `predict_ppi_affinity(...)`，串起以上全部 |
| `cli.py` | 命令行入口 |
| `tool_interface.py` | 大模型工具 schema + `call_tool` 调度 |
| `mcp_server.py` | 可选 MCP server |
| `examples/` | 示例输入（`demo_candidates.csv`、`demo_new.fasta`） |

---

## 5. 排序 / 解释规则（透明，可在 `config.py` 调阈值）

模型原始输出：`predict_label(0/1)`、`bind_prob`（预测类别概率）、`aff`（0~1）。

| 优先级 | 条件 |
| --- | --- |
| **high 高优先级** | label=1 且 aff ≥ `AFF_HIGH`(0.50) |
| **backup 备选** | label=1 且 `AFF_MEDIUM`(0.20) ≤ aff < 0.50 |
| **uncertain 不确定** | 分类置信度 < `PROB_UNCERTAIN`(0.60)，或 aff 贴近阈值 ±`AFF_BAND`，或分类与亲和力信号矛盾 |
| **low 低优先级** | label=0 且 aff < 0.20 |
| **caution（叠加标记）** | 与训练集最大余弦相似度 < `OOD_SIMILARITY`(0.90) |

> 阈值为启发式，建议结合实验反馈校准。

---

## 6. 关键实现说明 / 注意事项

1. **embedding 存放**：默认写入 `../all_embedding/`（与训练参考集同目录），既供预测读取，也作为缓存。**新候选的 id 不要与训练集 id 冲突**，否则会被已有数据集逻辑当作训练样本而不预测（报告 `skipped_in_train` 会列出）。
2. **id 规范化**：非字母数字 → `_`，**刻意不 strip 尾部下划线**，以匹配已有 embedding 文件名与训练 id（这是早期一个易错点）。
3. **预测一致性**：推理逻辑与 `code/rbd_only_predict.py` 完全对齐（序列维 `nanmean` 聚合、aff 后纠正到 0~1），实测同一候选输出一致（如 `Merbe_MN611519...` aff≈0.446）。
4. **单候选**：已修复 `squeeze()` 在 batch=1 时塌成 0 维标量的问题（改用 `squeeze(-1)`）。
5. **CLI 输出**：结构化 JSON 打到 stdout；transformers/ESM2 的提示走 stderr。脚本解析请只取 stdout。

---

## 7. 已验证

- ✅ 已在缓存候选与全新序列上验证 `input → embedding → predict → rank → report` 端到端流程。
