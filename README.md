# MerbeBind-Agent

Sequence-based **ESM-2 multitask prediction model** and **orchestrator Agent** for predicting animal *Merbecovirus* RBD–human DPP4 (hDPP4) binding competence and relative binding strength (RFI).

> Companion code for *"Scalable mapping of animal β-CoV RBD-receptor interactions identifies spillover-prone viruses and predicts Merbecovirus-DPP4 engagement"*.

---

## Overview

This repository provides two tightly integrated layers:

1. **Multitask Prediction Model (`code/`, `util/`)**:
   - Encodes RBD sequences using **ESM-2** (`esm2_t33_650M_UR50D`, 1280-d residue embeddings).
   - Pairs each query RBD with its top-3 most similar training-set reference neighbors via parallel fusion and difference branches, followed by feedforward projection, multi-head self-attention, and dual classification + regression heads.
   - Jointly predicts binary hDPP4-binding competence (`predict_label`, `bind_prob`) and quantitative relative binding strength (`aff` / normalized RFI in `[0, 1]`).

2. **Orchestrator Agent (`agent/`)**:
   - Wraps the trained model into an end-to-end, reproducible workflow for virologists and LLM tool-calling:
     `Input validation (FASTA/CSV)` → `ESM-2 embedding (with caching)` → `Model inference` → `Transparent priority ranking & OOD similarity flagging` → `Structured report (ranked.csv, report.md, summary.json)`.
   - Exposes three interfaces: **CLI** (`agent/cli.py`), **Python API** (`agent/ppi_agent.py`), and **LLM Tool / MCP Server** (`agent/tool_interface.py`, `agent/mcp_server.py`).

---

## Repository Structure

```text
MerbeBind-Agent/
├── agent/                        # Orchestrator Agent (CLI, Python API, LLM tool & MCP server)
│   ├── cli.py                    # Command-line interface
│   ├── config.py                 # Centralized paths, checkpoint, and ranking/OOD thresholds
│   ├── input_check.py            # FASTA/CSV validation and ID normalization
│   ├── embedding_runner.py       # ESM-2 residue embedding generation & caching
│   ├── predict_runner.py         # Model inference + max training-set cosine similarity (OOD)
│   ├── ranking.py                # Transparent priority tiering (high / backup / uncertain / low)
│   ├── report.py                 # Exports ranked.csv, report.md, summary.json
│   ├── ppi_agent.py              # Main orchestrator function: predict_ppi_affinity()
│   ├── tool_interface.py         # OpenAI/Anthropic-compatible TOOL_SCHEMA & call_tool()
│   ├── mcp_server.py             # Optional MCP server for LLM clients
│   ├── examples/                 # Example input files (demo_candidates.csv, demo_new.fasta)
│   └── README.md                 # Detailed Agent documentation (Chinese)
├── code/                         # Core PyTorch Lightning model, dataset, training & inference
│   ├── TransformerClassifier.py  # PyTorch Lightning multitask wrapper
│   ├── rbd_only_model.py         # Fusion/difference + multi-head self-attention architecture
│   ├── dataset.py                # Training/validation dataset with top-k neighbor retrieval
│   ├── predict_dataset.py        # Inference dataset
│   ├── rbd_only_trainer.py       # Training script
│   ├── rbd_only_predict.py       # Standalone batch inference script
│   └── requirements.txt          # Minimal pip dependencies
├── util/                         # Sequence formatting and batch ESM-2 embedding utilities
│   ├── generate_embedding.py     # Multi-GPU ESM-2 embedding generator
│   ├── fasta2csv.py              # FASTA to CSV converter
│   ├── test2csv.py               # FASTA parser with ID normalization
│   ├── preprocess.py             # Data preprocessing helper
│   └── WeightedRandomSampler.py  # Class-balanced sampler
├── environment.yml               # Conda environment specification
├── .gitignore
├── LICENSE
└── README.md
```

---

## Installation

### Option 1: Conda environment (recommended)
```bash
conda env create -f environment.yml
conda activate merbebind
```

### Option 2: Pip
Core requirements: `torch`, `pytorch-lightning==1.8.3`, `transformers`, `pandas`, `numpy`, `scikit-learn`, `biopython`, `tqdm`.
```bash
pip install -r code/requirements.txt
# Optional, only if running the MCP server:
pip install "mcp[cli]"
```

---

## Data & Weights Setup

Before running inference, place the reference dataset, precomputed training embeddings (or generate them with `util/generate_embedding.py`), and trained checkpoint in the following paths (or override via environment variables / `agent/config.py`):

```text
data/split/overall_train.csv   # Training reference set (included in this repo)
all_embedding/<id>.npy         # Per-residue ESM-2 embeddings [L, 1280]
weight/best_aff.ckpt           # Pretrained model checkpoint (included in this repo)
```

Optional environment variables:
```bash
export ESM2_WEIGHTS="facebook/esm2_t33_650M_UR50D"   # Or local path to ESM-2 weights
export MERBECO_CHECKPOINT="weight/best_aff.ckpt"     # Or path to a custom checkpoint
```

---

## Usage

### 1. Command-Line Interface (Agent)
```bash
cd agent
CUDA_VISIBLE_DEVICES=0 python cli.py \
  --input examples/demo_candidates.csv \
  --task both \
  --output_dir ../eval_results/demo_run
```
Outputs written to `--output_dir`:
- `ranked.csv`: Machine-readable predictions, priority tiers, OOD similarity, and explanations.
- `report.md`: Human-readable summary report for experimental prioritization.
- `summary.json`: Structured summary for downstream scripts or LLMs.

### 2. Python API
```python
import sys
sys.path.insert(0, "agent")
from ppi_agent import predict_ppi_affinity

result = predict_ppi_affinity(
    input_file="agent/examples/demo_new.fasta",
    task_type="both",
    output_dir="eval_results/run1",
)
print(result["summary"])
print(result["top_candidates"])
```

### 3. LLM Tool-Calling / MCP Server
- **Function calling**: Import `TOOL_SCHEMA` and `call_tool` from `agent/tool_interface.py`.
- **MCP Server**:
  ```bash
  python agent/mcp_server.py
  ```

### 4. Standalone Model Training & Inference
```bash
# Generate ESM-2 embeddings
python util/generate_embedding.py

# Train multitask model
python code/rbd_only_trainer.py

# Batch inference
python code/rbd_only_predict.py
```

---

## License

This project is released under the [MIT License](LICENSE).
