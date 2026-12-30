"""
cli.py —— 命令行入口

用法：
    conda activate merbebind
    cd agent
    python cli.py --input my_candidates.fasta --task both --output_dir ../eval_results/run1

也可不带 --output_dir，默认写到 eval_results/agent_runs/<时间戳>。
退出码 0 = 成功，1 = 失败，便于上层脚本判断。
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppi_agent import predict_ppi_affinity, SUPPORTED_TASKS


def main():
    ap = argparse.ArgumentParser(
        description="调配式 RBD-受体结合与亲和力预测 Agent（Merbecovirus RBD-hDPP4）")
    ap.add_argument("--input", "-i", required=True,
                    help="输入文件：.fasta/.fa 或含 id,seq 的 .csv")
    ap.add_argument("--task", "-t", default="both", choices=SUPPORTED_TASKS,
                    help="任务类型（默认 both，同时给出结合预测与亲和力）")
    ap.add_argument("--output_dir", "-o", default=None, help="输出目录")
    ap.add_argument("--checkpoint", "-c", default=None, help="指定 ckpt 路径")
    ap.add_argument("--no_embedding", action="store_true",
                    help="禁用 ESM2 自动生成 embedding，仅用已有缓存")
    args = ap.parse_args()

    result = predict_ppi_affinity(
        input_file=args.input,
        task_type=args.task,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        generate_embedding=not args.no_embedding,
    )

    # 打印结构化结果（便于人看 + 脚本解析）
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result.get("status") == "ok" else 1)


if __name__ == "__main__":
    main()
