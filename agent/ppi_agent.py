"""
ppi_agent.py —— 调配式 agent 的核心编排

把已有流程串成一个稳定、可复用、可被大模型调用的函数：

    predict_ppi_affinity(input_file, task_type, output_dir) -> dict

它依次完成 research_proposal §4.2 的五件事：
    检查输入 -> 生成/复用 embedding -> 调用预测模型 -> 整理排序 -> 生成报告

本模块只负责“调度”，真正的模型在 code/ 里，embedding 用 ESM2，
排序规则在 ranking.py，报告在 report.py。
"""

import os
import sys
import datetime

# 保证可以 import 同目录模块（无论从哪里调用）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import input_check
import embedding_runner
import predict_runner
import ranking
import report

# 支持的任务类型（当前都走同一条预测流程，保留字段以便后续扩展）
SUPPORTED_TASKS = ("binding", "affinity", "both")


def predict_ppi_affinity(input_file, task_type="both", output_dir=None,
                         checkpoint_path=None, generate_embedding=True):
    """
    面向大模型 / 命令行的统一预测入口。

    Args:
        input_file: .fasta/.fa 或 .csv(含 id,seq)
        task_type:  "binding" | "affinity" | "both"（当前模型一次同时给出两者）
        output_dir: 结果输出目录，默认 config.DEFAULT_OUTPUT_DIR/<时间戳>
        checkpoint_path: 指定 ckpt，默认 config.DEFAULT_CHECKPOINT
        generate_embedding: 缺失 embedding 时是否自动用 ESM2 生成

    Returns:
        dict: {
            "status": "ok" | "error",
            "message": str,
            "output_dir": str,
            "files": {...},
            "summary": {...},
            "top_candidates": [...],   # 前若干高优先级，便于 LLM 直接说明
            "warnings": [...],
            "meta": {...},
        }
    """
    if task_type not in SUPPORTED_TASKS:
        return {"status": "error",
                "message": f"task_type 必须是 {SUPPORTED_TASKS} 之一，收到 '{task_type}'"}

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir is None:
        output_dir = os.path.join(config.DEFAULT_OUTPUT_DIR, ts)
    os.makedirs(output_dir, exist_ok=True)

    # 1) 输入检查 + 标准化
    try:
        candidates, warnings = input_check.load_candidates(input_file)
    except ValueError as e:
        return {"status": "error", "message": f"输入检查失败：{e}",
                "output_dir": output_dir}

    # 2) 生成 / 复用 embedding
    emb_info = {"generated": [], "cached": []}
    if generate_embedding:
        try:
            emb_info = embedding_runner.ensure_embeddings(candidates)
        except Exception as e:  # ESM2 / GPU 等问题不致命，可能仍有缓存可用
            warnings.append(f"[embedding] 生成时出错：{e}（将仅使用已存在的 embedding）")
    else:
        warnings.append("[embedding] 已禁用自动生成，仅使用已存在的 embedding")

    # 3) 调用已有模型预测
    candidate_ids = [c["id"] for c in candidates]
    try:
        pred_df, pred_info = predict_runner.run_prediction(
            candidate_ids, checkpoint_path=checkpoint_path)
    except Exception as e:
        return {"status": "error", "message": f"预测失败：{e}",
                "output_dir": output_dir, "warnings": warnings}

    pred_info["task_type"] = task_type
    pred_info["embedding"] = {"generated": len(emb_info["generated"]),
                              "cached": len(emb_info["cached"])}

    # 4) 排序 + 解释
    ranked = ranking.rank(pred_df)

    # 5) 报告
    files = report.write_report(ranked, output_dir, meta=pred_info,
                                warnings=warnings, timestamp=ts)

    # 便于 LLM 直接引用的前几名
    top = []
    if not ranked.empty:
        for _, r in ranked.head(10).iterrows():
            top.append({
                "rank": int(r["rank"]), "id": r["id"],
                "priority": r["priority"], "predict_label": int(r["predict_label"]),
                "bind_prob": round(float(r["bind_prob"]), 4),
                "aff": round(float(r["aff"]), 4),
                "ood_caution": bool(r["ood_caution"]),
                "reason": r["reason"],
            })

    n_pred = pred_info.get("n_predicted", 0)
    return {
        "status": "ok",
        "message": f"完成预测 {n_pred} 条候选，结果见 {output_dir}",
        "output_dir": output_dir,
        "files": files,
        "summary": files["summary"],
        "top_candidates": top,
        "warnings": warnings,
        "meta": pred_info,
    }
