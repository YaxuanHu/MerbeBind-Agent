"""
report.py —— 把排序结果整理成 CSV + Markdown 报告

产出三类文件（写入 output_dir）：
  - ranked.csv      : 完整排序表（机器可读，也给 LLM 解析）
  - report.md       : 给人 / 老板看的通俗报告
  - summary.json    : 结构化摘要（给 LLM / 上层接口）
"""

import os
import json
import datetime

import ranking


def _md_table(df, max_rows=50):
    cols = ["rank", "id", "priority_cn", "predict_label", "bind_prob",
            "aff", "max_train_similarity", "ood_caution"]
    cols = [c for c in cols if c in df.columns]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, r in df.head(max_rows).iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                v = f"{v:.3f}"
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    if len(df) > max_rows:
        lines.append(f"\n> 仅显示前 {max_rows} 行，完整结果见 ranked.csv（共 {len(df)} 行）。")
    return "\n".join(lines)


def write_report(ranked_df, output_dir, meta=None, warnings=None, timestamp=None):
    os.makedirs(output_dir, exist_ok=True)
    meta = meta or {}
    warnings = warnings or []
    summary = ranking.summarize(ranked_df)
    # 时间戳由外部传入（脚本环境可用 datetime；这里兜底）
    ts = timestamp or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1) CSV
    csv_path = os.path.join(output_dir, "ranked.csv")
    ranked_df.to_csv(csv_path, index=False)

    # 2) summary.json
    summary_path = os.path.join(output_dir, "summary.json")
    payload = {"timestamp": ts, "meta": meta, "summary": summary,
               "warnings": warnings}
    with open(summary_path, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 3) report.md
    md = []
    md.append(f"# PPI 结合与亲和力预测报告\n")
    md.append(f"- 生成时间：{ts}")
    md.append(f"- checkpoint：`{meta.get('checkpoint', 'N/A')}`")
    md.append(f"- 请求候选数：{meta.get('n_requested', 'N/A')}，成功预测：{summary.get('total', 0)}\n")

    md.append("## 结论概览\n")
    md.append(f"- 高优先级（可结合 + 亲和力高）：**{summary.get('high', 0)}**")
    md.append(f"- 备选（可结合 + 亲和力中）：{summary.get('backup', 0)}")
    md.append(f"- 不确定（信号矛盾 / 置信度低 / 贴阈值）：{summary.get('uncertain', 0)}")
    md.append(f"- 低优先级（不结合 + 亲和力低）：{summary.get('low', 0)}")
    md.append(f"- 标记需谨慎（与训练分布差异大，OOD）：{summary.get('ood_caution', 0)}\n")

    md.append("## 排序结果\n")
    md.append(_md_table(ranked_df))
    md.append("")

    if summary.get("high", 0) > 0:
        top = ranked_df[ranked_df["priority"] == "high"].head(10)
        md.append("\n## 建议优先关注\n")
        for _, r in top.iterrows():
            md.append(f"- **{r['id']}**：{r['reason']}")

    skipped = meta.get("skipped_in_train") or []
    missing = meta.get("missing_embedding") or []
    if skipped or missing or warnings:
        md.append("\n## 需要注意\n")
        for w in warnings:
            md.append(f"- {w}")
        if skipped:
            md.append(f"- 以下 id 出现在训练集中，未重新预测：{skipped}")
        if missing:
            md.append(f"- 以下 id 缺少 embedding，未能预测：{missing}")

    md.append("\n---\n> 说明：priority 由透明规则给出（见 agent/ranking.py），"
              "用于辅助候选排序，不替代实验判断；OOD 标记表示该序列与训练分布差异较大。")

    md_path = os.path.join(output_dir, "report.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md))

    return {"ranked_csv": csv_path, "report_md": md_path,
            "summary_json": summary_path, "summary": summary}
