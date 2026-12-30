"""
tool_interface.py —— 面向大模型的标准化工具接口

research_proposal §4.3 的落点：给调配式 agent 包一层“大模型可调用”的标准接口。
任何 LLM / agent 框架只要拿到 TOOL_SCHEMA（OpenAI/Anthropic 通用的 function/tool 描述），
就能在对话中决定何时调用，并通过 call_tool(arguments) 真正执行预测。

整体链路：
    用户自然语言 -> 大模型理解 -> 按 TOOL_SCHEMA 生成调用参数
                 -> call_tool() -> ppi_agent.predict_ppi_affinity()
                 -> 已有模型预测 -> 返回结构化结果 -> 大模型解释

call_tool 的返回是纯 JSON 可序列化 dict，方便直接回灌给大模型。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppi_agent import predict_ppi_affinity, SUPPORTED_TASKS

# 通用 tool/function schema（OpenAI tools / Anthropic tool use 均可直接用）
TOOL_SCHEMA = {
    "name": "predict_ppi_affinity",
    "description": (
        "预测一批 RBD（或类似蛋白受体结合域）候选序列与受体（如 ACE2）的结合"
        "可能性和归一化亲和力分数，并按透明规则给出优先级排序与报告。"
        "适用于：判断候选/突变体是否可能结合、按亲和力排序筛选高优先级候选。"
        "输入是包含蛋白序列的 fasta 或 csv 文件，输出是排序表 + 通俗报告。"
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "input_file": {
                "type": "string",
                "description": "候选序列文件的绝对路径，.fasta/.fa 或含 id,seq 两列的 .csv",
            },
            "task_type": {
                "type": "string",
                "enum": list(SUPPORTED_TASKS),
                "description": "binding=仅结合, affinity=仅亲和力, both=两者(默认)",
                "default": "both",
            },
            "output_dir": {
                "type": "string",
                "description": "结果输出目录（可选，默认写到 eval_results/agent_runs/<时间戳>）",
            },
        },
        "required": ["input_file"],
    },
}


def call_tool(arguments: dict) -> dict:
    """
    大模型工具调用的统一入口。

    Args:
        arguments: 与 TOOL_SCHEMA.input_schema 对应的参数 dict
    Returns:
        JSON 可序列化的结果 dict（见 ppi_agent.predict_ppi_affinity）
    """
    input_file = arguments.get("input_file")
    if not input_file:
        return {"status": "error", "message": "缺少必填参数 input_file"}

    return predict_ppi_affinity(
        input_file=input_file,
        task_type=arguments.get("task_type", "both"),
        output_dir=arguments.get("output_dir"),
        checkpoint_path=arguments.get("checkpoint_path"),
        generate_embedding=arguments.get("generate_embedding", True),
    )


if __name__ == "__main__":
    # 简单自测：打印 schema
    import json
    print(json.dumps(TOOL_SCHEMA, ensure_ascii=False, indent=2))
