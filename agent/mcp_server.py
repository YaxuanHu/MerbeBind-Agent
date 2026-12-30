"""
mcp_server.py —— 可选的 MCP server（把 agent 暴露给支持 MCP 的大模型客户端）

这是 research_proposal §4.3 “大模型调用接口”的一种现成落地方式：
通过 Model Context Protocol，把 predict_ppi_affinity 作为一个工具暴露给
Claude Code / Claude Desktop 等客户端，用户即可用自然语言触发真实预测。

依赖（仅运行此 server 时需要，不影响 CLI / tool_interface 使用）：
    pip install "mcp[cli]"

注册示例（Claude Code）：
    claude mcp add ppi-agent -- python /abs/path/to/agent/mcp_server.py
（请确保用的是装了 mcp 且能 import 模型依赖的环境，如 merbebind）
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tool_interface import call_tool, TOOL_SCHEMA, SUPPORTED_TASKS


def main():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        sys.stderr.write(
            "未安装 mcp，请先 `pip install \"mcp[cli]\"`。"
            "CLI 与 tool_interface.call_tool 不需要它即可使用。\n")
        sys.exit(1)

    mcp = FastMCP("ppi-agent")

    @mcp.tool(description=TOOL_SCHEMA["description"])
    def predict_ppi_affinity(input_file: str, task_type: str = "both",
                             output_dir: str = "") -> dict:
        """预测 RBD-ACE2 等 PPI 的结合与亲和力，并返回排序结果与报告。"""
        return call_tool({
            "input_file": input_file,
            "task_type": task_type if task_type in SUPPORTED_TASKS else "both",
            "output_dir": output_dir or None,
        })

    mcp.run()


if __name__ == "__main__":
    main()
