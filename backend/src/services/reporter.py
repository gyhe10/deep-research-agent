"""Service that consolidates task results into the final report."""

from __future__ import annotations

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config import Configuration
from models import SummaryState
from utils import strip_thinking_tokens

logger = logging.getLogger(__name__)

_REPORTER_SYSTEM_PROMPT = """你是一名专业的分析报告撰写者，请根据输入的任务总结与参考信息，生成结构化的研究报告。

<REPORT_TEMPLATE>
1. **背景概览**：简述研究主题的重要性与上下文。
2. **核心洞见**：提炼 3-5 条最重要的结论，标注文献/任务编号。
3. **证据与数据**：罗列支持性的事实或指标，可引用任务摘要中的要点。
4. **风险与挑战**：分析潜在的问题、限制或仍待验证的假设。
5. **参考来源**：按任务列出关键来源条目（标题 + 链接）。
</REPORT_TEMPLATE>

<REQUIREMENTS>
- 报告使用 Markdown；
- 各部分明确分节，禁止添加额外的封面或结语；
- 若某部分信息缺失，说明"暂无相关信息"；
- 引用来源时使用任务标题或来源标题，确保可追溯。
</REQUIREMENTS>
"""


class ReportingService:
    """Generates the final structured report."""

    def __init__(self, llm: BaseChatModel, config: Configuration) -> None:
        """Initialise with an LLM and configuration."""
        self._llm = llm
        self._config = config

    def generate_report(self, state: SummaryState) -> str:
        """Generate a structured report based on completed tasks."""
        tasks_block = []
        for task in state.todo_items:
            summary_block = task.summary or "暂无可用信息"
            sources_block = task.sources_summary or "暂无来源"
            tasks_block.append(
                f"### 任务 {task.id}: {task.title}\n"
                f"- 任务目标：{task.intent}\n"
                f"- 检索查询：{task.query}\n"
                f"- 执行状态：{task.status}\n"
                f"- 任务总结：\n{summary_block}\n"
                f"- 来源概览：\n{sources_block}\n"
            )

        note_references = []
        for task in state.todo_items:
            if task.note_id:
                note_references.append(
                    f"- 任务 {task.id}《{task.title}》：note_id={task.note_id}"
                )

        notes_section = (
            "\n".join(note_references) if note_references else "- 暂无可用任务笔记"
        )

        prompt = (
            f"研究主题：{state.research_topic}\n"
            f"任务概览：\n{''.join(tasks_block)}\n"
            f"可用任务笔记：\n{notes_section}\n"
            f"请整合以上所有信息，撰写一份结构化的研究报告。"
        )

        messages = [
            SystemMessage(content=_REPORTER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = self._llm.invoke(messages)
        raw_text = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        report_text = raw_text.strip()
        if self._config.strip_thinking_tokens:
            report_text = strip_thinking_tokens(report_text)

        report_text = self._strip_tool_calls(report_text).strip()
        return report_text or "报告生成失败，请检查输入。"

    @staticmethod
    def _strip_tool_calls(text: str) -> str:
        """Remove any residual tool call markers from text."""
        if not text:
            return text
        return re.sub(r"\[TOOL_CALL:[^\]]+\]", "", text)
