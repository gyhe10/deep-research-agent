"""Task summarization utilities using LangChain LLM."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Callable, Tuple

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config import Configuration
from models import SummaryState, TodoItem
from services.notes import build_note_guidance
from services.tool_events import ToolCallTracker
from utils import strip_thinking_tokens

logger = logging.getLogger(__name__)

_SUMMARIZER_SYSTEM_PROMPT = """你是一名研究执行专家，请基于给定的上下文，为特定任务生成要点总结，对内容进行详尽且细致的总结而不是走马观花，需要勇于创新、打破常规思维，并尽可能多维度，从原理、应用、优缺点、工程实践、对比、历史演变等角度进行拓展。

<GOAL>
1. 针对任务意图梳理 3-5 条关键发现；
2. 清晰说明每条发现的含义与价值，可引用事实数据；
</GOAL>

<FORMAT>
- 使用 Markdown 输出；
- 以小节标题开头："任务总结"；
- 关键发现使用有序或无序列表表达；
- 若任务无有效结果，输出"暂无可用信息"。
</FORMAT>
"""


class SummarizationService:
    """Handles synchronous and streaming task summarization."""

    def __init__(
        self,
        llm: BaseChatModel,
        config: Configuration,
        tool_tracker: ToolCallTracker | None = None,
    ) -> None:
        """Initialise with an LLM, configuration, and optional tool tracker."""
        self._llm = llm
        self._config = config
        self._tool_tracker = tool_tracker

    def summarize_task(self, state: SummaryState, task: TodoItem, context: str) -> str:
        """Generate a task-specific summary using the LLM."""
        prompt = self._build_prompt(state, task, context)
        messages = [
            SystemMessage(content=_SUMMARIZER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = self._llm.invoke(messages)
        raw_text = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        # Record any tool calls from the response
        if self._tool_tracker and hasattr(response, "tool_calls"):
            for tc in response.tool_calls:
                tc_dict = {
                    "name": tc.get("name", "")
                    if isinstance(tc, dict)
                    else getattr(tc, "name", ""),
                    "args": tc.get("args", {})
                    if isinstance(tc, dict)
                    else getattr(tc, "args", {}),
                    "id": tc.get("id", "")
                    if isinstance(tc, dict)
                    else getattr(tc, "id", ""),
                }
                self._tool_tracker.record_from_langchain(
                    agent_name="任务总结专家",
                    tool_call=tc_dict,
                    result="",
                    task_id=task.id,
                )

        summary_text = raw_text.strip()
        if self._config.strip_thinking_tokens:
            summary_text = strip_thinking_tokens(summary_text)

        return summary_text or "暂无可用信息"

    def stream_task_summary(
        self, state: SummaryState, task: TodoItem, context: str
    ) -> Tuple[Iterator[str], Callable[[], str]]:
        """Stream the summary text for a task while collecting full output."""
        prompt = self._build_prompt(state, task, context)
        remove_thinking = self._config.strip_thinking_tokens
        messages = [
            SystemMessage(content=_SUMMARIZER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        raw_buffer = ""
        visible_output: list[str] = []
        emit_index = 0

        def flush_visible() -> Iterator[str]:
            nonlocal emit_index
            while True:
                start = raw_buffer.find("<think>", emit_index)
                if start == -1:
                    if emit_index < len(raw_buffer):
                        segment = raw_buffer[emit_index:]
                        emit_index = len(raw_buffer)
                        if segment:
                            yield segment
                    break

                if start > emit_index:
                    segment = raw_buffer[emit_index:start]
                    emit_index = start
                    if segment:
                        yield segment

                end = raw_buffer.find("</think>", start)
                if end == -1:
                    break
                emit_index = end + len("</think>")

        def generator() -> Iterator[str]:
            nonlocal raw_buffer
            try:
                for chunk in self._llm.stream(messages):
                    chunk_text = chunk.content if isinstance(chunk.content, str) else ""
                    raw_buffer += chunk_text
                    if remove_thinking:
                        for segment in flush_visible():
                            visible_output.append(segment)
                            if segment:
                                yield segment
                    else:
                        visible_output.append(chunk_text)
                        if chunk_text:
                            yield chunk_text
            finally:
                if remove_thinking:
                    for segment in flush_visible():
                        visible_output.append(segment)
                        if segment:
                            yield segment

        def get_summary() -> str:
            full_output = "".join(visible_output)
            if remove_thinking:
                cleaned = strip_thinking_tokens(full_output)
            else:
                cleaned = full_output
            return cleaned.strip() or "暂无可用信息"

        return generator(), get_summary

    @staticmethod
    def _build_prompt(state: SummaryState, task: TodoItem, context: str) -> str:
        """Construct the summarization prompt shared by both modes."""
        parts = [
            f"任务主题：{state.research_topic}",
            f"任务名称：{task.title}",
            f"任务目标：{task.intent}",
            f"检索查询：{task.query}",
            f"任务上下文：\n{context}",
        ]

        if task.note_id:
            parts.append(build_note_guidance(task))

        parts.append("请按照以上要求生成一份面向用户的 Markdown 总结。")
        return "\n".join(parts)
