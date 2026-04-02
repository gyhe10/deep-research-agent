"""State models used by the deep research workflow."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import List

from typing_extensions import Annotated


@dataclass(kw_only=True)
class TodoItem:
    """Single research task item."""

    id: int
    title: str
    intent: str
    query: str
    status: str = field(default="pending")
    summary: str | None = field(default=None)
    sources_summary: str | None = field(default=None)
    notices: list[str] = field(default_factory=list)
    note_id: str | None = field(default=None)
    note_path: str | None = field(default=None)
    stream_token: str | None = field(default=None)


@dataclass(kw_only=True)
class SummaryState:
    """Mutable state for the research workflow."""

    research_topic: str = field(default="")
    search_query: str = field(default="")
    web_research_results: Annotated[list, operator.add] = field(default_factory=list)
    sources_gathered: Annotated[list, operator.add] = field(default_factory=list)
    research_loop_count: int = field(default=0)
    running_summary: str = field(default="")
    todo_items: Annotated[list, operator.add] = field(default_factory=list)
    structured_report: str | None = field(default=None)
    report_note_id: str | None = field(default=None)
    report_note_path: str | None = field(default=None)


@dataclass(kw_only=True)
class SummaryStateInput:
    """Input for the research workflow."""

    research_topic: str = field(default="")


@dataclass(kw_only=True)
class SummaryStateOutput:
    """Output of the research workflow."""

    running_summary: str = field(default="")
    report_markdown: str | None = field(default=None)
    todo_items: List[TodoItem] = field(default_factory=list)
