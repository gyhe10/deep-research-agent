"""Utility for collecting and exposing tool call events."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from models import SummaryState, TodoItem

logger = logging.getLogger(__name__)


@dataclass
class ToolCallEvent:
    """Internal representation of a tool call event."""

    id: int
    agent: str
    tool: str
    raw_parameters: str
    parsed_parameters: dict[str, Any]
    result: str
    task_id: int | None = None
    note_id: str | None = None


class ToolCallTracker:
    """Collects tool call events and converts them to SSE payloads."""

    def __init__(self, notes_workspace: str | None = None) -> None:
        """Initialise the tracker with an optional notes workspace path."""
        self._notes_workspace = notes_workspace
        self._events: list[ToolCallEvent] = []
        self._cursor = 0
        self._lock = Lock()
        self._event_sink: Callable[[dict[str, Any]], None] | None = None

    def record(self, payload: dict[str, Any]) -> None:
        """Record a tool call event for logging and frontend display."""
        agent_name = str(payload.get("agent_name") or "unknown")
        tool_name = str(payload.get("tool_name") or "unknown")
        raw_parameters = str(payload.get("raw_parameters") or "")
        parsed_parameters = payload.get("parsed_parameters") or {}
        result_text = str(payload.get("result") or "")

        if not isinstance(parsed_parameters, dict):
            parsed_parameters = {}

        task_id = self._infer_task_id(parsed_parameters)
        note_id: str | None = None

        if tool_name == "note_tool" or tool_name == "note":
            note_id = parsed_parameters.get("note_id")
            if note_id is None:
                note_id = self._extract_note_id(result_text)

        event = ToolCallEvent(
            id=len(self._events) + 1,
            agent=agent_name,
            tool=tool_name,
            raw_parameters=raw_parameters,
            parsed_parameters=parsed_parameters,
            result=result_text,
            task_id=task_id,
            note_id=note_id,
        )

        with self._lock:
            self._events.append(event)

        logger.info(
            "Tool call recorded: agent=%s tool=%s task_id=%s note_id=%s",
            agent_name,
            tool_name,
            task_id,
            note_id,
        )

        sink = self._event_sink
        if sink:
            sink(self._build_payload(event, step=None))

    def record_from_langchain(
        self,
        agent_name: str,
        tool_call: dict[str, Any],
        result: str,
        task_id: int | None = None,
    ) -> None:
        """Record a tool call from LangChain's tool_calls format.

        Args:
            agent_name: Name of the agent that initiated the call.
            tool_call: Dict with keys 'name', 'args', 'id' from LangChain.
            result: The tool execution result string.
            task_id: Optional associated task identifier.
        """
        tool_name = tool_call.get("name", "unknown")
        args = tool_call.get("args", {})
        if not isinstance(args, dict):
            args = {}

        note_id: str | None = None
        if tool_name in {"note_tool", "note"}:
            note_id = args.get("note_id")
            if note_id is None:
                note_id = self._extract_note_id(result)

        inferred_task_id = task_id
        if inferred_task_id is None:
            inferred_task_id = self._infer_task_id(args)

        event = ToolCallEvent(
            id=len(self._events) + 1,
            agent=agent_name,
            tool=tool_name,
            raw_parameters=str(args),
            parsed_parameters=args,
            result=result,
            task_id=inferred_task_id,
            note_id=note_id,
        )

        with self._lock:
            self._events.append(event)

        logger.info(
            "Tool call recorded (langchain): agent=%s tool=%s task_id=%s note_id=%s",
            agent_name,
            tool_name,
            inferred_task_id,
            note_id,
        )

        sink = self._event_sink
        if sink:
            sink(self._build_payload(event, step=None))

    def drain(
        self,
        state: SummaryState,
        *,
        step: int | None = None,
    ) -> list[dict[str, Any]]:
        """Extract unconsumed tool call events and sync note_id to tasks."""
        with self._lock:
            if self._cursor >= len(self._events):
                return []
            new_events = self._events[self._cursor :]
            self._cursor = len(self._events)

        if state.todo_items:
            for event in new_events:
                if event.task_id is None or not event.note_id:
                    continue
                self._attach_note_to_task(
                    state.todo_items, event.task_id, event.note_id
                )

        return [self._build_payload(event, step=step) for event in new_events]

    def reset(self) -> None:
        """Clear recorded events."""
        with self._lock:
            self._events.clear()
            self._cursor = 0

    def as_dicts(self) -> list[dict[str, Any]]:
        """Expose a snapshot of raw events for backwards compatibility."""
        with self._lock:
            return [
                {
                    "id": e.id,
                    "agent": e.agent,
                    "tool": e.tool,
                    "raw_parameters": e.raw_parameters,
                    "parsed_parameters": e.parsed_parameters,
                    "result": e.result,
                    "task_id": e.task_id,
                    "note_id": e.note_id,
                }
                for e in self._events
            ]

    def set_event_sink(self, sink: Callable[[dict[str, Any]], None] | None) -> None:
        """Register a callback for immediate tool event notifications."""
        self._event_sink = sink

    def _build_payload(self, event: ToolCallEvent, step: int | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "tool_call",
            "event_id": event.id,
            "agent": event.agent,
            "tool": event.tool,
            "parameters": event.parsed_parameters,
            "result": event.result,
            "task_id": event.task_id,
            "note_id": event.note_id,
        }
        if event.note_id and self._notes_workspace:
            note_path = Path(self._notes_workspace) / f"{event.note_id}.md"
            payload["note_path"] = str(note_path)
        if step is not None:
            payload["step"] = step
        return payload

    def _attach_note_to_task(
        self, tasks: list[TodoItem], task_id: int, note_id: str
    ) -> None:
        for task in tasks:
            if task.id != task_id:
                continue
            if task.note_id != note_id:
                task.note_id = note_id
                if self._notes_workspace:
                    task.note_path = str(Path(self._notes_workspace) / f"{note_id}.md")
            elif task.note_path is None and self._notes_workspace:
                task.note_path = str(Path(self._notes_workspace) / f"{note_id}.md")
            break

    def _infer_task_id(self, parameters: dict[str, Any]) -> int | None:
        if not parameters:
            return None
        if "task_id" in parameters:
            try:
                return int(parameters["task_id"])
            except (TypeError, ValueError):
                pass
        tags = parameters.get("tags")
        if isinstance(tags, list):
            for tag in tags:
                match = re.search(r"task_(\d+)", str(tag))
                if match:
                    return int(match.group(1))
        title = parameters.get("title")
        if isinstance(title, str):
            match = re.search(r"任务\s*(\d+)", title)
            if match:
                return int(match.group(1))
        return None

    @staticmethod
    def _extract_note_id(response: str) -> str | None:
        if not response:
            return None
        match = re.search(r"ID:\s*([^\n]+)", response)
        return match.group(1).strip() if match else None
