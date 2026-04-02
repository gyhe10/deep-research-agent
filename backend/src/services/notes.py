"""LangChain tool for persisting research notes to the filesystem."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from langchain_core.tools import tool

from models import TodoItem


def _resolve_notes_dir() -> Path:
    """Return the notes workspace directory, creating it if needed."""
    workspace = os.getenv("NOTES_WORKSPACE", "./notes")
    notes_dir = Path(workspace)
    notes_dir.mkdir(parents=True, exist_ok=True)
    return notes_dir


@tool
def note_tool(
    action: str,
    note_id: str | None = None,
    title: str | None = None,
    note_type: str | None = None,
    tags: list[str] | None = None,
    content: str | None = None,
    task_id: int | None = None,
) -> str:
    """Create, read, or update research notes on the filesystem.

    Args:
        action: One of 'create', 'read', 'update'.
        note_id: Required for read/update. Returned after create.
        title: Note title. Required for create.
        note_type: Category label (e.g. 'task_state', 'conclusion').
        tags: List of tags for categorisation.
        content: The note body text.
        task_id: Optional task identifier for bookkeeping.

    Returns:
        A status message including the note_id on success.
    """
    notes_dir = _resolve_notes_dir()

    if action == "read":
        if not note_id:
            return "Missing note_id for read action"
        note_path = notes_dir / f"{note_id}.md"
        if not note_path.exists():
            return f"Note not found: {note_id}"
        return note_path.read_text(encoding="utf-8")

    if action == "create":
        new_id = note_id or uuid.uuid4().hex[:12]
        note_path = notes_dir / f"{new_id}.md"
        front_matter_lines = [
            "---",
            f"title: {title or 'Untitled'}",
            f"type: {note_type or 'task_state'}",
            f"tags: [{', '.join(tags or [])}]",
            f"id: {new_id}",
            "---",
            "",
        ]
        body = content or ""
        note_path.write_text("\n".join(front_matter_lines) + body, encoding="utf-8")
        return f"Note created successfully. ID: {new_id}"

    if action == "update":
        if not note_id:
            return "Missing note_id for update action"
        note_path = notes_dir / f"{note_id}.md"
        if not note_path.exists():
            return f"Note not found for update: {note_id}"
        front_matter_lines = [
            "---",
            f"title: {title or 'Untitled'}",
            f"type: {note_type or 'task_state'}",
            f"tags: [{', '.join(tags or [])}]",
            f"id: {note_id}",
            "---",
            "",
        ]
        body = content or ""
        note_path.write_text("\n".join(front_matter_lines) + body, encoding="utf-8")
        return f"Note updated successfully. ID: {note_id}"

    return f"Unknown action: {action}"


def build_note_guidance(task: TodoItem) -> str:
    """Generate note tool usage guidance for a specific task."""
    tags_list = ["deep_research", f"task_{task.id}"]

    if task.note_id:
        return (
            f"笔记协作指引：\n"
            f"- 当前任务笔记 ID：{task.note_id}。\n"
            f"- 在书写总结前请使用 note_tool 读取笔记（action='read', note_id='{task.note_id}'）。\n"
            f"- 完成分析后请使用 note_tool 更新笔记（action='update', note_id='{task.note_id}', "
            f"title='任务 {task.id}: {task.title}', note_type='task_state', tags={tags_list}）。\n"
            f"- 更新时保持原有段落结构，新增内容请在对应段落中补充。\n"
            f"- 同步笔记后，再输出面向用户的总结。\n"
        )

    return (
        f"笔记协作指引：\n"
        f"- 当前任务尚未建立笔记，请先使用 note_tool 创建笔记（action='create', "
        f"title='任务 {task.id}: {task.title}', note_type='task_state', tags={tags_list}）。\n"
        f"- 创建成功后记录返回的 note_id，并在后续所有更新中复用。\n"
        f"- 同步笔记后，再输出面向用户的总结。\n"
    )
