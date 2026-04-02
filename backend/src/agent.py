"""Orchestrator coordinating the deep research workflow with LangGraph."""

from __future__ import annotations

import logging
import operator
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from typing import Annotated, Any, Callable, Iterator, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from config import Configuration
from models import SummaryState, SummaryStateOutput, TodoItem
from services.planner import PlanningService
from services.reporter import ReportingService
from services.search import dispatch_search, prepare_research_context
from services.summarizer import SummarizationService
from services.tool_events import ToolCallTracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LangGraph state definition
# ---------------------------------------------------------------------------
class TaskInput(TypedDict):
    """Input payload for a single task execution node."""

    task: dict[str, Any]
    step: int
    research_topic: str


class ResearchState(TypedDict):
    """LangGraph state for the deep research workflow."""

    research_topic: str
    todo_items: list[dict[str, Any]]
    task_results: Annotated[list[dict[str, Any]], operator.add]
    report: str
    report_note_id: str | None
    report_note_path: str | None
    config: dict[str, Any]


# ---------------------------------------------------------------------------
# DeepResearchAgent
# ---------------------------------------------------------------------------
class DeepResearchAgent:
    """Coordinator orchestrating TODO-based research workflow using LangGraph."""

    def __init__(self, config: Configuration | None = None) -> None:
        """Initialise the coordinator with configuration and shared tools."""
        self.config = config or Configuration.from_env()
        self.llm = self._init_llm()

        self._tool_tracker = ToolCallTracker(
            self.config.notes_workspace if self.config.enable_notes else None
        )
        self._tool_event_sink_enabled = False
        self._state_lock = Lock()

        self.planner = PlanningService(self.llm, self.config)
        self.summarizer = SummarizationService(
            self.llm, self.config, tool_tracker=self._tool_tracker
        )
        self.reporting = ReportingService(self.llm, self.config)

        self._graph = self._build_graph()

    # ------------------------------------------------------------------
    # LLM initialisation
    # ------------------------------------------------------------------
    def _init_llm(self) -> BaseChatModel:
        """Instantiate ChatOpenAI following configuration preferences."""
        import os

        api_key = self.config.resolve_llm_api_key()
        if api_key and api_key != "no-key":
            os.environ["OPENAI_API_KEY"] = api_key

        kwargs: dict[str, Any] = {
            "model": self.config.resolved_model() or "gpt-4o-mini",
            "temperature": 0.0,
        }
        base_url = self.config.resolve_llm_base_url()
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------
    def _build_graph(self) -> Any:
        """Build and compile the LangGraph StateGraph."""
        graph = StateGraph(ResearchState)
        graph.add_node("plan", self._plan_node)
        graph.add_node("execute_task", self._execute_task_node)
        graph.add_node("report", self._report_node)

        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", self._fan_out_tasks, ["execute_task"])
        graph.add_edge("execute_task", "report")
        graph.add_edge("report", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------
    def _plan_node(self, state: ResearchState) -> dict[str, Any]:
        """Plan node: generate TODO items from the research topic."""
        summary_state = SummaryState(research_topic=state["research_topic"])
        todo_items = self.planner.plan_todo_list(summary_state)

        if not todo_items:
            logger.info("No TODO items generated; falling back to single task")
            todo_items = [self.planner.create_fallback_task(summary_state)]

        serialized = [self._serialize_task(t) for t in todo_items]
        return {"todo_items": serialized}

    @staticmethod
    def _fan_out_tasks(state: ResearchState) -> list[Send]:
        """Fan-out: dispatch parallel Send to execute_task for each task."""
        sends: list[Send] = []
        for index, task in enumerate(state["todo_items"], start=1):
            task_input: TaskInput = {
                "task": task,
                "step": index,
                "research_topic": state["research_topic"],
            }
            sends.append(Send("execute_task", task_input))
        return sends

    def _execute_task_node(self, state: TaskInput) -> dict[str, Any]:
        """Execute a single research task (search + summarise)."""
        task = state["task"]
        step = state["step"]
        research_topic = state["research_topic"]

        task_id = task.get("id", step)
        task_title = task.get("title", f"任务{step}")
        task_intent = task.get("intent", "")
        task_query = task.get("query", research_topic)

        result: dict[str, Any] = {
            "task_id": task_id,
            "title": task_title,
            "intent": task_intent,
            "query": task_query,
            "status": "pending",
            "summary": "",
            "sources_summary": "",
            "step": step,
            "note_id": task.get("note_id"),
            "note_path": task.get("note_path"),
        }

        summary_state = SummaryState(research_topic=research_topic)
        search_result, notices, answer_text, backend = dispatch_search(
            task_query, self.config, 0
        )

        if not search_result or not search_result.get("results"):
            result["status"] = "skipped"
            return {"task_results": [result]}

        sources_summary, context = prepare_research_context(
            search_result, answer_text, self.config
        )
        result["sources_summary"] = sources_summary
        result["backend"] = backend

        # Create a TodoItem for the summarizer
        todo = TodoItem(
            id=task_id,
            title=task_title,
            intent=task_intent,
            query=task_query,
            note_id=task.get("note_id"),
            note_path=task.get("note_path"),
        )

        summary_text = self.summarizer.summarize_task(summary_state, todo, context)
        result["summary"] = summary_text
        result["status"] = "completed"

        # Propagate note metadata from tool tracker
        for event in reversed(self._tool_tracker.as_dicts()):
            if event.get("task_id") == task_id and event.get("note_id"):
                result["note_id"] = event["note_id"]
                if self.config.notes_workspace:
                    result["note_path"] = str(
                        Path(self.config.notes_workspace) / f"{event['note_id']}.md"
                    )
                break

        return {"task_results": [result]}

    def _report_node(self, state: ResearchState) -> dict[str, Any]:
        """Report node: aggregate task results and generate final report."""
        summary_state = SummaryState(research_topic=state["research_topic"])

        for tr in state.get("task_results", []):
            todo = TodoItem(
                id=tr.get("task_id", 0),
                title=tr.get("title", ""),
                intent=tr.get("intent", ""),
                query=tr.get("query", ""),
                status=tr.get("status", "completed"),
                summary=tr.get("summary", ""),
                sources_summary=tr.get("sources_summary", ""),
                note_id=tr.get("note_id"),
                note_path=tr.get("note_path"),
            )
            summary_state.todo_items.append(todo)

        report = self.reporting.generate_report(summary_state)

        return {"report": report}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, topic: str) -> SummaryStateOutput:
        """Execute the research workflow and return the final report."""
        initial_state: ResearchState = {
            "research_topic": topic,
            "todo_items": [],
            "task_results": [],
            "report": "",
            "report_note_id": None,
            "report_note_path": None,
            "config": self.config.model_dump(),
        }

        final_state = self._graph.invoke(initial_state)
        return self._build_output(final_state)

    def run_stream(self, topic: str) -> Iterator[dict[str, Any]]:
        """Execute the workflow yielding incremental progress events."""
        yield {"type": "status", "message": "初始化研究流程"}

        initial_state: ResearchState = {
            "research_topic": topic,
            "todo_items": [],
            "task_results": [],
            "report": "",
            "report_note_id": None,
            "report_note_path": None,
            "config": self.config.model_dump(),
        }

        # Thread-based streaming that runs the graph and emits events
        event_queue: Queue[dict[str, Any]] = Queue()
        collected_report: dict[str, str] = {"report": ""}

        # Set up tool event sink for immediate streaming
        def tool_event_sink(event: dict[str, Any]) -> None:
            event_queue.put(event)

        self._set_tool_event_sink(tool_event_sink)

        def graph_worker() -> None:
            try:
                for mode, chunk in self._graph.stream(
                    initial_state, stream_mode=["updates", "custom"]
                ):
                    if mode == "updates":
                        self._process_graph_update(chunk, event_queue, collected_report)
                    elif mode == "custom":
                        if isinstance(chunk, dict):
                            event_queue.put(chunk)
                event_queue.put({"type": "__graph_done__"})
            except Exception as exc:  # pragma: no cover - defensive guardrail
                logger.exception("Graph execution failed")
                event_queue.put({"type": "error", "detail": str(exc)})
                event_queue.put({"type": "__graph_done__"})

        thread = Thread(target=graph_worker, daemon=True)
        thread.start()

        try:
            while True:
                try:
                    event = event_queue.get(timeout=0.5)
                except Empty:
                    continue
                if event.get("type") == "__graph_done__":
                    break
                yield event
        finally:
            self._set_tool_event_sink(None)
            thread.join(timeout=10)

        # Yield final report and done from the collected streaming state
        report = collected_report.get("report", "")
        if report:
            yield {
                "type": "final_report",
                "report": report,
            }

        yield {"type": "done"}

    # ------------------------------------------------------------------
    # Event processing
    # ------------------------------------------------------------------
    def _process_graph_update(
        self,
        chunk: dict[str, Any],
        event_queue: Queue[dict[str, Any]],
        collected_report: dict[str, str],
    ) -> None:
        """Process a LangGraph update chunk and emit frontend-compatible events."""
        for node_name, node_state in chunk.items():
            if node_name == "plan":
                todo_items = node_state.get("todo_items", [])
                if todo_items:
                    event_queue.put(
                        {
                            "type": "todo_list",
                            "tasks": todo_items,
                            "step": 0,
                        }
                    )
                    event_queue.put({"type": "status", "message": "已生成任务清单"})

            elif node_name == "execute_task":
                task_results = node_state.get("task_results", [])
                for tr in task_results:
                    status = tr.get("status", "completed")
                    task_payload: dict[str, Any] = {
                        "type": "task_status",
                        "task_id": tr.get("task_id"),
                        "status": status,
                        "title": tr.get("title", ""),
                        "intent": tr.get("intent", ""),
                        "step": tr.get("step"),
                    }

                    if tr.get("note_id"):
                        task_payload["note_id"] = tr["note_id"]
                    if tr.get("note_path"):
                        task_payload["note_path"] = tr["note_path"]

                    if status == "completed":
                        task_payload["summary"] = tr.get("summary", "")
                        task_payload["sources_summary"] = tr.get("sources_summary", "")

                        event_queue.put(
                            {
                                "type": "sources",
                                "task_id": tr.get("task_id"),
                                "latest_sources": tr.get("sources_summary", ""),
                                "step": tr.get("step"),
                                "backend": tr.get("backend", ""),
                            }
                        )

                    event_queue.put(task_payload)

            elif node_name == "report":
                report = node_state.get("report", "")
                if report:
                    collected_report["report"] = report
                    event_queue.put({"type": "status", "message": "最终报告已生成"})

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _set_tool_event_sink(
        self, sink: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Enable or disable immediate tool event callbacks."""
        self._tool_event_sink_enabled = sink is not None
        self._tool_tracker.set_event_sink(sink)

    @staticmethod
    def _serialize_task(task: TodoItem) -> dict[str, Any]:
        """Convert task dataclass to serializable dict."""
        return {
            "id": task.id,
            "title": task.title,
            "intent": task.intent,
            "query": task.query,
            "status": task.status,
            "summary": task.summary,
            "sources_summary": task.sources_summary,
            "note_id": task.note_id,
            "note_path": task.note_path,
            "stream_token": task.stream_token,
        }

    def _build_output(self, final_state: ResearchState) -> SummaryStateOutput:
        """Convert graph final state to SummaryStateOutput."""
        todo_items: list[TodoItem] = []
        for tr in final_state.get("task_results", []):
            todo_items.append(
                TodoItem(
                    id=tr.get("task_id", 0),
                    title=tr.get("title", ""),
                    intent=tr.get("intent", ""),
                    query=tr.get("query", ""),
                    status=tr.get("status", "completed"),
                    summary=tr.get("summary", ""),
                    sources_summary=tr.get("sources_summary", ""),
                    note_id=tr.get("note_id"),
                    note_path=tr.get("note_path"),
                )
            )

        report = final_state.get("report", "")

        # If no task_results, build todo_items from planned items
        if not todo_items:
            for item in final_state.get("todo_items", []):
                todo_items.append(
                    TodoItem(
                        id=item.get("id", 0),
                        title=item.get("title", ""),
                        intent=item.get("intent", ""),
                        query=item.get("query", ""),
                        status=item.get("status", "pending"),
                    )
                )

        return SummaryStateOutput(
            running_summary=report,
            report_markdown=report,
            todo_items=todo_items,
        )


def run_deep_research(
    topic: str, config: Configuration | None = None
) -> SummaryStateOutput:
    """Run the research workflow and return results via the class-based API."""
    agent = DeepResearchAgent(config=config)
    return agent.run(topic)
