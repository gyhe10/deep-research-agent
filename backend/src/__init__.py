"""Deep Research Assistant - powered by LangChain and LangGraph."""

__version__ = "0.1.0"

from agent import DeepResearchAgent, run_deep_research
from config import Configuration, SearchAPI
from models import SummaryState, SummaryStateInput, SummaryStateOutput, TodoItem

__all__ = [
    "Configuration",
    "DeepResearchAgent",
    "SearchAPI",
    "SummaryState",
    "SummaryStateInput",
    "SummaryStateOutput",
    "TodoItem",
    "run_deep_research",
]
