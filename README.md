# Deep Research Agent

AI-powered deep research assistant that automatically plans research tasks, searches the web, summarizes findings, and generates structured reports.

## Project Structure

```
.
├── backend/                    # Python backend (FastAPI + LangGraph)
│   ├── src/
│   │   ├── agent.py            # LangGraph workflow orchestrator
│   │   ├── config.py           # Configuration from environment variables
│   │   ├── main.py             # FastAPI application entrypoint
│   │   ├── models.py           # Data models (TodoItem, SummaryState, etc.)
│   │   ├── prompts.py          # LLM prompt templates
│   │   ├── utils.py            # Shared utilities
│   │   └── services/
│   │       ├── notes.py        # LangChain tool for note persistence
│   │       ├── planner.py      # Task planning service
│   │       ├── reporter.py     # Final report generation
│   │       ├── search.py       # Web search (DuckDuckGo / Tavily)
│   │       ├── summarizer.py   # Task summarization service
│   │       └── tool_events.py  # Tool call event tracking
│   ├── pyproject.toml          # Python project config (uv)
│   ├── uv.lock                 # Dependency lock file
│   └── .env.example            # Environment variable template
├── frontend/                   # Vue 3 frontend
│   ├── src/
│   │   ├── App.vue             # Main application component
│   │   ├── main.ts             # Application entrypoint
│   │   └── services/api.ts     # Backend API client
│   ├── package.json
│   └── vite.config.ts          # Vite configuration
├── AGENTS.md                   # Coding agent guidelines
└── .gitignore
```

## Tech Stack

| Layer    | Technology                                                         |
| -------- | ------------------------------------------------------------------ |
| Backend  | Python 3.10+, FastAPI, LangChain, LangGraph                        |
| LLM      | Any OpenAI-compatible API (DeepSeek, OpenAI, Ollama, LMStudio, etc.) |
| Search   | DuckDuckGo (default), Tavily                                       |
| Frontend | Vue 3, TypeScript, Vite, Axios                                     |
| Package  | uv (Python), npm (Node.js)                                         |

## Quick Start

### 1. Backend

```bash
cd backend

# Install dependencies
uv sync

# Create .env from template
cp .env.example .env
```

Edit `.env` with your configuration:

```env
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL_ID=deepseek-chat
SEARCH_API=duckduckgo
```

```bash
# Start the server
uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start the dev server
npm run dev
```

Open http://localhost:5174 in your browser.

## Configuration

| Variable         | Required | Default          | Description                                       |
| ---------------- | -------- | ---------------- | ------------------------------------------------- |
| `LLM_API_KEY`    | Yes      | -                | API key for the LLM provider                     |
| `LLM_BASE_URL`   | Yes      | -                | OpenAI-compatible API endpoint (e.g. `https://api.deepseek.com/v1`) |
| `LLM_MODEL_ID`   | No       | `llama3.2`       | Model name (e.g. `deepseek-chat`, `gpt-4o`)       |
| `SEARCH_API`     | No       | `duckduckgo`     | Search backend: `duckduckgo` or `tavily`           |
| `TAVILY_API_KEY` | If tavily| -                | Required when `SEARCH_API=tavily`                  |

## How It Works

```
User Input (topic)
    │
    ▼
[Plan]       LLM generates 3-5 research tasks
    │
    ▼
[Execute]    Each task runs in parallel:
    │          ├── Web search (DuckDuckGo / Tavily)
    │          └── LLM summarization
    ▼
[Report]     LLM aggregates all findings into a structured report
    │
    ▼
Output (Markdown report + task details)
```

## API

| Endpoint          | Method | Description                    |
| ----------------- | ------ | ------------------------------ |
| `/healthz`        | GET    | Health check                   |
| `/research`       | POST   | Run research (synchronous)     |
| `/research/stream`| POST   | Run research (SSE streaming)   |
