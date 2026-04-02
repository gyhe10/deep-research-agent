# AGENTS.md

This file provides guidance for agentic coding agents working in this repository.

## Project Overview

HelloAgents DeepResearch is a full-stack web application for AI-powered deep research. It consists of:
- **Backend**: Python FastAPI server (`backend/`) using `hello-agents` framework
- **Frontend**: Vue 3 + TypeScript SPA (`frontend/`) with Vite

## Build / Lint / Test Commands

### Backend (Python, managed with `uv`)

```bash
cd backend

# Install dependencies
uv sync

# Run the dev server
uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Lint and auto-fix
uv run ruff check --fix src/
uv run ruff format src/

# Type check
uv run mypy src/

# Run tests (if they exist)
uv run pytest tests/

# Run a single test
uv run pytest tests/test_file.py::test_function_name -v
```

### Frontend (Node/npm)

```bash
cd frontend

# Install dependencies
npm install

# Dev server (port 5174)
npm run dev

# Type-check then build
npm run build

# Preview production build
npm run preview
```

**Note**: No dedicated linter (ESLint) is configured for the frontend. Type safety is enforced via `vue-tsc`.

## Code Style Guidelines

### Python (Backend)

- **Formatter/Linter**: `ruff` - configured in `backend/pyproject.toml`
- **Docstrings**: Google convention (`[tool.ruff.lint.pydocstyle] convention = "google"`)
- **Imports**: Use `from __future__ import annotations` at the top of files; `isort` (ruff `I` rule) handles ordering
- **Types**: Use modern union syntax (`X | None` instead of `Optional[X]`); Pydantic `BaseModel` for configs and request/response schemas; dataclasses for internal state
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes, `_private` prefix for internal methods
- **Error handling**: Catch specific exceptions (`ValueError`, `HTTPException`); use `logger.exception()` for unexpected errors; defensive `# pragma: no cover` comments for unreachable guardrails
- **Logging**: Use `loguru` logger in main.py, standard `logging.getLogger(__name__)` in service modules

Key ruff rules enabled: `E` (pycodestyle), `F` (pyflakes), `I` (isort), `D` (pydocstyle), `D401` (imperative mood), `T201` (no print), `UP` (pyupgrade). Rules `E501` (line length) and several `UP` rules are ignored.

### TypeScript / Vue (Frontend)

- **Strict mode** enabled in `tsconfig.json`
- **Path alias**: `@/*` maps to `src/*`
- **Component style**: Vue 3 `<script lang="ts" setup>` SFCs with TypeScript
- **Types**: Define interfaces for API payloads and view models; use `Record<string, unknown>` for dynamic objects
- **Naming**: `camelCase` for functions/variables, `PascalCase` for components/interfaces, `UPPER_SNAKE_CASE` for constants
- **Formatting**: Double quotes for strings, semicolons required, consistent 2-space indent in Vue SFCs

### General Conventions

- Write module-level docstrings for Python files using triple-quoted strings
- Keep functions focused; extract complex logic into service modules (`backend/src/services/`)
- Configuration via environment variables - see `backend/.env.example`
- Secrets must never be logged in plain text; use masking helpers
