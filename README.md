# AI Orchestra

A self-hosted, multi-provider AI orchestration platform with a web UI. It routes each task to the right model, runs a team of configurable agents on hard problems, and gives agents real tools: reading code, running Python, searching a project, and calling external services.

Deployed with Docker behind nginx at `ai.mycs.app` (login required).

## What it does

- **Multi-provider routing with fallback.** OpenAI, Anthropic, Google Gemini and Together are built in, and any OpenAI-compatible provider (DeepSeek, Groq, OpenRouter, Mistral, a local server) can be added from the control panel. Each request falls through an ordered model chain on failure; dead models are blocklisted for the session.
- **Configurable agents.** Each agent has a persona written as a contract (goal, constraints, format, failure behaviour), its own model chain, a cheap-mode model and a set of tools.
- **Collaboration modes.** Single agent; a dynamic team where a lead agent picks which specialists work and in what order, then merges their output; and agent-to-agent consultation during a task.
- **Tool use (ReAct loop).** Thought → action → observation → final answer, with step limits, sandboxing, live streaming of each step and real cancellation. Tools cover project files, sandboxed Python, project search, memory, GitHub, Google Drive and Gmail (read-only), and image generation.
- **Retrieval (RAG) built from scratch.** BM25 scoring with optional embedding re-ranking, a code-aware tokenizer, overlapping chunks and a modification-time cache (`retrieval.py`).
- **Memory.** Conversation, episodic, semantic and procedural memory, with a consolidation pass that merges duplicates and prunes stale entries.
- **Vision and voice.** Image and short-video understanding through vision-capable models; voice input and spoken replies.
- **LLMOps** (`observability.py`). A trace store (p50/p95 latency, cost, errors, tool steps per agent), a config health check, and an evaluation harness that flags regressions between runs.
- **Multi-user.** Login with PBKDF2-hashed passwords and per-user permissions.

## Architecture

| File | Role |
| --- | --- |
| `agent_core.py` | Engine: provider adapters with retry and backoff, router, live provider stats, streaming, embeddings, long-term memory, self-debugging Python runner, tool base class |
| `ai_orchestra.py` | Orchestration: agents and roles, model chains, collaboration modes, ReAct tool loop, dynamic team pipeline |
| `retrieval.py` | RAG over project files |
| `observability.py` | Tracing, config health check, evaluation harness |
| `app.py` | Flask backend and single-file web UI (vanilla JS, Server-Sent Events for streaming) |
| `config.json` | Model routes per task type and agent personas; change models without touching code |

**Stack:** Python, Flask, Gunicorn, Docker, nginx; OpenAI, Anthropic, Google and Together SDKs; vanilla HTML/CSS/JS.

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env    # add the API keys you have; providers without a key are skipped
python app.py
```

Command-line chat:

```bash
python ai_orchestra.py --chat
```

From Python:

```python
from ai_orchestra import build_orchestra, Mode

orch = build_orchestra(project="my-project")
result = orch.ask("Review this function for bugs: ...", mode=Mode.AUTO)
print(result.answer, result.mode, result.contributors)
```

## Deploy

See `DEPLOY.md` for Docker and Gunicorn deployment, and `ROADMAP.md` for what is shipped and planned.

## Status

Personal project, in active development. A Persian version of the original README is in `README.fa.md`.

## Author

Ali Farashah — Computer Vision and ML Engineer, Berlin
[LinkedIn](https://www.linkedin.com/in/ali-hosseini-farashah-6988a313a) · [GitHub](https://github.com/alifarashah67) · [farashah.dev](https://www.farashah.dev)
