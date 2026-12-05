# AI Orchestra — Product Roadmap

Vision: an Operating System for AI. One mind, many specialists behind the scenes.
The user sees a single answer; the complexity is hidden unless Developer Mode is on.

Legend:  ✅ done  ·  🟡 partial  ·  ⬜ planned

## Shipped so far
- ✅ Multi-provider core with fallback (OpenAI, Anthropic, Gemini, Together)
- ✅ Live model discovery — always uses the newest model per role, no hardcoding
- ✅ Cost-aware routing — everyday questions use one cheap model; multi-model only on Expert
- ✅ Conversation + long-term memory (persistent on the server)
- ✅ Web app: dark command-center UI, projects, chat history, settings
- ✅ Vision (images) + short video, voice input + spoken replies + live voice loop
- ✅ Project-folder attach, auth/login, mobile + PWA, deployed at ai.mycs.app

## This release (Phases 2, 3, 9 — first slice of the vision)
- ✅ Phase 2 — Model abstraction: roles instead of model names (Architect, Programmer,
  Researcher, Creative, Assistant, AI Team, Expert Council). Real model shown only in Developer Mode.
- ✅ Phase 3 — Live thinking: animated Planning → Routing → Working → Reviewing → Finalizing
  stages on every request; the galaxy lights up and pulses while thinking.
- ✅ Phase 9 — Model Router modes: Auto / Fast / Balanced / Coding / Research / Creative /
  Expert (full team) / Architecture (council). Only Expert & Architecture are multi-model.
- ✅ Living galaxy of agent-planets: click an agent to see its role and responsibility.

## This release (Phase 4 + 10 slice)
- ✅ Mission Control: live strip under the sun (answers, avg latency, cost, projects) + an
  overlay with metric cards, active-agents list, and an activity timeline (real data).
- ✅ Live agent highlighting: the specific agent-planets involved in your request pulse and
  glow while the sun is thinking (Coding → Planner+Programmer+Reviewer, etc.).
- 🟡 Phase 10 telemetry: core metrics shown (requests, model calls, cost, latency, per-agent).
  Charts/tokens/errors detail still to add.

## This release (Phase 11 + 14 slice)
- ✅ Project Workspace with tabs: Files (server folder), Tasks (add/complete/delete), GitHub.
- ✅ Real GitHub connection: paste a fine-grained token, browse repos and files, and attach any
  file to the chat so the AI reads your actual code. Read-only for now.

## Streaming
- ✅ Live word-by-word streaming for single-model modes (Auto/Fast/Balanced/Coding/Research/Creative). Expert/Architecture and media stay non-streamed with the thinking view.

## Next up (planned, in build order)
1. ⬜ Phase 14 (rest) — GitHub write: open PRs, commit suggestions (approval-gated)
2. ⬜ Phase 4 (rest) — goals, sprint, blocked tasks, ETA from the task list
4. ⬜ Phase 11 — Rich projects (Chats, Knowledge, Files, Tasks, Roadmap, Architecture, GitHub, Docs, Goals, Agents)
5. ⬜ Phase 7 — AI Team page (each member: status, current task, load, health, activity)
6. ⬜ Phase 8 — Activity timeline (planner created task, review finished, memory updated, deploy done)
7. ⬜ Phase 6 — Dynamic knowledge graph with navigable relationships
8. ⬜ Phase 14 — Real connections: GitHub first (read/PRs), then Drive, Slack, Linear, Notion, Supabase, Vercel
9. ⬜ Phase 13 — Settings redesign into sections (General/Appearance/Models/Agents/Projects/Memory/Connections/Privacy/Developer/Telemetry/Experimental)
10. ⬜ Phase 15 — Self-evolution: observe workflows, suggest automation, learn style — always approval-gated
11. ⬜ Phase 17 — Full orchestration pipeline surfaced (Planner→Router→Specialists→Reviewer→Optimizer→Writer) with one final answer
12. ⬜ Phases 12 & 16 — Micro-interactions and polish pass across the whole app

## Principles kept throughout
- Never expose model names outside Developer Mode.
- Never auto-change anything without approval.
- Keep the dark, futuristic brand. Evolve, don't redesign.
- Cost stays predictable: single cheap model by default, power modes opt-in.
