# AGENTS.md

## TypeSafe and memory design

Mnemos is a general-purpose memory plugin for agents. Design and evaluate it
across personal assistance, relationships, research, planning, and work; coding
is one use case. Keep core memory contracts independent of a particular host
or task domain.

Use the project skill at `.agents/skills/typesafe-ai/SKILL.md` when working on
Mnemos memory design, Jev judgments, or the TypeSafe integration. Read its linked
live documentation and the relevant cookbook before designing new questions or
changing API behavior. Keep deterministic scope, authority, version, and deletion
checks in code. Evaluate model decisions on Mnemos use cases; typed responses and
provider examples do not establish memory quality.

## Mnemos Memory

Use Mnemos through MCP automatically on every substantial coding task in this repository.

1. At the start of every substantial user task, call `mnemos_retrieve` with a focused query tied to the task.
2. Use `current_scope=project`, set `scope_id` to the current repository/workspace name, and include `allowed_scopes=project,global` unless the user asks for broader scope.
3. During execution, call `mnemos_store` only for durable facts:
   - stable user or maintainer preferences
   - project architecture decisions and rationale
   - environment and tooling facts that will matter again
   - recurring bug patterns and their fixes
4. Before finishing substantial work, call `mnemos_consolidate`.
5. If a retrieved memory looks suspicious, call `mnemos_inspect` before storing a correction.
6. Never store secrets, credentials, tokens, or one-off transient chatter.
7. If Mnemos MCP tools are unavailable, continue normally without blocking work.
