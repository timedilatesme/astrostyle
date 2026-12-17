# Working on astrostyle

`CLAUDE.md` points here so all AI agents (Antigravity, Claude Code, Codex, OpenCode, Copilot) follow the same instructions.

`astrostyle` is a shared library (`tier: library` in `$RESEARCH_ORCHESTRATOR/projects.yaml`), installed editable from `$RESEARCH_WORKSPACE_ROOT/Libraries/astrostyle` into science project `.venv`s.

- **Paths are machine-modular:** never hardcode machine- or cluster-specific paths anywhere in code, tests, examples, or docs.
- **Environments & clean git:** use `uv` for any local `.venv` when running tests; keep `.venv/`, `scratch/`, `gallery_output/`, build artifacts, and caches out of git.
- **Keep contract, tests, and gallery in sync:** whenever public APIs, defaults, or styling change:
  1. Update `astrostyle/AGENT_GUIDE.md` (served by `python -m astrostyle.guide`) and `README.md`.
  2. Run `python -m unittest discover -s tests -v` and confirm all tests pass.
  3. Regenerate `docs/gallery/` via `python examples/generate_gallery.py docs/gallery` with zero `[astrostyle WARNING]`s and visually inspect the PNGs.
- **Git commits (strict):** commit and push only when explicitly asked by the user. NEVER include `Co-Authored-By:` or AI attribution lines (Gemini, Claude, ChatGPT, Codex, Copilot, etc.) in commit messages.
- **Portable Markdown & math:** use standard `$...$` / `$$...$$` that renders cleanly on GitHub and all other viewers (subscripts before superscripts, no `_` right after `}`, `\lbrace`/`\rbrace`/`\thinspace` instead of `\{`/`\}`/`\,`, `\lvert...\rvert` in tables, no `)$)` or `–$`, and single-line `$$...$$` with blank lines inside lists; see `$RESEARCH_ORCHESTRATOR/AGENTS.md` §8).
- **Orchestrator scope:** as a shared library, `astrostyle` does not have a `projects/astrostyle/` log folder in `$RESEARCH_ORCHESTRATOR`; major releases that affect downstream projects are logged in those projects' status/log entries when updated.
