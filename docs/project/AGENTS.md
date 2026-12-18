> Site copy of the repository-root file — the root file is authoritative.

# AGENTS.md — Multi-Agent Coordination Protocol

**Every agent (human or AI) working in this repository MUST read this file first.**
This protocol lets any number of agents work on this project without colliding
and without damaging each other's work.

## Golden rules

1. **READ FIRST.** Before doing anything, read, in order:
   1. this file (`AGENTS.md`),
   2. `HANDOFF.md` (current project state + next actions),
   3. the **last 50 lines** of `agents/ACTIVITY.log` (what others did and are doing).
2. **CLAIM BEFORE YOU TOUCH.** Before editing shared files (anything outside your
   own new files), create a lock file: `agents/locks/<your-agent-name>.lock`
   containing one line: `[timestamp] <task summary>`. If a lock already exists
   for the same area, WAIT or choose different work. Remove your lock when done.
3. **REPORT ALWAYS.** Append to `agents/ACTIVITY.log` (append-only — never edit
   or delete other agents' lines) using exactly this format:
   ```
   [YYYY-MM-DDTHH:MMZ] [agent-<n>:<name>] START <what>
   [YYYY-MM-DDTHH:MMZ] [agent-<n>:<name>] DONE  <what> -> <result/files>
   [YYYY-MM-DDTHH:MMZ] [agent-<n>:<name>] FAIL  <what> -> <reason> -> <reverted: yes/no>
   ```
4. **WORK ON A BRANCH.** Never commit directly to `main`. Create
   `vibe/<short-slug>-<suffix>`, open a PR, and merge only after CI passes.
5. **NEVER FORCE-PUSH** to `main` or to another agent's branch. Never rewrite
   history on shared branches.
6. **REVERT ON DAMAGE.** If your change breaks tests, CI, or another agent's
   work: `git revert <commit>` (never `reset` on shared branches), log a FAIL
   line with `reverted: yes`, then diagnose and re-attempt on your branch.

## Shared files (locked — one agent at a time)

| File | Owner rule |
|---|---|
| `src/veritas/**` | lock required |
| `pyproject.toml` | lock required |
| `.github/workflows/**` | lock required |
| `README.md`, `docs/**` | lock required |
| `agents/ACTIVITY.log` | append-only, no lock needed |
| `agents/locks/**` | your own lock file only |
| `results/**`, `data/**` | generated locally; never commit (gitignored) |
| `tests/**` | lock required |

## Definition of done (every task)

- [ ] `python -m compileall -q src scripts tests` passes
- [ ] `python -m pytest tests/ -v` passes
- [ ] ACTIVITY.log has START/DONE (or FAIL) lines for the work
- [ ] Lock file removed
- [ ] PR open, CI green, then merged

## Project context

See `HANDOFF.md` for the full project state, the main IEEE paper, and next actions.
