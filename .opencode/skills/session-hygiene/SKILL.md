---
name: session-hygiene
description: Keep OpenCode sessions under the context limit by keeping each session whole and opening a new branch session to continue (a little overlap is fine); compact or split only on explicit request; never edit the session store by hand.
license: MIT
compatibility: opencode
metadata:
  audience: maintainers
  scope: session store
---

# Session hygiene (avoid context limits)

Use when sessions grow long, when the context window bites, or when asked to tidy, rename, continue,
or split sessions in the current project.

## Hard rule

Never edit the session store by hand. `~/.local/share/opencode/opencode.db`, tables `session_v2`
and `session_message`, must be managed through OpenCode itself. A one-off "prune" script that
rewrote `session_message.data` dropped the required `model` field and made every session open empty;
recovering it required re-adding `model` from `session_v2.model` and `VACUUM`.

## Inventory

- List: `opencode session list` (top-level sessions, current project, newest first).
- Size/tokens per session, read-only:

  ```bash
  sqlite3 "file:$HOME/.local/share/opencode/opencode.db?mode=ro" \
    "select count(*) msgs, session_id from session_message group by session_id order by msgs desc;"
  ```

  Or copy the DB to a temp dir and query the copy (never write the live DB while the service runs).

## Decide per session

- **Long -> branch.** When a topic gets long, open a **new** session (a branch, like a bus 支线) for the
  continuation and write a short handoff line. A little duplication of context between the main
  session and its branch is fine — prefer that over shrinking the original.
- **Multi-topic -> split only if obvious.** Split into parts only when the themes are clearly
  different; otherwise keep the session whole and branch for the next topic.
- **Do not compact by default.** See below.

## Session titles

Convention: `type(things): short sentence covering all items (several words)` with `type` one of
`feat`, `fix`, `tune`, `refactor`, `docs`, `chore`. Real examples from this repository:

- `chore(pltools): legends, labels, grids, and paper figures`
- `refactor(io): moments filenames, save_time writer, fsutils, and config`
- `feat(sf): surface hopping (FSSH/MASH) and sh.py rename`
- `docs(repo): README, AGENTS, commits, and open items`

Rename with the OpenCode session-rename tool (or the TUI); keep the session id stable.

## Compaction (opt-in only)

- Default is **no compaction**: keep the session whole and branch instead. Compaction is the only
  native context-reducer (`POST /api/session/{id}/compact`); it keeps the recent `keep.tokens`
  (60000) verbatim and summarizes the rest, so it is lossy in-context. Raw messages are never
  deleted, but there is no native un-compact.
- V2 is checkpoint-based and ignores the V1 `prune` / `tail_turns` fields.

## Branching and splitting

- **Branch (preferred):** continue in a new session titled by the convention above, carrying a short
  handoff note. Overlap with the parent is acceptable.
- **Split (rare):** only when themes are obviously different. `POST /api/session/{id}/fork` takes
  `{ before: <msg_id> }` and returns **one** new session (a branch, not a partition);
  `opencode session export` / `import` can move a subset manually. Fork does not carve one session
  into several.
